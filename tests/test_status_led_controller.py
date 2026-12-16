"""Unit tests for src/status_led_controller.py.

The hardware (StatusLEDs / spidev) is replaced with a recording fake so we
can assert on every call. Tests target:

- Public API surface (start/stop/set_state/set_enabled/status)
- Renderers (each state produces the expected RGB pattern at known times)
- Transitions (fade / wipe / cut), one-shot effects, the write throttle
- Settings persistence (enabled toggle survives a save/load cycle)
- Thread safety (set_state from outside the loop wins on the next tick)
- Idempotence (start/stop can be called repeatedly without crashing)
"""

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

# Make src/ importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


class _FakeLEDs:
    """In-memory replacement for status_leds.StatusLEDs.

    Records the last frame written to .show() so tests can assert on it.
    """

    num_leds = 8

    def __init__(self):
        self.pixels = [(0, 0, 0)] * self.num_leds
        self.shown_frames = []
        self.closed = False

    def set_pixel(self, i, r, g, b):
        self.pixels[i] = (r, g, b)

    def set_all(self, r, g, b):
        for i in range(self.num_leds):
            self.pixels[i] = (r, g, b)

    def clear(self):
        self.pixels = [(0, 0, 0)] * self.num_leds

    def show(self):
        self.shown_frames.append(list(self.pixels))

    def close(self):
        self.closed = True


class StatusLEDControllerTests(unittest.TestCase):

    def setUp(self):
        # Isolate per-test settings file
        self.tmpdir = tempfile.mkdtemp()
        self.settings_path = os.path.join(self.tmpdir, "settings.json")
        os.environ["MINUS_STATUS_LEDS_SETTINGS"] = self.settings_path

        # Reload module so SETTINGS_FILE picks up the env var
        import importlib
        if "status_led_controller" in sys.modules:
            del sys.modules["status_led_controller"]
        import status_led_controller
        importlib.reload(status_led_controller)
        self.module = status_led_controller

    def tearDown(self):
        # Clean up settings dir
        try:
            if os.path.exists(self.settings_path):
                os.remove(self.settings_path)
            os.rmdir(self.tmpdir)
        except OSError:
            pass
        os.environ.pop("MINUS_STATUS_LEDS_SETTINGS", None)

    # ----------------------------------------------------------- API surface

    def test_initial_state_is_off(self):
        ctrl = self.module.StatusLEDController(leds_factory=_FakeLEDs)
        self.assertEqual(ctrl.state, "off")
        self.assertFalse(ctrl.running)
        # Fresh install (no settings file) should default the toggle ON.
        self.assertTrue(ctrl.enabled)

    def test_disabled_persistence_overrides_default(self):
        with open(self.settings_path, "w") as f:
            json.dump({"enabled": False}, f)
        ctrl = self.module.StatusLEDController(leds_factory=_FakeLEDs)
        self.assertFalse(ctrl.enabled)

    def test_status_returns_full_dict(self):
        ctrl = self.module.StatusLEDController(leds_factory=_FakeLEDs)
        s = ctrl.status()
        self.assertIn("available", s)
        self.assertIn("enabled", s)
        self.assertIn("running", s)
        self.assertIn("state", s)
        self.assertIn("states", s)
        self.assertEqual(set(s["states"]), set(self.module.VALID_STATES))

    def test_set_state_accepts_known_states(self):
        ctrl = self.module.StatusLEDController(leds_factory=_FakeLEDs)
        for name in self.module.VALID_STATES:
            self.assertTrue(ctrl.set_state(name), f"rejected valid state {name}")
            self.assertEqual(ctrl.state, name)

    def test_set_state_rejects_unknown_state(self):
        ctrl = self.module.StatusLEDController(leds_factory=_FakeLEDs)
        ctrl.set_state("idle")
        self.assertFalse(ctrl.set_state("rainbow_explosion"))
        # Rejected state must not change the current state
        self.assertEqual(ctrl.state, "idle")

    def test_set_state_resets_frame_counter(self):
        """Switching state must reset the per-state frame counter so
        animations always start from t=0."""
        ctrl = self.module.StatusLEDController(leds_factory=_FakeLEDs)
        ctrl.start()
        time.sleep(0.15)              # accumulate ~3 ticks
        ctrl.set_state("idle")        # counter should reset to 0
        # internal frame is 0 right after set_state
        with ctrl._lock:
            self.assertEqual(ctrl._frame, 0)
        ctrl.stop()

    def test_set_state_same_state_is_noop(self):
        """Switching to the already-current state must not reset the frame
        counter — otherwise a no-op call could stall mid-animation."""
        ctrl = self.module.StatusLEDController(leds_factory=_FakeLEDs)
        ctrl.set_state("blocking")
        with ctrl._lock:
            ctrl._frame = 42
        self.assertTrue(ctrl.set_state("blocking"))
        with ctrl._lock:
            self.assertEqual(ctrl._frame, 42)

    # ----------------------------------------------------- start/stop lifecycle

    def test_start_creates_thread_stop_joins(self):
        ctrl = self.module.StatusLEDController(leds_factory=_FakeLEDs)
        ctrl.start()
        self.assertTrue(ctrl.running)
        ctrl.stop()
        self.assertFalse(ctrl.running)

    def test_start_is_idempotent(self):
        ctrl = self.module.StatusLEDController(leds_factory=_FakeLEDs)
        ctrl.start()
        first = ctrl._thread
        ctrl.start()  # must not spawn a second thread
        self.assertIs(ctrl._thread, first)
        ctrl.stop()

    def test_stop_is_idempotent(self):
        ctrl = self.module.StatusLEDController(leds_factory=_FakeLEDs)
        ctrl.stop()  # before start
        ctrl.start()
        ctrl.stop()
        ctrl.stop()  # after stop
        self.assertFalse(ctrl.running)

    def test_factory_failure_is_swallowed(self):
        """If hardware is missing, start() must not raise — it just leaves
        the controller unstarted. Critical for headless dev hosts."""
        def boom():
            raise RuntimeError("no /dev/spidev0.0")
        ctrl = self.module.StatusLEDController(leds_factory=boom)
        ctrl.start()
        self.assertFalse(ctrl.running)
        # last_error should carry the reason so the UI can show it.
        self.assertIsNotNone(ctrl.last_error)
        self.assertIn("no /dev/spidev0.0", ctrl.last_error)

    def test_render_failures_trip_after_three(self):
        """Three consecutive show() exceptions disable the strip without
        raising. Status should reflect ``running=False`` and a ``last_error``
        the UI can surface."""
        class BrokenLEDs(_FakeLEDs):
            def show(self):
                raise IOError("SPI gone")
        ctrl = self.module.StatusLEDController(leds_factory=BrokenLEDs)
        ctrl.start()
        # Wait long enough for >3 ticks (50 ms each + cleanup)
        time.sleep(0.5)
        self.assertFalse(ctrl.running)
        self.assertIsNotNone(ctrl.last_error)
        self.assertIn("SPI gone", ctrl.last_error)
        # Toggle survives — user's preference, not auto-changed
        self.assertTrue(ctrl.enabled)

    def test_drive_predicate_false_renders_zeros(self):
        """When the gate predicate returns False, the strip should be
        rendered as all-zero frames regardless of the active state. The
        state machine itself must keep ticking so animations resume
        correctly when the gate returns True later."""
        leds = _FakeLEDs()
        ctrl = self.module.StatusLEDController(leds_factory=lambda: leds)
        gate = {"on": False}
        ctrl.set_drive_predicate(lambda: gate["on"])
        ctrl.set_state("idle")  # would render solid green
        ctrl.start()
        time.sleep(0.5)  # let several ticks happen while gated
        ctrl.stop()
        # Every shown frame must be all-zero — never green.
        for f in leds.shown_frames:
            self.assertTrue(
                all(p == (0, 0, 0) for p in f),
                f"gated frame leaked non-zero pixels: {f}",
            )

    def test_drive_predicate_true_renders_state(self):
        leds = _FakeLEDs()
        ctrl = self.module.StatusLEDController(leds_factory=lambda: leds)
        ctrl.set_drive_predicate(lambda: True)
        ctrl.set_state("idle")
        ctrl.start()
        time.sleep(0.4)
        ctrl.stop()
        green = [p for f in leds.shown_frames for p in f if p == (0, 255, 0)]
        self.assertTrue(green, "no green frames in gated=True history")

    def test_drive_predicate_can_flip_at_runtime(self):
        leds = _FakeLEDs()
        ctrl = self.module.StatusLEDController(leds_factory=lambda: leds)
        gate = {"on": True}
        ctrl.set_drive_predicate(lambda: gate["on"])
        ctrl.set_state("idle")
        ctrl.start()
        time.sleep(0.3)
        # Snapshot how many frames we drove while ungated.
        ungated_frame_count = len(leds.shown_frames)
        gate["on"] = False
        time.sleep(0.4)
        ctrl.stop()
        # Frames after the flip must all be dark.
        post_flip = leds.shown_frames[ungated_frame_count:]
        self.assertTrue(post_flip, "no frames captured after flip")
        for f in post_flip:
            self.assertTrue(all(p == (0, 0, 0) for p in f))

    def test_drive_predicate_raising_falls_back_to_true(self):
        """A predicate that raises must not leave the strip stuck dark."""
        leds = _FakeLEDs()
        ctrl = self.module.StatusLEDController(leds_factory=lambda: leds)
        def _bad():
            raise RuntimeError("oops")
        ctrl.set_drive_predicate(_bad)
        ctrl.set_state("idle")
        ctrl.start()
        time.sleep(0.4)
        ctrl.stop()
        green = [p for f in leds.shown_frames for p in f if p == (0, 255, 0)]
        self.assertTrue(
            green,
            "raising predicate should fall back to drive=True, but no green",
        )

    def test_status_reports_gated_flag(self):
        ctrl = self.module.StatusLEDController(leds_factory=_FakeLEDs)
        ctrl.set_drive_predicate(lambda: False)
        self.assertTrue(ctrl.status()["gated"])
        ctrl.set_drive_predicate(lambda: True)
        self.assertFalse(ctrl.status()["gated"])
        ctrl.set_drive_predicate(None)
        self.assertFalse(ctrl.status()["gated"])

    def test_render_recovery_clears_error(self):
        """A successful frame after a transient error clears the counter
        so a single bad frame doesn't haunt status() forever."""
        flake = {"count": 0}
        class FlakeyLEDs(_FakeLEDs):
            def show(self):
                flake["count"] += 1
                if flake["count"] == 1:
                    raise IOError("blip")
                # subsequent frames succeed
                super().show()
        ctrl = self.module.StatusLEDController(leds_factory=FlakeyLEDs)
        ctrl.start()
        time.sleep(0.3)
        self.assertTrue(ctrl.running)
        self.assertIsNone(ctrl.last_error)
        ctrl.stop()

    def test_close_called_on_stop(self):
        leds_holder = {}
        def factory():
            leds_holder["leds"] = _FakeLEDs()
            return leds_holder["leds"]
        ctrl = self.module.StatusLEDController(leds_factory=factory)
        ctrl.start()
        time.sleep(0.1)
        ctrl.stop()
        self.assertTrue(leds_holder["leds"].closed)

    # ------------------------------------------------------------ persistence

    def test_set_enabled_persists(self):
        ctrl = self.module.StatusLEDController(leds_factory=_FakeLEDs)
        ctrl.set_enabled(True)
        with open(self.settings_path) as f:
            data = json.load(f)
        self.assertTrue(data["enabled"])
        ctrl.stop()

    def test_persisted_enabled_loads_on_construct(self):
        with open(self.settings_path, "w") as f:
            json.dump({"enabled": True}, f)
        ctrl = self.module.StatusLEDController(leds_factory=_FakeLEDs)
        self.assertTrue(ctrl.enabled)

    def test_set_enabled_starts_and_stops_thread(self):
        ctrl = self.module.StatusLEDController(leds_factory=_FakeLEDs)
        ctrl.set_enabled(True)
        self.assertTrue(ctrl.running)
        ctrl.set_enabled(False)
        self.assertFalse(ctrl.running)

    # -------------------------------------------------------------- renderers
    # Renderers are pure: (num_leds, seconds in state) -> [(r, g, b)] * n.

    N = 8

    def _frames(self, name, seconds, step=0.05):
        r = self.module._RENDERERS[name]
        return [r(self.N, k * step) for k in range(int(seconds / step))]

    def test_every_state_has_a_renderer(self):
        self.assertEqual(set(self.module._RENDERERS),
                         set(self.module.VALID_STATES))

    def test_renderers_return_valid_frames(self):
        """Every state, at any time and strip length: n pixels, ints 0..255."""
        for name, r in self.module._RENDERERS.items():
            for n in (1, 2, 5, 8, 12):
                for k in range(0, 200, 7):
                    frame = r(n, k * 0.05)
                    self.assertEqual(len(frame), n, name)
                    for p in frame:
                        self.assertEqual(len(p), 3, name)
                        for c in p:
                            self.assertIsInstance(c, int, name)
                            self.assertTrue(0 <= c <= 255, f"{name}: {p}")

    def test_only_off_is_ever_fully_dark_for_long(self):
        """A lit state must not look like 'off': no state but ``off`` (and
        the off half of the error blink / the restart of the update bar)
        stays dark for half a second."""
        for name in self.module.VALID_STATES:
            if name == "off":
                continue
            frames = self._frames(name, 8.0)
            run = longest = 0
            for f in frames:
                # below 5 the 10% brightness cap rounds to dark
                dark = all(c < 5 for p in f for c in p)
                run = run + 1 if dark else 0
                longest = max(longest, run)
            self.assertLess(longest * 0.05, 0.5, f"{name} dark too long")

    def test_render_off_is_all_dark(self):
        self.assertTrue(all(p == (0, 0, 0)
                            for p in self.module._render_off(self.N, 0)))

    def test_render_idle_is_solid_green(self):
        for t in (0, 1.3, 60):
            self.assertEqual(self.module._render_idle(self.N, t),
                             [(0, 255, 0)] * self.N)

    def test_render_initializing_is_white_comet(self):
        frame = self.module._render_initializing(self.N, 0)
        self.assertEqual(frame[0], (255, 255, 255))          # head
        for p in frame:
            self.assertEqual(p[0], p[1]); self.assertEqual(p[1], p[2])
            self.assertGreater(p[0], 5)                      # faint floor
        # head moves left to right, one trip per _INIT_REV_S
        step = self.module._INIT_REV_S / self.N
        heads = []
        for k in range(self.N):
            f = self.module._render_initializing(self.N, k * step)
            heads.append(max(range(self.N), key=lambda i: f[i][0]))
        self.assertEqual(heads, list(range(self.N)))

    def test_render_initializing_loops(self):
        a = self.module._render_initializing(self.N, 0.3)
        b = self.module._render_initializing(
            self.N, 0.3 + self.module._INIT_REV_S)
        self.assertEqual(a, b)

    def test_render_blocking_is_red_eye_that_bounces(self):
        step = self.module._BLOCKING_LED_S
        peaks = []
        for k in range(2 * (self.N - 1) + 1):
            f = self.module._render_blocking(self.N, k * step)
            for p in f:
                self.assertEqual(p[1:], (0, 0))              # red only
            self.assertEqual(sum(1 for p in f if p[0] == 255), 1)
            peaks.append(max(range(self.N), key=lambda i: f[i][0]))
        out = list(range(self.N))
        self.assertEqual(peaks, out + out[-2::-1])           # 0..7..0

    def test_render_blocking_glides_between_leds(self):
        """Halfway between two LEDs both are lit equally (no jump)."""
        f = self.module._render_blocking(
            self.N, self.module._BLOCKING_LED_S * 2.5)
        self.assertEqual(f[2], f[3])
        self.assertGreater(f[2][0], 100)

    def test_render_no_signal_is_amber_breath(self):
        frames = self._frames("no_signal", self.module._NO_SIGNAL_PERIOD_S)
        for f in frames:
            self.assertEqual(len(set(f)), 1)                 # whole strip
            r, g, b = f[0]
            self.assertGreater(r, g); self.assertGreater(g, 0)
            self.assertEqual(b, 0)
        reds = [f[0][0] for f in frames]
        self.assertEqual(max(reds), 255)
        self.assertGreater(min(reds), 20)                    # never dark
        self.assertLess(min(reds), 60)

    def test_render_paused_is_two_steady_yellow_bars(self):
        f0 = self.module._render_paused(self.N, 0)
        lit = [i for i, p in enumerate(f0) if p != (0, 0, 0)]
        self.assertEqual(lit, [1, 2, 5, 6])
        r, g, b = f0[1]
        self.assertEqual((r, b), (255, 0))
        self.assertTrue(150 < g < 255)                       # yellow
        self.assertEqual(self.module._render_paused(self.N, 7.7), f0)

    def test_paused_and_no_signal_differ_in_shape(self):
        """The two warm-coloured states must not be confusable."""
        paused = self.module._render_paused(self.N, 1.0)
        nosig = self.module._render_no_signal(self.N, 1.0)
        self.assertNotEqual([p == (0, 0, 0) for p in paused],
                            [p == (0, 0, 0) for p in nosig])

    def test_render_wifi_setup_ripples_outwards(self):
        """Cyan, mirrored about the centre, peak moving centre -> edge."""
        period = self.module._WIFI_PERIOD_S
        peak_dist = []
        for k in range(1, 8):
            f = self.module._render_wifi_setup(self.N, period * k / 9)
            self.assertEqual(f, f[::-1])                     # symmetric
            for r, g, b in f:
                self.assertEqual(r, 0); self.assertEqual(g, b)
                self.assertGreater(g, 5)                     # dim floor
            i = max(range(self.N), key=lambda j: f[j][1])
            peak_dist.append(abs(i - (self.N - 1) / 2))
        self.assertEqual(peak_dist, sorted(peak_dist))
        self.assertGreater(peak_dist[-1], peak_dist[0])

    def test_render_autonomous_is_blue_only(self):
        for f in self._frames("autonomous", 4.0):
            r, g, b = f[0]
            self.assertEqual((r, g), (0, 0))
            self.assertGreater(b, 20)

    def test_render_updating_fills_left_to_right(self):
        m = self.module
        lit_counts = []
        for k in range(9):
            f = m._render_updating(self.N, m._UPDATE_FILL_S * k / 8)
            lit = [p != (0, 0, 0) for p in f]
            # lit LEDs are a prefix of the strip
            self.assertEqual(lit, sorted(lit, reverse=True))
            lit_counts.append(sum(lit))
            for r, g, b in f:
                self.assertEqual(g, 0)
                self.assertGreaterEqual(b, r)                # purple
        self.assertEqual(lit_counts, list(range(9)))
        full = m._render_updating(self.N, m._UPDATE_FILL_S + 0.1)
        self.assertEqual(full, [m._PURPLE] * self.N)

    def test_render_error_blinks(self):
        m = self.module
        self.assertEqual(m._render_error(self.N, 0)[0], (255, 0, 0))
        self.assertEqual(m._render_error(self.N, m._ERROR_PHASE_S)[0],
                         (0, 0, 0))
        self.assertEqual(m._render_error(self.N, 2 * m._ERROR_PHASE_S)[0],
                         (255, 0, 0))

    def test_states_are_distinguishable(self):
        """No two states show the same frames: compare what each shows over
        4 s, after the brightness cap."""
        def signature(name):
            return tuple(
                tuple(tuple(round(c * 0.1) for c in p) for p in f)
                for f in self._frames(name, 4.0, step=0.1))
        sigs = {name: signature(name) for name in self.module.VALID_STATES}
        names = list(sigs)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                self.assertNotEqual(sigs[a], sigs[b], f"{a} == {b}")

    # ------------------------------------------------------------ transitions

    def test_transition_kinds(self):
        k = self.module._transition_kind
        self.assertEqual(k("idle", "blocking"), "fade")
        self.assertEqual(k("blocking", "idle"), "wipe")
        self.assertEqual(k("initializing", "idle"), "wipe")
        self.assertEqual(k("blocking", "autonomous"), "wipe")
        self.assertEqual(k("blocking", "paused"), "fade")
        for other in ("idle", "blocking", "no_signal"):
            self.assertIsNone(k(other, "error"))
            self.assertIsNone(k("error", other))
            self.assertIsNone(k(other, "off"))
            self.assertIsNone(k("off", other))

    def test_blend_endpoints_and_middle(self):
        a, b = [(0, 0, 0)] * 3, [(200, 100, 0)] * 3
        self.assertEqual(self.module._blend(a, b, 0), a)
        self.assertEqual(self.module._blend(a, b, 1), b)
        self.assertEqual(self.module._blend(a, b, 0.5), [(100, 50, 0)] * 3)
        self.assertEqual(self.module._blend(a, b, 7), b)     # clamped

    def test_wipe_spreads_from_centre(self):
        a, b = [(255, 0, 0)] * 8, [(0, 255, 0)] * 8
        w = self.module._wipe
        self.assertEqual(w(a, b, 0)[0], (255, 0, 0))
        self.assertEqual(w(a, b, 0)[7], (255, 0, 0))
        mid = w(a, b, 0.4)
        self.assertEqual(mid[3], (0, 255, 0))                # centre done
        self.assertEqual(mid[4], (0, 255, 0))
        self.assertEqual(mid[0], (255, 0, 0))                # edges not yet
        self.assertEqual(mid, mid[::-1])
        self.assertEqual(w(a, b, 1), b)

    def test_fade_between_states_shows_mixed_frames(self):
        """idle -> no_signal cross-fades: some frame is neither pure green
        nor an amber-only frame."""
        leds = _FakeLEDs()
        ctrl = self.module.StatusLEDController(leds_factory=lambda: leds)
        ctrl.set_state("error")          # off -> error cuts
        ctrl.set_state("idle")           # error -> idle cuts
        ctrl.start()
        time.sleep(0.2)
        ctrl.set_state("no_signal")
        time.sleep(0.5)
        ctrl.stop()
        pixels = {p for f in leds.shown_frames for p in f}
        self.assertIn((0, 255, 0), pixels)
        mixed = [p for p in pixels if p[0] > 0 and p[1] > p[0]]
        self.assertTrue(mixed, f"no blended frame in {sorted(pixels)}")

    def test_cut_to_error_has_no_blend(self):
        leds = _FakeLEDs()
        ctrl = self.module.StatusLEDController(leds_factory=lambda: leds)
        ctrl.set_state("error"); ctrl.set_state("idle")
        ctrl.start()
        time.sleep(0.2)
        ctrl.set_state("error")
        time.sleep(0.2)
        ctrl.stop()
        pixels = {p for f in leds.shown_frames for p in f}
        self.assertLessEqual(pixels, {(0, 255, 0), (255, 0, 0), (0, 0, 0)})

    # ---------------------------------------------------------------- effects

    def test_play_effect_rejects_unknown(self):
        ctrl = self.module.StatusLEDController(leds_factory=_FakeLEDs)
        self.assertFalse(ctrl.play_effect("disco"))
        self.assertTrue(ctrl.play_effect("identify"))
        self.assertEqual(ctrl.status()["effect"], "identify")
        self.assertIn("identify", ctrl.status()["effects"])

    def test_identify_is_a_rainbow(self):
        f = self.module._effect_identify(self.N, 0)
        self.assertEqual(len(set(f)), self.N)                # 8 hues
        self.assertNotEqual(f, self.module._effect_identify(self.N, 0.5))

    def test_effect_plays_then_returns_to_state(self):
        leds = _FakeLEDs()
        ctrl = self.module.StatusLEDController(leds_factory=lambda: leds)
        ctrl.set_state("error"); ctrl.set_state("idle")
        with mock.patch.dict(self.module.VALID_EFFECTS, {"identify": 0.3}):
            ctrl.start()
            time.sleep(0.15)
            ctrl.play_effect("identify")
            time.sleep(0.2)
            during = list(leds.pixels)
            time.sleep(0.9)
            after = list(leds.pixels)
            self.assertIsNone(ctrl.status()["effect"])
            self.assertEqual(ctrl.state, "idle")
            ctrl.stop()
        self.assertGreater(len(set(during)), 4, "no rainbow during effect")
        self.assertEqual(after, [(0, 255, 0)] * 8)

    def test_state_change_during_effect_is_kept(self):
        leds = _FakeLEDs()
        ctrl = self.module.StatusLEDController(leds_factory=lambda: leds)
        ctrl.set_state("error"); ctrl.set_state("idle")
        with mock.patch.dict(self.module.VALID_EFFECTS, {"identify": 0.3}):
            ctrl.start()
            ctrl.play_effect("identify")
            time.sleep(0.1)
            ctrl.set_state("autonomous")
            time.sleep(1.0)
            self.assertEqual(ctrl.state, "autonomous")
            frame = list(leds.pixels)
            ctrl.stop()
        for r, g, b in frame:
            self.assertEqual((r, g), (0, 0))
            self.assertGreater(b, 0)

    # --------------------------------------------------------- write throttle

    def test_steady_state_is_not_rewritten_every_tick(self):
        """Solid green: identical frames are skipped, refreshed once per
        REFRESH_S."""
        leds = _FakeLEDs()
        ctrl = self.module.StatusLEDController(leds_factory=lambda: leds)
        ctrl.set_state("error"); ctrl.set_state("idle")
        with mock.patch.object(self.module, "REFRESH_S", 0.25):
            ctrl.start()
            time.sleep(0.9)
            n = len(leds.shown_frames)
            ctrl.stop()
        # ~18 ticks; expect the first frame + ~3 refreshes, not 18
        self.assertTrue(3 <= n <= 7, f"{n} writes in 0.9 s")

    def test_animated_state_is_written_every_tick(self):
        leds = _FakeLEDs()
        ctrl = self.module.StatusLEDController(leds_factory=lambda: leds)
        ctrl.set_state("blocking")
        ctrl.start()
        time.sleep(0.6)
        n = len(leds.shown_frames)
        ctrl.stop()
        self.assertGreaterEqual(n, 8)

    # ------------------------------------------------------- thread integration

    def test_thread_renders_current_state(self):
        """Background thread should pick up state changes between ticks."""
        leds = _FakeLEDs()
        ctrl = self.module.StatusLEDController(leds_factory=lambda: leds)
        ctrl.set_state("idle")
        ctrl.start()
        time.sleep(0.2)  # ≥3 ticks
        ctrl.stop()
        # On exit the worker pushes a final blank frame, so the *current*
        # buffer is dark — but the per-frame history should contain the
        # green frames it rendered before stop fired.
        green = [p for f in leds.shown_frames for p in f if p == (0, 255, 0)]
        self.assertTrue(green, "no green frames in shown_frames history")

    def test_thread_picks_up_state_change(self):
        leds = _FakeLEDs()
        ctrl = self.module.StatusLEDController(leds_factory=lambda: leds)
        ctrl.start()
        ctrl.set_state("idle")
        time.sleep(0.5)               # off -> idle cuts in; let it show
        ctrl.set_state("error")
        time.sleep(0.2)
        ctrl.stop()
        # We should have seen both green frames AND red frames
        all_pixels = {tuple(p) for f in leds.shown_frames for p in f}
        self.assertIn((0, 255, 0), all_pixels)
        self.assertIn((255, 0, 0), all_pixels)


if __name__ == "__main__":
    unittest.main(verbosity=2)
