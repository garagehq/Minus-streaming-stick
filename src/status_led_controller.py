"""StatusLEDController — animated state machine driving the WS2812B strip.

Wraps :class:`status_leds.StatusLEDs` with a background animation thread that
renders one of a fixed set of named *states*. State changes are atomic and
thread-safe — call :meth:`set_state` from anywhere (HTTP handler, ad blocker,
health monitor) and the next animation tick picks it up.

Tick rate is 50 ms (20 fps). Renderers are pure functions of
``(num_leds, seconds_in_state)`` that return one ``(r, g, b)`` per LED, so
their timing is in wall-clock seconds and does not depend on the tick rate.
A frame is only written to the strip when it differs from the last one
written (or once a second as a refresh), so a steady state costs one SPI
transfer per second.

State catalogue
---------------
- ``off``           — all LEDs dark
- ``initializing``  — white comet circling left to right (starting up)
- ``idle``          — solid green (system healthy / running)
- ``blocking``      — red eye gliding end to end (ad blocking active)
- ``paused``        — two steady yellow bars, a pause sign (paused by the user)
- ``no_signal``     — slow amber breathing (HDMI signal lost)
- ``autonomous``    — slow blue breathing (autonomous-mode driving the box)
- ``wifi_setup``    — cyan ripple from the centre outwards (setup hotspot up)
- ``updating``      — purple bar filling left to right (update in progress)
- ``error``         — fast red blink (subsystem failure)

Transitions
-----------
A state change cross-fades over ``FADE_S``. Leaving ``initializing`` or
``blocking`` for ``idle`` / ``autonomous`` wipes the new colour outwards from
the centre ("ready" / "all clear"). ``error`` and ``off`` cut in at once.

Effects
-------
:meth:`StatusLEDController.play_effect` plays a one-shot animation over the
current state and then fades back to it. ``identify`` is a rainbow sweep, for
finding which box a web page belongs to.

Adding a state: write a renderer, add it to ``_RENDERERS`` and ``VALID_STATES``.

Persistence
-----------
The user-facing on/off toggle (``enabled``) is written to
``~/.minus_status_leds.json`` so the choice survives reboots. State itself is
runtime-only — internal callers re-assert state on every relevant transition.

Hardware availability
---------------------
``StatusLEDController.hardware_available()`` returns ``True`` iff
``/dev/spidev0.0`` exists and is openable. The webui uses this to surface a
"hardware missing" 503 cleanly instead of crashing.
"""

import json
import logging
import os
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# Tick interval (20 fps). Renderers take seconds, so changing this changes
# smoothness only, never the speed of an animation.
TICK_S = 0.05

# A frame identical to the last one written is skipped, but the strip is
# rewritten at least this often so a strip that lost power, or latched one
# bad frame, heals itself.
REFRESH_S = 1.0

# State-change transitions.
FADE_S = 0.3          # cross-fade
WIPE_S = 0.45         # centre-out wipe

# (from, to) pairs that wipe instead of fading: the moments worth marking.
_WIPE_FROM = ("initializing", "blocking")
_WIPE_TO = ("idle", "autonomous")
# States that must be seen at once, in either direction.
_CUT_STATES = ("error", "off")

SETTINGS_FILE = Path(os.environ.get(
    "MINUS_STATUS_LEDS_SETTINGS",
    str(Path.home() / ".minus_status_leds.json"),
))

VALID_STATES = (
    "off",
    "initializing",
    "idle",
    "blocking",
    "paused",
    "no_signal",
    "autonomous",
    "wifi_setup",
    "updating",
    "error",
)

# One-shot effects: name -> duration in seconds (renderers in _EFFECTS).
VALID_EFFECTS = {
    "identify": 4.0,
}


class StatusLEDController:
    """State-driven WS2812B animator.

    Construction is hardware-free; :meth:`start` is what touches SPI. That
    matches IRTransmitter's pattern so a missing overlay only fails when
    the user actually toggles the feature on.
    """

    def __init__(self, leds_factory=None, drive_predicate=None):
        # Defer the import so the rest of the app can run on machines
        # without spidev installed (e.g. unit-test hosts).
        if leds_factory is None:
            def leds_factory():
                from status_leds import StatusLEDs
                return StatusLEDs()
        self._leds_factory = leds_factory

        # Optional gate. When set, the worker calls it once per tick; if it
        # returns False the strip is forced to render zeros for that frame
        # (state and frame counter still advance — animations stay in sync,
        # they're just not visible). Used by Minus to keep the strip dark
        # when the HDMI-TX display is off, so a dark room stays dark.
        self._drive_predicate = drive_predicate

        self._lock = threading.Lock()
        self._leds = None
        self._thread = None
        self._stop_event = threading.Event()
        self._frame = 0
        self._state = "off"
        # Transition into the current state: (kind, pixels shown when it
        # began). Set by set_state(), consumed by the worker.
        self._transition = None
        # One-shot effect: [name, frames played] or None.
        self._effect = None
        # Worker-only: last frame rendered (before the display gate), and
        # last frame written to the strip with its time.
        self._last_rendered = None
        self._last_written = None
        self._last_write_time = 0.0
        # Last hardware/runtime error message surfaced via status(). Cleared
        # on successful start(); set when factory raises or the render loop
        # trips the consecutive-failure threshold below.
        self._last_error = None
        # Tripwire: how many show()s in a row failed. Reset on every success.
        # Three strikes ⇒ stop the thread (LEDs go dark + UI sees the error)
        # without crashing the rest of the service.
        self._consecutive_render_errors = 0
        # User toggle. Default ON — most users will have the SPI overlay
        # enabled by install.sh, and a missing overlay just leaves the strip
        # gracefully off with last_error set instead of failing loudly.
        self._enabled = self._load_settings().get("enabled", True)

    # ------------------------------------------------------------------ status

    @staticmethod
    def hardware_available():
        """True iff /dev/spidev0.0 exists. Doesn't probe — opening is what
        actually validates, but this is a fast pre-check for the UI gate."""
        return os.path.exists("/dev/spidev0.0")

    @property
    def enabled(self):
        return self._enabled

    @property
    def running(self):
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    @property
    def state(self):
        with self._lock:
            return self._state

    @property
    def last_error(self):
        with self._lock:
            return self._last_error

    def set_drive_predicate(self, predicate):
        """Replace the runtime gate that decides whether each tick drives
        real frames (True) or zero frames (False). ``None`` means
        "always drive". Worker checks the predicate every tick; a flaky
        predicate that raises is treated as True so a broken gate never
        leaves the strip stuck dark.
        """
        with self._lock:
            self._drive_predicate = predicate

    def status(self):
        """Snapshot for the API. Cheap; safe to call frequently."""
        gated = False
        if self._drive_predicate is not None:
            try:
                gated = not bool(self._drive_predicate())
            except Exception:
                gated = False
        with self._lock:
            return {
                "available": self.hardware_available(),
                "enabled": self._enabled,
                "running": self._thread is not None and self._thread.is_alive(),
                "state": self._state,
                "states": list(VALID_STATES),
                "effects": sorted(VALID_EFFECTS),
                "effect": self._effect[0] if self._effect else None,
                "last_error": self._last_error,
                "gated": gated,
            }

    # ----------------------------------------------------------------- control

    def set_enabled(self, enabled):
        """Toggle the feature on/off. Persists. Starts/stops the thread.

        Disabling resets the in-memory state to ``off`` so the next status()
        snapshot agrees with what's actually on the wire (dark strip).
        """
        enabled = bool(enabled)
        with self._lock:
            self._enabled = enabled
            self._save_settings()
        if enabled:
            self.start()
        else:
            self.stop()
            with self._lock:
                self._state = "off"
                self._frame = 0
                self._transition = None
                self._effect = None
        return {"success": True, "enabled": enabled}

    def start(self):
        """Open SPI and start the animation thread. Idempotent.

        On hardware failure the controller stays alive in a "no-op" state —
        ``running`` reports False, ``last_error`` carries the reason, and
        the rest of Minus keeps running. The user can flip the toggle off
        and back on to retry after fixing wiring / installing the overlay.

        Crucially: if a previous thread is still winding down (e.g. a
        rapid disable→enable cycle from the UI), wait for it to fully
        exit before opening a new SPI handle. Two threads writing to
        /dev/spidev0.0 at the same time produces garbled frames that
        the strip renders as "flashing all the colours".
        """
        # Fast path: already running — leave it alone (idempotent).
        if self._thread is not None and self._thread.is_alive():
            return
        # Reap a dead/dying thread (worker that self-exited via the failure
        # tripwire, or a stop() that's already joined). Outside the lock so
        # we don't deadlock with the worker's exit path.
        prior = self._thread
        if prior is not None:
            prior.join(timeout=2.0)
            if prior.is_alive():
                logger.warning(
                    "[StatusLED] previous thread still alive after 2s "
                    "join; refusing to start a second SPI writer")
                return
        with self._lock:
            # Re-check under the lock — another caller may have raced.
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = None
            # Make sure any previous leds handle is closed before we open
            # a new one. Belt-and-suspenders; stop() already does this.
            old = self._leds
            self._leds = None
            if old is not None:
                try:
                    old.close()
                except Exception:
                    pass
            try:
                self._leds = self._leds_factory()
            except Exception as e:
                msg = f"could not open SPI hardware: {e}"
                logger.warning(f"[StatusLED] {msg}")
                self._leds = None
                self._last_error = msg
                return
            self._stop_event.clear()
            self._frame = 0
            self._transition = None
            self._last_rendered = None
            self._last_written = None
            self._consecutive_render_errors = 0
            self._last_error = None
            t = threading.Thread(
                target=self._run, name="status-leds", daemon=True)
            self._thread = t
            t.start()
            logger.info(
                f"[StatusLED] started, initial state={self._state!r}")

    def stop(self):
        """Stop the thread and blank + close the strip. Idempotent.

        Keeps ``self._thread`` populated until join() returns so a racing
        ``start()`` cannot spawn a second SPI writer while we're still
        winding down. The thread reference is cleared on the way out.
        """
        # Snapshot the thread reference but DO NOT clear it yet — that
        # was the original bug that let two SPI writers coexist briefly.
        t = self._thread
        if t is None:
            # Still close any lingering leds handle if start() opened one
            # but never spawned the thread (e.g. factory succeeded but
            # something else raised between).
            leds = self._leds
            self._leds = None
            if leds is not None:
                try:
                    leds.close()
                except Exception:
                    pass
            return
        self._stop_event.set()
        t.join(timeout=2.0)
        with self._lock:
            self._thread = None
        leds = self._leds
        self._leds = None
        if leds is not None:
            try:
                leds.close()
            except Exception:
                pass

    def set_state(self, state):
        """Switch to ``state``. Returns True if accepted, False if unknown.

        Safe to call before :meth:`start`. The chosen state is rendered on
        the next tick once the thread is running. Raising on unknown state
        would be friendlier internally but the API endpoint also calls this
        and a False return is easier for the handler to convert to a 400.
        """
        if state not in VALID_STATES:
            return False
        with self._lock:
            if state == self._state:
                return True
            kind = _transition_kind(self._state, state)
            self._state = state
            # Reset frame so animations always start from t=0. Without this,
            # switching from blocking → initializing mid-frame would inherit
            # the blocking frame counter and start partway through its cycle.
            self._frame = 0
            # The worker blends from whatever it rendered last.
            self._transition = (kind, self._last_rendered) if kind else None
        return True

    def play_effect(self, name):
        """Play one-shot effect ``name`` over the current state, then fade
        back to it. Returns True if accepted, False if unknown. A state
        change while it plays is kept and shown when the effect ends."""
        if name not in VALID_EFFECTS:
            return False
        with self._lock:
            self._effect = [name, 0]
        return True

    # ----------------------------------------------------------------- internal

    def _run(self):
        # Local copy so the lock isn't grabbed every tick; state changes are
        # picked up via the next-iteration re-read.
        while not self._stop_event.is_set():
            try:
                with self._lock:
                    state = self._state
                    frame = self._frame
                    self._frame += 1
                    predicate = self._drive_predicate
                    transition = self._transition
                    effect = self._effect
                    effect_frame = 0
                    if effect is not None:
                        effect_frame = effect[1]
                        effect[1] += 1
                # Gate check outside the lock — predicate can do I/O
                # (sysfs reads, etc.) and we don't want it blocking other
                # callers. A raising predicate falls back to "drive" so a
                # bug in the gate never leaves the strip dark forever.
                drive = True
                if predicate is not None:
                    try:
                        drive = bool(predicate())
                    except Exception as e:
                        logger.debug(
                            f"[StatusLED] drive predicate raised: {e}; "
                            f"falling back to drive=True")
                        drive = True
                leds = self._leds
                if leds is not None:
                    n = leds.num_leds
                    t = frame * TICK_S
                    pixels = _RENDERERS.get(state, _render_off)(n, t)
                    if transition is not None:
                        kind, origin = transition
                        dur = WIPE_S if kind == "wipe" else FADE_S
                        if t >= dur or origin is None or len(origin) != n:
                            with self._lock:
                                if self._transition is transition:
                                    self._transition = None
                        elif kind == "wipe":
                            pixels = _wipe(origin, pixels, t / dur)
                        else:
                            pixels = _blend(origin, pixels, t / dur)
                    if effect is not None:
                        et = effect_frame * TICK_S
                        if et >= VALID_EFFECTS[effect[0]]:
                            # Done: hold its last frame this tick, then fade
                            # back to the state from the state's t=0.
                            with self._lock:
                                if self._effect is effect:
                                    self._effect = None
                                    self._frame = 0
                                    self._transition = (
                                        "fade", self._last_rendered)
                            if self._last_rendered is not None:
                                pixels = self._last_rendered
                        else:
                            pixels = _EFFECTS[effect[0]](n, et)
                    self._last_rendered = pixels
                    out = pixels if drive else [(0, 0, 0)] * n
                    now = time.monotonic()
                    if (out != self._last_written
                            or now - self._last_write_time >= REFRESH_S):
                        for i, (r, g, b) in enumerate(out):
                            leds.set_pixel(i, r, g, b)
                        leds.show()
                        self._last_written = out
                        self._last_write_time = now
                # Successful frame — clear any prior error counter / message.
                if self._consecutive_render_errors:
                    with self._lock:
                        self._consecutive_render_errors = 0
                        self._last_error = None
            except Exception as e:
                # Swallow one bad frame — could be transient. After three
                # consecutive failures we conclude the hardware/wiring is
                # gone and stop driving the strip; the user sees `running=
                # False` + `last_error` in the UI and can fix it without
                # the rest of the service having noticed anything.
                with self._lock:
                    self._consecutive_render_errors += 1
                    failures = self._consecutive_render_errors
                    self._last_error = f"render error: {e}"
                logger.warning(
                    f"[StatusLED] render error #{failures}: {e}")
                if failures >= 3:
                    logger.error(
                        f"[StatusLED] disabling strip after {failures} "
                        f"consecutive errors — fix wiring / SPI overlay "
                        f"and toggle off/on to retry")
                    self._stop_event.set()
                    break
            self._stop_event.wait(TICK_S)
        # Cleanup — try a final blank frame so the strip doesn't sit on
        # whatever it was last rendering, then return. We deliberately
        # don't close the SPI handle here: stop() owns the lifecycle, and
        # closing from two places opens a race where a fresh start() in
        # the meantime is operating on a closed handle.
        try:
            if self._leds is not None:
                self._leds.clear()
                self._leds.show()
        except Exception:
            pass

    def _load_settings(self):
        try:
            if SETTINGS_FILE.exists():
                with open(SETTINGS_FILE) as f:
                    return json.load(f) or {}
        except Exception as e:
            logger.warning(f"[StatusLED] could not load settings: {e}")
        return {}

    def _save_settings(self):
        try:
            SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(SETTINGS_FILE, "w") as f:
                json.dump({"enabled": self._enabled}, f, indent=2)
        except Exception as e:
            logger.warning(f"[StatusLED] could not save settings: {e}")


# =====================================================================
# Per-state renderers.
# Pure functions: (num_leds, seconds since the state began) -> one
# (r, g, b) per LED, each 0..255 before the driver's brightness cap.
# The cap leaves ~26 levels per channel, so inputs under ~5 are dark.
# =====================================================================

import math


def _scale(color, amp):
    amp = 0.0 if amp < 0 else 1.0 if amp > 1 else amp
    return (int(round(color[0] * amp)),
            int(round(color[1] * amp)),
            int(round(color[2] * amp)))


def _solid(n, color):
    return [color] * n


def _breath(t, period, floor=0.15):
    """Smooth breath between ``floor`` and 1, starting at the floor. Never
    fully dark, so a breathing strip can't be mistaken for one that is off."""
    return floor + (1.0 - floor) * (0.5 - 0.5 * math.cos(2 * math.pi * t / period))


def _blend(a, b, w):
    """Mix two frames: w=0 is ``a``, w=1 is ``b``."""
    w = 0.0 if w < 0 else 1.0 if w > 1 else w
    return [tuple(int(round(x + (y - x) * w)) for x, y in zip(pa, pb))
            for pa, pb in zip(a, b)]


def _wipe(a, b, progress):
    """``b`` spreading over ``a`` from the centre outwards, soft edged."""
    n = len(b)
    centre = (n - 1) / 2.0
    radius = progress * (centre + 1.5)
    out = []
    for i in range(n):
        w = radius - abs(i - centre) + 0.5
        w = 0.0 if w < 0 else 1.0 if w > 1 else w
        out.append(tuple(int(round(x + (y - x) * w))
                         for x, y in zip(a[i], b[i])))
    return out


def _transition_kind(old, new):
    """How to get from state ``old`` to ``new``: 'wipe', 'fade' or None (cut)."""
    if old in _CUT_STATES or new in _CUT_STATES:
        return None
    if old in _WIPE_FROM and new in _WIPE_TO:
        return "wipe"
    return "fade"


_WHITE = (255, 255, 255)
_GREEN = (0, 255, 0)
_RED = (255, 0, 0)
_AMBER = (255, 90, 0)
_YELLOW = (255, 200, 0)
_BLUE = (0, 0, 255)
_CYAN = (0, 255, 255)
_PURPLE = (150, 0, 255)

_INIT_REV_S = 1.2           # white comet: one trip along the strip
_BLOCKING_LED_S = 0.15      # red eye: time to cross one LED
_NO_SIGNAL_PERIOD_S = 4.0
_AUTONOMOUS_PERIOD_S = 4.0
_WIFI_PERIOD_S = 1.6        # one cyan ripple, centre to edge
_UPDATE_FILL_S = 1.6        # purple bar: fill, hold, fade out
_UPDATE_HOLD_S = 0.3
_UPDATE_FADE_S = 0.5
_ERROR_PHASE_S = 0.25       # red blink half-period


def _render_off(n, t):
    return _solid(n, (0, 0, 0))


def _render_initializing(n, t):
    """White comet running left to right and coming round again, over a
    faint white floor: "working on it"."""
    head = (t / _INIT_REV_S * n) % n
    out = []
    for i in range(n):
        behind = (head - i) % n            # LEDs behind the head
        amp = max(0.0, 1.0 - behind / 3.5) ** 2
        if behind > n - 1:                 # the LED the head is entering
            amp = max(amp, behind - (n - 1))
        out.append(_scale(_WHITE, max(0.08, amp)))
    return out


def _render_idle(n, t):
    return _solid(n, _GREEN)


def _render_blocking(n, t):
    """Red eye gliding end to end and back, soft edged."""
    if n <= 1:
        return _solid(n, _RED)
    span = n - 1
    x = (t / _BLOCKING_LED_S) % (2 * span)
    pos = x if x <= span else 2 * span - x
    return [_scale(_RED, max(0.0, 1.0 - abs(i - pos) / 2.6) ** 2)
            for i in range(n)]


def _render_no_signal(n, t):
    """Slow amber breathing."""
    return _solid(n, _scale(_AMBER, _breath(t, _NO_SIGNAL_PERIOD_S)))


def _paused_bars(n):
    """LED indexes of the two pause bars: two LEDs each, a two-LED gap."""
    if n < 6:
        return set(range(n))
    left = (n - 6) // 2
    return {left, left + 1, left + 4, left + 5}


def _render_paused(n, t):
    """Two steady yellow bars: a pause sign. Steady, and a different shape
    from the breathing amber of ``no_signal``, so "you paused it" can't be
    confused with "the signal is gone"."""
    bars = _paused_bars(n)
    return [_YELLOW if i in bars else (0, 0, 0) for i in range(n)]


def _render_wifi_setup(n, t):
    """Cyan ripple spreading from the centre to both ends, like the waves
    of a Wi-Fi sign, over a dim cyan floor: "connect to me"."""
    centre = (n - 1) / 2.0
    radius = (t % _WIFI_PERIOD_S) / _WIFI_PERIOD_S * (centre + 2.0) - 0.5
    return [_scale(_CYAN, max(
                0.12, max(0.0, 1.0 - abs(abs(i - centre) - radius) / 1.3) ** 2))
            for i in range(n)]


def _render_autonomous(n, t):
    """Slow blue breathing."""
    return _solid(n, _scale(_BLUE, _breath(t, _AUTONOMOUS_PERIOD_S)))


def _render_updating(n, t):
    """Purple bar filling left to right, then fading out and starting
    again: a progress bar. Shown while an update is being installed."""
    u = t % (_UPDATE_FILL_S + _UPDATE_HOLD_S + _UPDATE_FADE_S)
    level = min(1.0, u / _UPDATE_FILL_S) * n
    fade = 1.0
    if u > _UPDATE_FILL_S + _UPDATE_HOLD_S:
        fade = 1.0 - (u - _UPDATE_FILL_S - _UPDATE_HOLD_S) / _UPDATE_FADE_S
    return [_scale(_PURPLE, max(0.0, min(1.0, level - i)) * fade)
            for i in range(n)]


def _render_error(n, t):
    """Fast red blink — 250 ms on, 250 ms off (2 Hz)."""
    on = int(t / _ERROR_PHASE_S + 1e-6) % 2 == 0
    return _solid(n, _RED if on else (0, 0, 0))


_RENDERERS = {
    "off":           _render_off,
    "initializing":  _render_initializing,
    "idle":          _render_idle,
    "blocking":      _render_blocking,
    "paused":        _render_paused,
    "no_signal":     _render_no_signal,
    "autonomous":    _render_autonomous,
    "wifi_setup":    _render_wifi_setup,
    "updating":      _render_updating,
    "error":         _render_error,
}


# =====================================================================
# One-shot effects: (num_leds, seconds since it began) -> frame.
# =====================================================================

def _hue(h):
    """Fully saturated colour for hue ``h`` in 0..1."""
    h = (h % 1.0) * 6.0
    k = int(h)
    f = h - k
    up, down = int(round(255 * f)), int(round(255 * (1 - f)))
    return ((255, up, 0), (down, 255, 0), (0, 255, up),
            (0, down, 255), (up, 0, 255), (255, 0, down))[k % 6]


def _effect_identify(n, t):
    """Rainbow sliding along the strip: no state looks like it, so it says
    "this one" when several boxes are in the room."""
    return [_hue(i / n - t * 0.6) for i in range(n)]


_EFFECTS = {
    "identify": _effect_identify,
}
