#!/usr/bin/env python3
"""Tests for thermal-adaptive degradation (src/thermal.py + wiring).

Covers:
- ThermalGovernor hysteresis: sustained-enter, sustained-exit, flapping
  samples don't flap the mode
- sysfs readers (tolerant of missing files; validated against the real
  sysfs when present)
- Minus._on_thermal_change parameter swap/restore round-trip
- ad_blocker framegate: pass-through when off, stable ~30fps rate limit
  when on, instant toggle
"""

import sys
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from thermal import ThermalGovernor, read_max_temp_c, read_cpu_throttled


# =========================================================================
# ThermalGovernor hysteresis
# =========================================================================

class TestGovernorEnter(unittest.TestCase):

    def _gov(self):
        return ThermalGovernor(enter_temp=83, exit_temp=75,
                               enter_sustain=15, exit_sustain=60,
                               throttle_min_temp=78)

    def test_starts_normal(self):
        self.assertFalse(self._gov().degraded)

    def test_throttled_must_sustain_before_entering(self):
        g = self._gov()
        self.assertFalse(g.update(80, True, 0))    # hot sample, timer starts
        self.assertFalse(g.degraded)
        self.assertFalse(g.update(80, True, 10))   # 10s < 15s sustain
        self.assertFalse(g.degraded)
        self.assertTrue(g.update(80, True, 15))    # sustained -> enter
        self.assertTrue(g.degraded)

    def test_throttled_but_cool_does_not_enter(self):
        """Regression: RK3588 reports cpufreq cooling state > 0 while merely
        warm. Live logs showed DEGRADED entered at 65.6°C and 67.5°C, which
        is nowhere near heat-limited and just churned the fps cap and the
        blocking thresholds."""
        g = self._gov()
        for t in range(0, 200, 5):
            g.update(66, True, t)
        self.assertFalse(g.degraded)

    def test_throttled_at_floor_enters(self):
        g = self._gov()
        g.update(78, True, 0)
        self.assertTrue(g.update(78, True, 15))

    def test_hot_without_throttle_still_enters(self):
        """The standalone temperature path must still catch a hot SoC whose
        cooling state we failed to read."""
        g = self._gov()
        g.update(84, False, 0)
        self.assertTrue(g.update(84, False, 15))

    def test_throttled_with_unreadable_temp_enters(self):
        """No temperature reading: trust the kernel's throttle signal."""
        g = self._gov()
        g.update(None, True, 0)
        self.assertTrue(g.update(None, True, 15))

    def test_temp_alone_can_enter(self):
        g = self._gov()
        g.update(84, False, 0)
        self.assertTrue(g.update(84, False, 15))
        self.assertTrue(g.degraded)

    def test_brief_throttle_blip_does_not_enter(self):
        g = self._gov()
        g.update(70, True, 0)
        self.assertFalse(g.update(70, False, 10))  # recovered before sustain
        self.assertFalse(g.update(70, True, 20))   # new blip restarts timer
        self.assertFalse(g.update(70, True, 30))   # only 10s into new streak
        self.assertFalse(g.degraded)

    def test_none_temp_with_throttle_still_enters(self):
        g = self._gov()
        g.update(None, True, 0)
        self.assertTrue(g.update(None, True, 15))

    def test_none_temp_not_throttled_stays_normal(self):
        g = self._gov()
        g.update(None, False, 0)
        self.assertFalse(g.update(None, False, 100))
        self.assertFalse(g.degraded)


class TestGovernorExit(unittest.TestCase):

    def _degraded_gov(self):
        g = ThermalGovernor(enter_temp=83, exit_temp=75,
                            enter_sustain=15, exit_sustain=60)
        g.update(85, True, 0)
        g.update(85, True, 15)
        assert g.degraded
        return g

    def test_exit_requires_cool_and_unthrottled_sustained(self):
        g = self._degraded_gov()
        self.assertFalse(g.update(74, False, 100))   # cool, timer starts
        self.assertFalse(g.update(74, False, 150))   # 50s < 60s
        self.assertTrue(g.update(74, False, 160))    # sustained -> exit
        self.assertFalse(g.degraded)

    def test_cool_but_still_throttled_does_not_exit(self):
        g = self._degraded_gov()
        g.update(74, True, 100)
        self.assertFalse(g.update(74, True, 300))
        self.assertTrue(g.degraded)

    def test_unthrottled_but_hot_does_not_exit(self):
        """Cooling states drop to 0 quickly once load shrinks but the SoC is
        still hot — recovery must wait for real cooling."""
        g = self._degraded_gov()
        g.update(80, False, 100)
        self.assertFalse(g.update(80, False, 300))
        self.assertTrue(g.degraded)

    def test_reheat_during_cooldown_restarts_exit_timer(self):
        g = self._degraded_gov()
        g.update(74, False, 100)
        g.update(84, True, 130)     # reheat mid-cooldown
        g.update(74, False, 140)    # cool again, timer restarts
        self.assertFalse(g.update(74, False, 190))  # only 50s into new streak
        self.assertTrue(g.degraded)
        self.assertTrue(g.update(74, False, 200))
        self.assertFalse(g.degraded)

    def test_borderline_flapping_samples_do_not_flap_mode(self):
        """Alternating hot/cool samples every 5s must never toggle the mode."""
        g = self._degraded_gov()
        changed = []
        t = 100
        for i in range(40):
            changed.append(g.update(74 if i % 2 else 84, bool(i % 2), t))
            t += 5
        self.assertTrue(g.degraded)
        self.assertFalse(any(changed))


# =========================================================================
# sysfs readers
# =========================================================================

class TestSysfsReaders(unittest.TestCase):

    def test_read_max_temp_returns_float_or_none(self):
        t = read_max_temp_c()
        if t is not None:
            self.assertIsInstance(t, float)
            self.assertGreater(t, 0)
            self.assertLess(t, 150)

    def test_read_throttled_returns_bool(self):
        self.assertIn(read_cpu_throttled(), (True, False))

    def test_readers_tolerate_missing_sysfs(self):
        with patch('thermal._THERMAL_ZONE_GLOB', '/nonexistent/zone*'), \
             patch('thermal._COOLING_DEVICE_GLOB', '/nonexistent/cool*'):
            self.assertIsNone(read_max_temp_c())
            self.assertFalse(read_cpu_throttled())


# =========================================================================
# Minus parameter swap/restore
# =========================================================================

class TestMinusThermalSwap(unittest.TestCase):

    def _make_minus(self):
        from minus import Minus
        m = Minus.__new__(Minus)
        m.thermal_degraded = False
        m._thermal_saved_params = None
        m.ad_blocker = MagicMock()
        # Production defaults (mirrors __init__)
        m.OCR_STOP_THRESHOLD = 2
        m.VLM_STOP_THRESHOLD = 2
        m.MIN_BLOCKING_DURATION_BASE = 3.0
        m.MIN_BLOCKING_DURATION_FLOOR_OCR = 1.0
        m.MIN_BLOCKING_DURATION_FLOOR_BOTH = 1.5
        m.MIN_BLOCKING_DURATION_FLOOR_VLM = 0.5
        return m

    def test_enter_swaps_all_params(self):
        m = self._make_minus()
        m._on_thermal_change(True, {'temp_c': 85, 'throttled': True})
        self.assertTrue(m.thermal_degraded)
        # Degraded value tracks the base (base 3 + 2) so the "stickier under
        # throttle" offset survived the base moving 2 -> 3 for the flap fix.
        self.assertEqual(m.OCR_STOP_THRESHOLD,
                         type(m).THERMAL_DEGRADED_PARAMS['OCR_STOP_THRESHOLD'])
        self.assertGreater(m.OCR_STOP_THRESHOLD, 3)
        self.assertEqual(m.VLM_STOP_THRESHOLD, 3)
        self.assertEqual(m.MIN_BLOCKING_DURATION_BASE, 5.0)
        self.assertEqual(m.MIN_BLOCKING_DURATION_FLOOR_VLM, 1.5)
        m.ad_blocker.set_thermal_fps_cap.assert_called_once_with(True)

    def test_exit_restores_exact_originals(self):
        m = self._make_minus()
        m._on_thermal_change(True, {'temp_c': 85, 'throttled': True})
        m._on_thermal_change(False, {'temp_c': 70, 'throttled': False})
        self.assertFalse(m.thermal_degraded)
        self.assertEqual(m.OCR_STOP_THRESHOLD, 2)
        self.assertEqual(m.VLM_STOP_THRESHOLD, 2)
        self.assertEqual(m.MIN_BLOCKING_DURATION_BASE, 3.0)
        self.assertEqual(m.MIN_BLOCKING_DURATION_FLOOR_OCR, 1.0)
        self.assertEqual(m.MIN_BLOCKING_DURATION_FLOOR_BOTH, 1.5)
        self.assertEqual(m.MIN_BLOCKING_DURATION_FLOOR_VLM, 0.5)
        self.assertIsNone(m._thermal_saved_params)
        m.ad_blocker.set_thermal_fps_cap.assert_called_with(False)

    def test_double_enter_does_not_clobber_saved_originals(self):
        """Two consecutive enter events must not save the degraded values as
        'originals' (which would make recovery restore degraded params)."""
        m = self._make_minus()
        m._on_thermal_change(True, {})
        m._on_thermal_change(True, {})
        m._on_thermal_change(False, {})
        self.assertEqual(m.OCR_STOP_THRESHOLD, 2)
        self.assertEqual(m.MIN_BLOCKING_DURATION_BASE, 3.0)

    def test_exit_without_enter_is_safe(self):
        m = self._make_minus()
        m._on_thermal_change(False, {})
        self.assertEqual(m.OCR_STOP_THRESHOLD, 2)

    def test_no_ad_blocker_is_safe(self):
        m = self._make_minus()
        m.ad_blocker = None
        m._on_thermal_change(True, {})
        self.assertTrue(m.thermal_degraded)

    def test_params_dict_covers_only_existing_attrs(self):
        """Every key in THERMAL_DEGRADED_PARAMS must be a real Minus
        blocking parameter (guards against typos going silent via setattr)."""
        m = self._make_minus()
        for key in type(m).THERMAL_DEGRADED_PARAMS:
            self.assertTrue(hasattr(m, key), f"unknown param {key}")


# =========================================================================
# ad_blocker framegate
# =========================================================================

class TestFramegate(unittest.TestCase):

    def _make_blocker(self, rate=30.0):
        from ad_blocker import DRMAdBlocker
        b = DRMAdBlocker.__new__(DRMAdBlocker)
        b._thermal_fps_cap = False
        b._framegate_rate = rate
        b._framegate_credit = 0.0
        b._framegate_last_ts = None
        return b

    def _run_stream(self, blocker, fps, seconds):
        """Feed simulated buffers at `fps` for `seconds`; return forwarded count."""
        from ad_blocker import Gst
        forwarded = 0
        n = int(fps * seconds)
        for i in range(n):
            t = i / fps
            with patch('ad_blocker.time.monotonic', return_value=t):
                if blocker._framegate_probe(None, None, None) == Gst.PadProbeReturn.OK:
                    forwarded += 1
        return forwarded

    def test_passthrough_when_cap_disabled(self):
        b = self._make_blocker()
        self.assertEqual(self._run_stream(b, 60, 2), 120)  # every frame passes

    def test_60fps_input_capped_to_30(self):
        b = self._make_blocker()
        b.set_thermal_fps_cap(True)
        out = self._run_stream(b, 60, 10)
        self.assertAlmostEqual(out / 10.0, 30.0, delta=1.5)

    def test_40fps_input_still_yields_30(self):
        """Token bucket converges on the cap even from a 40fps source
        (forwards 3 of every 4 frames) — the fixed-interval gate this
        replaced collapsed to ~20fps here."""
        b = self._make_blocker()
        b.set_thermal_fps_cap(True)
        out = self._run_stream(b, 40, 10)
        self.assertAlmostEqual(out / 10.0, 30.0, delta=1.5)

    def test_jittery_burst_input_still_capped(self):
        """souphttpsrc delivers MJPEG in bursts; average rate must hold ~30
        with no burst amplification (bucket capped at 1 credit)."""
        from ad_blocker import Gst
        b = self._make_blocker()
        b.set_thermal_fps_cap(True)
        forwarded = 0
        t = 0.0
        n = 0
        # 60fps average delivered as pairs: two frames 1ms apart, then a 32.3ms gap
        while t < 10.0:
            for dt in (0.001, 0.0323):
                with patch('ad_blocker.time.monotonic', return_value=t):
                    if b._framegate_probe(None, None, None) == Gst.PadProbeReturn.OK:
                        forwarded += 1
                t += dt
                n += 1
        self.assertAlmostEqual(forwarded / 10.0, 30.0, delta=2.0)

    def test_slow_input_passes_untouched(self):
        """Input already below the cap (25fps) must not be reduced further."""
        b = self._make_blocker()
        b.set_thermal_fps_cap(True)
        out = self._run_stream(b, 25, 10)
        self.assertAlmostEqual(out / 10.0, 25.0, delta=1.0)

    def test_toggle_restores_full_rate(self):
        b = self._make_blocker()
        b.set_thermal_fps_cap(True)
        b.set_thermal_fps_cap(False)
        self.assertEqual(self._run_stream(b, 60, 1), 60)

    def test_set_cap_idempotent(self):
        b = self._make_blocker()
        b.set_thermal_fps_cap(True)
        b._framegate_last_ts = 123.0
        b.set_thermal_fps_cap(True)  # same value: must not reset gate state
        self.assertEqual(b._framegate_last_ts, 123.0)

    def test_cap_rate_configurable(self):
        """MINUS_THERMAL_FPS_CAP sets _framegate_rate at construction; the
        bucket honors whatever rate is configured."""
        b = self._make_blocker(rate=15.0)
        b.set_thermal_fps_cap(True)
        out = self._run_stream(b, 60, 10)
        self.assertAlmostEqual(out / 10.0, 15.0, delta=1.5)

    def test_pipeline_string_contains_framegate(self):
        """The framegate identity must sit between jpegparse and mppjpegdec
        so drops skip VPU decode."""
        from ad_blocker import DRMAdBlocker
        b = DRMAdBlocker.__new__(DRMAdBlocker)
        b._saved_color_settings = {'saturation': 1.0, 'brightness': 0.0,
                                   'contrast': 1.0, 'hue': 0.0}
        b.ustreamer_port = 9090
        b.plane_id = 192
        b.connector_id = 231
        b.pipeline = None
        b.bus = None
        import threading
        b._build_lock = threading.RLock()
        with patch('ad_blocker.Gst') as mock_gst:
            b._init_pipeline()
            launch = mock_gst.parse_launch.call_args[0][0]
        self.assertIn('identity name=framegate', launch)
        self.assertLess(launch.index('jpegparse'), launch.index('framegate'))
        self.assertLess(launch.index('framegate'), launch.index('mppjpegdec'))


# =========================================================================
# Capture-rate cap: ustreamer itself drops to 30fps while degraded
# =========================================================================

class TestThermalCaptureFps(unittest.TestCase):
    """The display gate sits after the CPU-bound souphttpsrc/jpegparse, so a
    throttled box kept parsing 60fps while showing 30 and built a socket
    backlog (video drifting late against audio). Degraded mode now restarts
    ustreamer with --desired-fps."""

    def setUp(self):
        # tests/test_vlm_decision_sim.py freezes the GLOBAL time.time at import;
        # these tests need a moving clock.
        from datetime import datetime
        p = patch('time.time', lambda: datetime.now().timestamp())
        p.start()
        self.addCleanup(p.stop)
        # The capture rate on its own; the 2K encode while hot is
        # TestThermalEncodeScale's.
        import os
        e = patch.dict(os.environ, {'MINUS_THERMAL_ENCODE_SCALE': 'passthrough'})
        e.start()
        self.addCleanup(e.stop)

    def _make(self, running=True):
        import threading
        from minus import Minus
        m = Minus.__new__(Minus)
        m.thermal_degraded = False
        m._thermal_saved_params = None
        m.ad_blocker = MagicMock()
        m.OCR_STOP_THRESHOLD = 2
        m.VLM_STOP_THRESHOLD = 2
        m.MIN_BLOCKING_DURATION_BASE = 3.0
        m.MIN_BLOCKING_DURATION_FLOOR_OCR = 1.0
        m.MIN_BLOCKING_DURATION_FLOOR_BOTH = 1.5
        m.MIN_BLOCKING_DURATION_FLOOR_VLM = 0.5
        m.THERMAL_CAPTURE_FPS = 30
        m._system_settings = {"capture_fps": 0}   # adaptive mode (opt-in since 2026-10-18)
        m.CAPTURE_FPS_SWITCH_MIN_S = 600.0
        m.CAPTURE_FPS_RESTORE_AFTER_S = 1800.0
        m._thermal_normal_since = 0.0
        m._capture_fps_cap = 0
        m._capture_fps_switch_at = 0.0
        m._capture_fps_lock = threading.Lock()
        m._is_ustreamer_running = lambda: running
        m.restarts = []
        done = threading.Event()

        def fake_restart(even_without_display=False):
            m.restart_kwargs = {'even_without_display': even_without_display}
            m.restarts.append(m._ustreamer_fps_args())   # what the new ustreamer gets
            done.set()
        m._restart_ustreamer = fake_restart
        m._done = done
        return m

    def _wait(self, m):
        self.assertTrue(m._done.wait(2))
        m._done.clear()
        time.sleep(0.05)   # lock release after the restart

    def test_switch_restarts_even_with_the_tv_off(self):
        """With no display, ustreamer still encodes for OCR/VLM/preview, so the
        cap must apply — _restart_ustreamer used to return early without a TV."""
        m = self._make()
        m._on_thermal_change(True, {})
        self._wait(m)
        self.assertEqual(m.restart_kwargs, {'even_without_display': True})

    def test_restart_ustreamer_without_display_skips_only_the_display_pipeline(self):
        from minus import Minus
        m = Minus.__new__(Minus)
        m.display_connected = False
        m.ustreamer_process = None
        m.ad_blocker = MagicMock()
        m.config = MagicMock(ustreamer_port=9090)
        m.device = '/dev/video0'
        m._detected_format = 'NV12'
        m.thermal_degraded = True
        m.THERMAL_CAPTURE_FPS = 30
        m._system_settings = {"capture_fps": 0}   # adaptive mode (opt-in since 2026-10-18)
        m._init_v4l2_device = MagicMock()
        proc = MagicMock()
        proc.poll.return_value = None
        with patch('minus.subprocess.run'), patch('minus.time.sleep'), \
             patch('minus.probe_v4l2_device', return_value={'width': 3840, 'height': 2160}), \
             patch('minus.subprocess.Popen', return_value=proc) as popen:
            m._restart_ustreamer()                         # default: still skipped without a TV
            popen.assert_not_called()
            m._restart_ustreamer(even_without_display=True)
            cmd = popen.call_args[0][0]
        self.assertIn('--desired-fps=30', cmd)
        m.ad_blocker.restart.assert_not_called()           # no TV: display pipeline left alone

    def test_desired_fps_is_the_target(self):
        """ustreamer paces --desired-fps on a fixed schedule now (30.4 fps at 30
        on 1080p60), so the target goes through as is; the old half-frame-early
        compensation (40 for 30) would give ~40 fps."""
        from minus import Minus
        for source, target in ((60, 30), (50, 25), (60, 20), (60, 15), (30, 30)):
            self.assertEqual(Minus._desired_fps_arg(target, source), target)
        self.assertEqual(Minus._desired_fps_arg(0), 0)

    def test_switch_tells_the_health_monitor_it_is_planned(self):
        """ustreamer down for a planned restart read as 'HDMI signal LOST' and
        paused audio (2026-10-16 on minus) — the switch must suppress that."""
        m = self._make()
        m.health_monitor = MagicMock()
        m._on_thermal_change(True, {})
        self._wait(m)
        m.health_monitor.suppress_transitions.assert_called_once_with(20)

    def test_health_monitor_suppression_window(self):
        from health import HealthMonitor
        hm = HealthMonitor.__new__(HealthMonitor)
        hm._suppress_until = 0.0
        hm._update_hdmi_tx_audio_link_cache = MagicMock()
        hm.get_status = MagicMock(return_value=MagicMock(hdmi_signal=False))
        hm._start_time = time.time() - 3600
        hm.startup_grace_period = 30.0
        hm._last_hdmi_signal = True
        hm._on_hdmi_lost = MagicMock()
        hm.suppress_transitions(20)
        hm._check_and_recover()                 # ustreamer briefly down: ignored
        hm._on_hdmi_lost.assert_not_called()
        self.assertTrue(hm._last_hdmi_signal)   # nothing recorded meanwhile

    def test_args_follow_thermal_state(self):
        m = self._make()
        self.assertEqual(m._ustreamer_fps_args(), [])
        m.thermal_degraded = True
        self.assertEqual(m._ustreamer_fps_args(), ['--desired-fps=30'])
        self.assertEqual(m._capture_fps_cap, 30)

    def test_degraded_restarts_ustreamer_at_30_and_back(self):
        m = self._make()
        m._on_thermal_change(True, {'temp_c': 85, 'throttled': True})
        self._wait(m)
        self.assertEqual(m.restarts, [['--desired-fps=30']])
        m._capture_fps_switch_at = 0.0                     # skip the rate limit
        m._on_thermal_change(False, {'temp_c': 70, 'throttled': False})
        self.assertEqual(len(m.restarts), 1)               # not yet: must stay cool first
        self.assertEqual(m._maybe_switch_capture_fps(), 'cooling')
        later = m._thermal_normal_since + m.CAPTURE_FPS_RESTORE_AFTER_S + 1
        self.assertEqual(m._maybe_switch_capture_fps(now=later), 'switching')
        self._wait(m)
        self.assertEqual(m.restarts[-1], [])               # back to source rate
        self.assertEqual(m._capture_fps_cap, 0)

    def test_reheating_while_cooling_keeps_30(self):
        m = self._make()
        m._on_thermal_change(True, {})
        self._wait(m)
        m._on_thermal_change(False, {})
        m._on_thermal_change(True, {})                     # hot again before the restore
        self.assertEqual(m._maybe_switch_capture_fps(now=time.time() + 99999), 'unchanged')
        self.assertEqual(len(m.restarts), 1)

    def test_rate_limited_switch_is_retried_on_a_later_tick(self):
        m = self._make()
        m._on_thermal_change(True, {})
        self._wait(m)
        m._on_thermal_change(False, {})
        m._thermal_normal_since -= m.CAPTURE_FPS_RESTORE_AFTER_S + 1   # cool long enough...
        m._capture_fps_switch_at = time.time()                          # ...but switched just now
        self.assertEqual(len(m.restarts), 1)
        self.assertEqual(m._maybe_switch_capture_fps(), 'rate-limited')
        later = m._capture_fps_switch_at + m.CAPTURE_FPS_SWITCH_MIN_S + 1
        self.assertEqual(m._maybe_switch_capture_fps(now=later), 'switching')
        self._wait(m)
        self.assertEqual(m.restarts[-1], [])

    def test_no_switch_when_nothing_changes_or_ustreamer_down(self):
        m = self._make()
        self.assertEqual(m._maybe_switch_capture_fps(), 'unchanged')
        m2 = self._make(running=False)
        m2.thermal_degraded = True
        self.assertEqual(m2._maybe_switch_capture_fps(), 'not-running')
        self.assertEqual(m2.restarts, [])

    def test_disabled_by_env_value_zero(self):
        m = self._make()
        m.THERMAL_CAPTURE_FPS = 0
        m._system_settings = {"capture_fps": 0}   # adaptive mode (opt-in since 2026-10-18)
        m.thermal_degraded = True
        self.assertEqual(m._ustreamer_fps_args(), [])
        self.assertEqual(m._maybe_switch_capture_fps(), 'unchanged')

    def test_monitor_calls_on_tick_every_sample(self):
        from thermal import ThermalMonitor
        ticks = []
        mon = ThermalMonitor(on_tick=lambda: ticks.append(1))
        with patch('thermal.read_max_temp_c', return_value=50.0), \
             patch('thermal.read_cpu_throttled', return_value=False):
            mon.check_now()
            mon.check_now()
        self.assertEqual(len(ticks), 2)

    def test_both_ustreamer_launch_paths_pass_the_cap(self):
        src = (Path(__file__).resolve().parent.parent / 'minus.py').read_text()
        self.assertEqual(src.count('] + self._ustreamer_fps_args()'), 2)


# =========================================================================
# NO SIGNAL re-trigger while no TV is connected (health.py)
# =========================================================================

class TestNoSignalRetryWithoutTv(unittest.TestCase):
    """With the source AND the TV off, the NO SIGNAL screen can't start, and the
    monitor used to re-trigger _on_hdmi_lost every 5 s forever (1,524x in 2 h on
    minus, each re-stopping audio and spamming the journal)."""

    def setUp(self):
        # tests/test_vlm_decision_sim.py freezes the GLOBAL time.time at import.
        from datetime import datetime
        p = patch('time.time', lambda: datetime.now().timestamp())
        p.start()
        self.addCleanup(p.stop)

    def _make(self, tv_connected):
        from health import HealthMonitor
        hm = HealthMonitor.__new__(HealthMonitor)
        hm._suppress_until = 0.0
        hm._update_hdmi_tx_audio_link_cache = MagicMock()
        hm.get_status = MagicMock(return_value=MagicMock(hdmi_signal=False, hdmi_format=None,
                                                         ustreamer_alive=False, ustreamer_responding=False))
        hm._start_time = time.time() - 3600
        hm.startup_grace_period = 30.0
        hm._last_hdmi_signal = False
        hm._hdmi_lost_time = 0
        hm._last_no_signal_trigger = 0
        hm._no_signal_retry_interval = 0.0
        hm._last_hdmi_output_connected = tv_connected
        hm._last_hdmi_format = None
        hm._is_no_signal_mode_active = MagicMock(return_value=False)
        hm._check_hdmi_output_connected = MagicMock(return_value=tv_connected)
        hm._on_hdmi_lost = MagicMock()
        hm._on_ustreamer_stall = None
        hm.minus = None
        return hm

    def _ticks(self, hm, n=5):
        for _ in range(n):
            try:
                hm._check_and_recover()
            except AttributeError:
                pass   # later sections need attributes this stub doesn't set

    def test_no_retries_without_a_tv(self):
        hm = self._make(tv_connected=False)
        self._ticks(hm)
        hm._on_hdmi_lost.assert_not_called()
        self.assertGreater(hm._hdmi_lost_time, 0)   # restore path still armed

    def test_screen_comes_up_once_a_tv_is_connected(self):
        hm = self._make(tv_connected=False)
        self._ticks(hm, 2)
        hm._check_hdmi_output_connected.return_value = True
        hm._last_hdmi_output_connected = True
        self._ticks(hm, 1)
        hm._on_hdmi_lost.assert_called_once()


class TestStartupNoSignalRetryNeedsATv(unittest.TestCase):
    """The startup wait loop (box booted with no input) also retried the NO
    SIGNAL screen every 10 s with no TV: 236x in 40 min on minus."""

    def test_retry_is_gated_on_a_connected_tv(self):
        src = (Path(__file__).resolve().parent.parent / 'minus.py').read_text()
        i = src.index('# Retry no-signal display periodically if it failed initially')
        block = src[i:i + 700]
        self.assertIn('_hdmi_output_connected()', block)
        self.assertLess(block.index('_hdmi_output_connected()'), block.index('start_no_signal_mode()'))

    def test_helper_reads_the_drm_connectors(self):
        import tempfile
        import health
        with tempfile.TemporaryDirectory() as d:
            for name, state in (('card0-HDMI-A-1', 'disconnected'), ('card0-HDMI-A-2', 'disconnected')):
                Path(d, name).mkdir()
                Path(d, name, 'status').write_text(state + '\n')
            real = Path
            with patch('health.Path', side_effect=lambda p='.': real(d) if p == '/sys/class/drm' else real(p)):
                self.assertFalse(health.hdmi_output_connected())
                Path(d, 'card0-HDMI-A-2', 'status').write_text('connected\n')
                self.assertTrue(health.hdmi_output_connected())


class TestFixedCaptureFps(unittest.TestCase):
    """Default since 2026-10-18: capture fixed at 30 fps, never switched.

    Each 60<->30 switch restarted ustreamer, which dropped the block on screen
    mid-ad, rebuilt audio and moved the video latency under the audio delay."""

    def _make(self, settings=None):
        from minus import Minus
        m = Minus.__new__(Minus)
        m.THERMAL_CAPTURE_FPS = 30
        m.thermal_degraded = False
        if settings is not None:
            m._system_settings = settings
        return m

    def test_default_is_30_whatever_the_temperature(self):
        m = self._make({})
        for degraded in (False, True, False):
            m.thermal_degraded = degraded
            self.assertEqual(m._wanted_capture_fps(), 30)
        self.assertEqual(m._ustreamer_fps_args(), ['--desired-fps=30'])

    def test_thermal_changes_never_restart_ustreamer(self):
        """With the thermal 2K encode turned off, the capture rate alone never
        restarts ustreamer."""
        import os
        import threading
        m = self._make({})
        m._capture_fps_lock = threading.Lock()
        m._capture_fps_cap = 30
        m._capture_fps_switch_at = 0.0
        m._restart_ustreamer = MagicMock()
        with patch.dict(os.environ, {'MINUS_THERMAL_ENCODE_SCALE': 'passthrough'}):
            for degraded in (True, False, True):
                m.thermal_degraded = degraded
                self.assertEqual(m._maybe_switch_capture_fps(), 'unchanged')
        m._restart_ustreamer.assert_not_called()


    def test_setting_zero_brings_back_the_source_rate(self):
        m = self._make({'capture_fps': 0})
        self.assertEqual(m._wanted_capture_fps(), 0)
        m.thermal_degraded = True
        self.assertEqual(m._wanted_capture_fps(), 30)

    def test_env_overrides_and_junk_falls_back_to_30(self):
        import os
        m = self._make({'capture_fps': 'junk'})
        self.assertEqual(m._wanted_capture_fps(), 30)
        with patch.dict(os.environ, {'MINUS_CAPTURE_FPS': '0'}):
            self.assertEqual(m._wanted_capture_fps(), 0)


class TestThermalEncodeScale(unittest.TestCase):
    """While thermally degraded ustreamer encodes at 2K (RGA downscale) instead
    of the 4K source resolution; back to passthrough once the box has stayed
    cool for CAPTURE_FPS_RESTORE_AFTER_S. minus, 2026-11-28: 84-85 C, display
    at 13 fps, still encoding 4K."""

    def _make(self):
        import threading
        from minus import Minus
        m = Minus.__new__(Minus)
        m.THERMAL_CAPTURE_FPS = 30
        m._system_settings = {}
        m.thermal_degraded = False
        m._thermal_normal_since = time.time()
        m._capture_fps_lock = threading.Lock()
        m._capture_fps_cap = 30
        m._encode_scale_running = 'passthrough'
        m._capture_fps_switch_at = 0.0
        m.CAPTURE_FPS_SWITCH_MIN_S = 600
        m.CAPTURE_FPS_RESTORE_AFTER_S = 1800
        m._is_ustreamer_running = lambda: True
        m._hdmi_signal_lost = False
        m.ad_blocker = None
        m.health_monitor = MagicMock()
        m._restart_ustreamer = MagicMock()
        return m

    def _wait(self, m):
        for _ in range(100):
            if not m._capture_fps_lock.locked() and m._restart_ustreamer.called:
                return
            time.sleep(0.01)

    def test_scale_follows_the_thermal_state(self):
        m = self._make()
        self.assertEqual(m._ustreamer_encode_args(), ['--encode-scale=passthrough'])
        m.thermal_degraded = True
        self.assertEqual(m._ustreamer_encode_args(), ['--encode-scale=2k'])
        self.assertEqual(m._encode_scale_running, '2k')

    def test_hot_switches_to_2k_at_once(self):
        m = self._make()
        m.thermal_degraded = True
        self.assertEqual(m._maybe_switch_capture_fps(), 'switching')
        self._wait(m)
        m._restart_ustreamer.assert_called_once_with(even_without_display=True)
        m.health_monitor.suppress_transitions.assert_called_once_with(20)

    def test_back_to_4k_only_after_staying_cool(self):
        m = self._make()
        m._encode_scale_running = '2k'          # running hot
        m.thermal_degraded = False
        m._thermal_normal_since = time.time() - 60
        self.assertEqual(m._maybe_switch_capture_fps(), 'cooling')
        m._thermal_normal_since = time.time() - 1801
        self.assertEqual(m._maybe_switch_capture_fps(), 'switching')
        self._wait(m)
        m._restart_ustreamer.assert_called_once()

    def test_hovering_at_the_trip_point_switches_once(self):
        m = self._make()
        m.thermal_degraded = True
        self.assertEqual(m._maybe_switch_capture_fps(), 'switching')
        self._wait(m)
        m._encode_scale_running = '2k'          # what the restart recorded
        m.thermal_degraded = False
        m._thermal_normal_since = time.time()
        self.assertEqual(m._maybe_switch_capture_fps(), 'cooling')
        m.thermal_degraded = True
        self.assertEqual(m._maybe_switch_capture_fps(), 'unchanged')
        self.assertEqual(m._restart_ustreamer.call_count, 1)

    def test_fixed_scale_never_switches(self):
        import os
        m = self._make()
        m._encode_scale_running = '2k'
        with patch.dict(os.environ, {'MINUS_ENCODE_SCALE': '2k'}):
            for degraded in (False, True, False):
                m.thermal_degraded = degraded
                self.assertEqual(m._wanted_encode_scale(), '2k')
                self.assertEqual(m._maybe_switch_capture_fps(), 'unchanged')
        m._restart_ustreamer.assert_not_called()

    def test_no_switch_without_a_picture(self):
        m = self._make()
        m.thermal_degraded = True
        m._hdmi_signal_lost = True
        self.assertEqual(m._maybe_switch_capture_fps(), 'no-signal')
        m._restart_ustreamer.assert_not_called()

    def test_launch_commands_use_it(self):
        src = (Path(__file__).resolve().parent.parent / 'minus.py').read_text(encoding='utf-8')
        self.assertEqual(src.count('*self._ustreamer_encode_args(),'), 2)
        self.assertNotIn("'--encode-scale=passthrough',", src)

class TestLoneHotZoneIsIgnored(unittest.TestCase):
    """minus 10-16..10-18: every unforced DEGRADED entry read exactly 85.0 C
    with the rest of the die near 70 and back to normal a minute later."""

    ZONES = [('soc-thermal', 69.3), ('bigcore0-thermal', 69.3), ('bigcore1-thermal', 69.3),
             ('littlecore-thermal', 70.2), ('center-thermal', 68.4), ('gpu-thermal', 67.5),
             ('npu-thermal', 68.4)]

    def test_one_zone_at_85_with_the_die_at_70_is_ignored(self):
        import thermal
        zones = self.ZONES[:6] + [('npu-thermal', 85.0)]
        temp, rejected = thermal.pick_temp_c(zones)
        self.assertEqual(temp, 70.2)
        self.assertEqual(rejected[0], 'npu-thermal')

    def test_real_heat_moves_every_zone_and_still_trips(self):
        import thermal
        hot = [(n, t + 15.0) for n, t in self.ZONES]
        temp, rejected = thermal.pick_temp_c(hot)
        self.assertEqual(temp, 85.2)
        self.assertIsNone(rejected)
        g = thermal.ThermalGovernor(enter_temp=83, exit_temp=75, enter_sustain=15, exit_sustain=60)
        for t in range(0, 20, 5):
            g.update(temp, False, t)
        self.assertTrue(g.degraded)

    def test_the_spike_never_reaches_the_governor(self):
        import thermal
        g = thermal.ThermalGovernor(enter_temp=83, exit_temp=75, enter_sustain=15, exit_sustain=60)
        zones = self.ZONES[:6] + [('npu-thermal', 85.0)]
        for t in range(0, 60, 5):
            g.update(thermal.pick_temp_c(zones)[0], False, t)
        self.assertFalse(g.degraded)

    def test_hot_spot_within_the_spread_counts(self):
        import thermal
        zones = self.ZONES[:6] + [('bigcore0-thermal', 76.0)]
        self.assertEqual(thermal.pick_temp_c(zones), (76.0, None))

    def test_too_few_zones_to_judge(self):
        import thermal
        self.assertEqual(thermal.pick_temp_c([('a', 85.0), ('b', 60.0)])[0], 85.0)
        self.assertEqual(thermal.pick_temp_c([]), (None, None))


if __name__ == '__main__':
    unittest.main(verbosity=2)


class TestCaptureSwitchWaitsForASignal(unittest.TestCase):
    """With no input the switch rebuilt the video pipeline over the NO SIGNAL
    screen (review finding, 2026-10-17); it now waits for a picture."""

    def _make(self, **kw):
        import threading
        from minus import Minus
        m = Minus.__new__(Minus)
        m.thermal_degraded = True
        m.THERMAL_CAPTURE_FPS = 30
        m._system_settings = {"capture_fps": 0}   # adaptive mode (opt-in since 2026-10-18)
        m.CAPTURE_FPS_SWITCH_MIN_S = 600.0
        m.CAPTURE_FPS_RESTORE_AFTER_S = 1800.0
        m._thermal_normal_since = 0.0
        m._capture_fps_cap = 0
        m._capture_fps_switch_at = 0.0
        m._capture_fps_lock = threading.Lock()
        m._is_ustreamer_running = lambda: True
        m._hdmi_signal_lost = kw.get('lost', False)
        m.ad_blocker = MagicMock(current_source=kw.get('source', 'stream'))
        m._restart_ustreamer = MagicMock()
        return m

    def test_no_switch_while_the_signal_is_lost(self):
        self.assertEqual(self._make(lost=True)._maybe_switch_capture_fps(), 'no-signal')

    def test_no_switch_over_the_no_signal_screen(self):
        for src in ('no_hdmi_device', 'loading'):
            self.assertEqual(self._make(source=src)._maybe_switch_capture_fps(), 'no-signal')

    def test_switches_once_the_picture_is_back(self):
        self.assertEqual(self._make()._maybe_switch_capture_fps(), 'switching')
