"""A waking source gets INITIALIZING within ~1 s, and the TV never shows the
Linux console between screens.

Measured on minus (2026-12-13), Fire TV woken over adb at T:
  before: input locked T+3.5 s, ustreamer saw frames T+14 s, INITIALIZING
          T+21 s, video T+27 s, and the boot console on the TV for ~3 s at
          each of the two screen switches.
  after:  INITIALIZING T+2 s, video T+6.6 s, screen swap 0.12 s, gaps black.
All hardware is mocked.
"""

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))


def _hm(last_signal, ustreamer=(False, ''), receiver=(3840, 2160)):
    from health import HealthMonitor
    hm = HealthMonitor.__new__(HealthMonitor)
    hm.minus = MagicMock()
    hm._last_hdmi_signal = last_signal
    hm._receiver_restore_ok_after = 0.0
    hm._check_hdmi_signal_ustreamer = MagicMock(return_value=ustreamer)
    hm._receiver_resolution = MagicMock(return_value=receiver)
    return hm


class TestReceiverDecidesTheRestore(unittest.TestCase):

    def test_lost_and_receiver_locked_is_signal(self):
        hm = _hm(last_signal=False)
        self.assertEqual(hm._check_hdmi_signal(), (True, '3840x2160'))

    def test_lost_and_receiver_unlocked_stays_lost(self):
        hm = _hm(last_signal=False, receiver=None)
        self.assertEqual(hm._check_hdmi_signal(), (False, ''))

    def test_present_signal_is_ustreamers_call(self):
        # A live capture: the receiver is never queried (it can disturb it)
        hm = _hm(last_signal=True)
        self.assertEqual(hm._check_hdmi_signal(), (False, ''))
        hm._receiver_resolution.assert_not_called()

    def test_flap_guard_waits_for_ustreamer(self):
        import time
        hm = _hm(last_signal=False)
        hm._receiver_restore_ok_after = time.time() + 60
        self.assertEqual(hm._check_hdmi_signal(), (False, ''))
        hm._receiver_resolution.assert_not_called()

    def test_watcher_wakes_the_loop_on_lock(self):
        from health import HealthMonitor
        hm = HealthMonitor(MagicMock(_hdmi_signal_lost=True), check_interval=0.05)
        hm.SIGNAL_WATCH_INTERVAL_S = 0.01
        hm._last_hdmi_signal = False
        hm._hdmi_lost_time = 1.0
        hm._receiver_resolution = MagicMock(return_value=(1920, 1080))
        t = threading.Thread(target=hm._signal_watch_loop, daemon=True)
        t.start()
        try:
            self.assertTrue(hm._wake_event.wait(1.0))
        finally:
            hm._stop_event.set()
            t.join(1.0)

    def test_watcher_quiet_while_restore_runs(self):
        from health import HealthMonitor
        hm = HealthMonitor(MagicMock(_hdmi_signal_lost=False), check_interval=0.05)
        hm.SIGNAL_WATCH_INTERVAL_S = 0.01
        hm._last_hdmi_signal = False
        hm._hdmi_lost_time = 1.0
        hm._receiver_resolution = MagicMock(return_value=(1920, 1080))
        t = threading.Thread(target=hm._signal_watch_loop, daemon=True)
        t.start()
        try:
            self.assertFalse(hm._wake_event.wait(0.2))
        finally:
            hm._stop_event.set()
            t.join(1.0)


class TestQueryDvResolution(unittest.TestCase):

    def test_no_lock_is_none(self):
        import errno
        import v4l2
        with patch('os.open', return_value=99), patch('os.close'), \
                patch('fcntl.ioctl', side_effect=OSError(errno.ENOLCK, 'No locks')):
            self.assertIsNone(v4l2.query_dv_resolution('/dev/video0'))

    def test_locked_reads_width_height(self):
        import struct
        import v4l2

        def ioctl(fd, req, buf, mut):
            struct.pack_into('<III', buf, 0, 0, 3840, 2160)
        with patch('os.open', return_value=99), patch('os.close'), \
                patch('fcntl.ioctl', side_effect=ioctl):
            self.assertEqual(v4l2.query_dv_resolution('/dev/video0'), (3840, 2160))


class TestHideLeavesStandaloneScreens(unittest.TestCase):

    def test_hide_keeps_loading_state(self):
        from ad_blocker import DRMAdBlocker
        b = DRMAdBlocker.__new__(DRMAdBlocker)
        b._test_blocking_until = 0
        b._lock = threading.Lock()
        b._animating = False
        b._animation_direction = None
        b.audio = MagicMock()
        for screen in ('loading', 'no_hdmi_device'):
            b.current_source = screen
            b.is_visible = True
            b.hide()
            self.assertEqual(b.current_source, screen)
            self.assertTrue(b.is_visible)


class TestKmssinkOpensRockchipDirectly(unittest.TestCase):

    def test_driver_name_on_every_kmssink(self):
        src = (ROOT / 'src' / 'ad_blocker.py').read_text()
        sinks = [l for l in src.splitlines() if 'f"kmssink ' in l]
        self.assertTrue(sinks)
        for line in sinks:
            self.assertIn('driver-name=rockchip', line)


class TestRestoreBringsVideoUpOnce(unittest.TestCase):

    def test_no_second_display_rebuild(self):
        from minus import Minus
        m = Minus.__new__(Minus)
        m._startup_waiting_for_signal = False
        m.ad_blocker = MagicMock()
        m.ad_blocker.start.return_value = True
        m.audio = MagicMock()
        m._set_led_state = MagicMock()
        m._restart_ustreamer = MagicMock()
        m._wait_for_ustreamer_frames = MagicMock(return_value=True)
        m._any_hdmi_output_connected = MagicMock(return_value=True)
        m._schedule_audio_reprepare = MagicMock()
        m._on_hdmi_restored()
        m._restart_ustreamer.assert_called_once_with(restart_display=False)
        m.ad_blocker.start.assert_called_once()
        m.ad_blocker.restart.assert_not_called()


class TestHideConsole(unittest.TestCase):

    def test_unbinds_fbcon_and_paints_black(self):
        import console
        with tempfile.TemporaryDirectory() as d:
            vt = Path(d) / 'vtcon1'
            vt.mkdir()
            (vt / 'name').write_text('(M) frame buffer device\n')
            (vt / 'bind').write_text('1\n')
            fb = Path(d) / 'fb0'
            fb.write_bytes(b'\xaa' * 5000)
            with patch.object(console, '_fbcon_vtconsoles', return_value=[str(vt)]), \
                    patch.object(console, '_fb_size', return_value=5000), \
                    patch.object(console, '_FB_DEV', str(fb)):
                self.assertTrue(console.hide_console())
            self.assertEqual((vt / 'bind').read_text(), '0')
            self.assertEqual(fb.read_bytes(), bytes(5000))


if __name__ == '__main__':
    unittest.main()
