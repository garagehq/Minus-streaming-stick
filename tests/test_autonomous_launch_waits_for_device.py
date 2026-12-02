#!/usr/bin/env python3
"""A session that starts before the streaming device connects (every boot: the
Fire TV connects ~1 s after the session starts) must still launch YouTube once
the device is up, not log 'not connected, cannot launch YouTube' and give up."""

import os
import sys
import time
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.dirname(__file__))

import autonomous_mode  # noqa: E402
from test_autonomous_mode import _make_mode, _cleanup_mode  # noqa: E402


class TestLaunchWaitsForDevice(unittest.TestCase):
    def setUp(self):
        self.mode = _make_mode()
        self.dev = self.mode._device_controller
        self.dev.is_connected.return_value = False
        self.mode._launch_youtube = MagicMock(return_value=True)

    def tearDown(self):
        self.mode._running = False
        self.mode._stop_event.set()
        _cleanup_mode(self.mode)

    def test_activate_defers_the_launch_while_disconnected(self):
        self.mode._activate()
        self.assertTrue(self.mode._active)
        self.assertTrue(self.mode._launch_pending)
        self.mode._launch_youtube.assert_not_called()

    def test_pending_launch_runs_once_when_the_device_connects(self):
        self.mode._activate()
        self.assertFalse(self.mode._launch_if_pending())      # still disconnected
        self.dev.is_connected.return_value = True
        self.assertTrue(self.mode._launch_if_pending())
        self.assertFalse(self.mode._launch_if_pending())      # only once
        self.mode._launch_youtube.assert_called_once()

    def test_connected_at_start_launches_immediately(self):
        self.dev.is_connected.return_value = True
        self.mode._activate()
        self.assertFalse(self.mode._launch_pending)
        self.mode._launch_youtube.assert_called_once()

    def test_ending_the_session_drops_the_pending_launch(self):
        self.mode._activate()
        self.mode._deactivate()
        self.assertFalse(self.mode._launch_pending)
        self.dev.is_connected.return_value = True
        self.assertFalse(self.mode._launch_if_pending())
        self.mode._launch_youtube.assert_not_called()

    def test_the_loop_launches_within_seconds_of_the_device_connecting(self):
        """The real monitor loop: session starts disconnected, device connects
        0.3 s later, YouTube launches on the next 1 s poll (not after 15 s)."""
        self.mode._manual_override = True
        self.mode._ensure_youtube_playing = MagicMock(return_value=False)
        self.mode._display_in_use = MagicMock(return_value=False)
        self.mode._running = True
        with patch.object(autonomous_mode, 'LAUNCH_PENDING_POLL', 0.05):
            import threading
            t = threading.Thread(target=self.mode._run_loop, daemon=True)
            t.start()
            time.sleep(0.3)
            self.assertTrue(self.mode._launch_pending)
            self.mode._launch_youtube.assert_not_called()
            self.dev.is_connected.return_value = True
            deadline = time.time() + 2
            while not self.mode._launch_youtube.called and time.time() < deadline:
                time.sleep(0.02)
            self.mode._running = False
            self.mode._stop_event.set()
            t.join(2)
        self.mode._launch_youtube.assert_called_once()
        self.assertFalse(self.mode._launch_pending)


if __name__ == '__main__':
    unittest.main()
