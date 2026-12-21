#!/usr/bin/env python3
"""Turning the TV on wakes a Fire TV that has gone to sleep.

minus 2026-12-19 and 12-20: the TV came on to NO SIGNAL and stayed there
until the viewer found the Fire TV remote (2 min 16 s). Autonomous mode
already wakes a sleeping source with Home; the TV coming on now does too.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

import minus as minus_mod  # noqa: E402


def _minus(lost=True, device='fire_tv', connected=True, awake=False):
    m = minus_mod.Minus.__new__(minus_mod.Minus)
    m._hdmi_signal_lost = lost
    m._get_configured_device_type = lambda: device
    ctrl = MagicMock()
    ctrl.is_connected.return_value = connected
    ctrl.is_awake.return_value = awake
    ctrl.send_command.return_value = True
    m.fire_tv_controller = ctrl
    return m, ctrl


class TestTVOnWake(unittest.TestCase):

    def test_sleeping_fire_tv_gets_home(self):
        m, ctrl = _minus()
        self.assertTrue(m._wake_source_after_tv_on(delay_s=0))
        ctrl.send_command.assert_called_once_with('home')

    def test_unknown_wake_state_still_gets_home(self):
        m, ctrl = _minus(awake=None)
        self.assertTrue(m._wake_source_after_tv_on(delay_s=0))

    def test_signal_back_on_its_own_sends_nothing(self):
        """CEC often wakes the source with the TV; then leave it alone."""
        m, ctrl = _minus(lost=False)
        self.assertFalse(m._wake_source_after_tv_on(delay_s=0))
        ctrl.send_command.assert_not_called()

    def test_awake_source_is_not_disturbed(self):
        m, ctrl = _minus(awake=True)
        self.assertFalse(m._wake_source_after_tv_on(delay_s=0))
        ctrl.send_command.assert_not_called()

    def test_only_fire_tv_and_google_tv(self):
        for device in ('roku', 'none', ''):
            m, ctrl = _minus(device=device)
            self.assertFalse(m._wake_source_after_tv_on(delay_s=0), device)
            ctrl.send_command.assert_not_called()
        m, ctrl = _minus(device='google_tv')
        self.assertTrue(m._wake_source_after_tv_on(delay_s=0))

    def test_not_connected_sends_nothing(self):
        m, ctrl = _minus(connected=False)
        self.assertFalse(m._wake_source_after_tv_on(delay_s=0))
        ctrl.send_command.assert_not_called()

    def test_adb_error_is_contained(self):
        m, ctrl = _minus()
        ctrl.send_command.side_effect = RuntimeError('adb gone')
        self.assertFalse(m._wake_source_after_tv_on(delay_s=0))


if __name__ == '__main__':
    unittest.main()
