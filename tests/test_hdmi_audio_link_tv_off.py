#!/usr/bin/env python3
"""A TV that is off is not an HDMI audio desync.

minus 2026-12-19..21: each time the TV went off, the jack read 'off' and the
ELD went empty, and the health monitor logged "HDMI-TX audio link DESYNC
... power-cycle likely required" (4 times). Nothing was wrong: there was no
sink. With the TV off the check is skipped and its state forgotten.
"""

import logging
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from health import HealthMonitor  # noqa: E402


def _hm(tv_on, link_ok):
    hm = HealthMonitor.__new__(HealthMonitor)
    hm.minus = MagicMock()
    hm.minus.audio.is_running = True
    hm._hdmi_tx_audio_link_ok = True
    hm._hdmi_tx_audio_link_details = {}
    hm._hdmi_tx_audio_link_last_logged = True     # was fine before
    hm._check_hdmi_output_connected = lambda: tv_on
    hm._check_hdmi_tx_audio_link = MagicMock(
        return_value=(link_ok, {'jack': 'on' if link_ok else 'off'}))
    return hm


class TestDesyncWithTVOff(unittest.TestCase):

    def test_tv_off_is_not_a_desync(self):
        hm = _hm(tv_on=False, link_ok=False)
        with self.assertNoLogs('health', level=logging.WARNING):
            hm._update_hdmi_tx_audio_link_cache()
        self.assertTrue(hm._hdmi_tx_audio_link_ok)
        hm._check_hdmi_tx_audio_link.assert_not_called()
        self.assertIsNone(hm._hdmi_tx_audio_link_last_logged)

    def test_first_reading_after_the_tv_is_back_does_not_log(self):
        hm = _hm(tv_on=False, link_ok=False)
        hm._update_hdmi_tx_audio_link_cache()
        hm._check_hdmi_output_connected = lambda: True
        with self.assertNoLogs('health', level=logging.WARNING):
            hm._update_hdmi_tx_audio_link_cache()
        self.assertEqual(hm._hdmi_tx_audio_link_last_logged, False)

    def test_a_real_desync_with_the_tv_on_still_warns(self):
        hm = _hm(tv_on=True, link_ok=False)
        with self.assertLogs('health', level=logging.WARNING) as cm:
            hm._update_hdmi_tx_audio_link_cache()
        self.assertIn('DESYNC', cm.output[0])

    def test_unknown_tv_state_still_checks(self):
        hm = _hm(tv_on=None, link_ok=True)
        hm._update_hdmi_tx_audio_link_cache()
        hm._check_hdmi_tx_audio_link.assert_called_once()


if __name__ == '__main__':
    unittest.main()
