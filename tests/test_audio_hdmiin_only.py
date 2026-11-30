"""Audio capture never falls back from the HDMI input to another sound card.

Seen live on minus 2026-11-28: after a restart the HDMI-in pipeline (hw:4,0) missed
PLAYING by a moment while the source re-synced, start() moved on through the fixed
candidate list to hw:3,0 (the analog es8316 codec), which starts fine and records
silence. Nothing ever switched back, so 'No Blocking Without Sound' held back every
block. When /proc/asound/cards names an 'hdmiin' card it is now the only candidate,
and start() retries it instead of moving on.
"""
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


def _make(hdmiin_present):
    from audio import AudioPassthrough
    with patch('audio.hdmiin_card_present', return_value=hdmiin_present):
        return AudioPassthrough(capture_device='hw:4,0', playback_device='hw:0,0')


class TestHdmiinOnly(unittest.TestCase):
    def test_hdmiin_card_is_the_only_candidate(self):
        self.assertEqual(_make(True)._capture_device_candidates, ['hw:4,0'])

    def test_without_an_hdmiin_card_the_old_list_is_kept(self):
        c = _make(False)._capture_device_candidates
        self.assertEqual(c[0], 'hw:4,0')
        self.assertIn('hw:3,0', c)

    def test_start_retries_the_hdmi_input_instead_of_falling_back(self):
        ap = _make(True)
        tried = []

        def init_pipeline():
            tried.append(ap.capture_device)
            ap.pipeline = None            # pipeline creation fails every time
        with patch.object(ap, '_init_pipeline', side_effect=init_pipeline), \
             patch('audio.time.sleep'):
            self.assertFalse(ap.start())
        self.assertEqual(tried, ['hw:4,0'] * 4)

    def test_start_succeeds_on_a_later_round(self):
        ap = _make(True)
        calls = []
        pipe = MagicMock()
        import audio
        pipe.set_state.return_value = audio.Gst.StateChangeReturn.SUCCESS

        def init_pipeline():
            calls.append(ap.capture_device)
            ap.pipeline = pipe if len(calls) >= 2 else None
        with patch.object(ap, '_init_pipeline', side_effect=init_pipeline), \
             patch('audio.time.sleep'), patch('audio.threading.Thread'):
            self.assertTrue(ap.start())
        self.assertEqual(ap.capture_device, 'hw:4,0')
        self.assertEqual(len(calls), 2)


if __name__ == '__main__':
    unittest.main()
