#!/usr/bin/env python3
"""Autonomous mode tidies up after itself and reads YouTube's short ages.

- Session end: YouTube autoplay kept the session's music going for 78 min
  after the 14:00 end (minus 2026-12-21) until the Fire TV slept. Home
  stops it, unless the session ended because someone turned the TV on.
- Ages: YouTube now writes a tile's age short ("7mo ago", "4h ago"); a page
  of tiles with no long-form age wasn't seen as a browse screen.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from autonomous_mode import AutonomousMode  # noqa: E402


class TestHomeAfterSession(unittest.TestCase):

    def setUp(self):
        self.am = AutonomousMode()
        self.ctrl = MagicMock()
        self.ctrl.is_connected.return_value = True
        self.ctrl.send_command.return_value = True
        self.am._device_controller = self.ctrl
        self.am._log_event = lambda *a, **k: None

    def test_presses_home(self):
        self.assertTrue(self.am._go_home_after_session())
        self.ctrl.send_command.assert_called_once_with('home')

    def test_not_when_the_source_is_already_asleep(self):
        """Home would wake it again."""
        self.am.set_signal_present_predicate(lambda: False)
        self.assertFalse(self.am._go_home_after_session())
        self.ctrl.send_command.assert_not_called()

    def test_not_without_a_connected_device(self):
        self.ctrl.is_connected.return_value = False
        self.assertFalse(self.am._go_home_after_session())
        self.am._device_controller = None
        self.assertFalse(self.am._go_home_after_session())

    def test_errors_are_contained(self):
        self.ctrl.send_command.side_effect = RuntimeError('adb')
        self.assertFalse(self.am._go_home_after_session())

    def test_scheduler_skips_it_when_the_display_is_in_use(self):
        """When the TV came on, the remote belongs to the viewer."""
        src = (ROOT / 'src' / 'autonomous_mode.py').read_text()
        i = src.index('                    self._deactivate()\n                    if not display_busy:')
        self.assertIn('self._go_home_after_session()', src[i:i + 200])


class TestCompactVideoAges(unittest.TestCase):

    def _am(self, texts, blocking=False):
        am = AutonomousMode()
        am._ad_blocker = MagicMock()
        am._ad_blocker.last_ocr_texts = texts
        am._blocking_active = lambda: blocking
        return am

    def test_a_grid_of_short_ages_is_a_browse_screen(self):
        texts = ['Watch later', '233K · 7mo ago', 'Lofi beats', '4.9M · 1mo ago',
                 'Jazz radio', '12K · 3d ago']
        self.assertTrue(self._am(texts)._is_youtube_home_screen())

    def test_one_short_age_is_a_playing_video_info_line(self):
        texts = ['Chill Mix', '875K views · 3d ago', 'Subscribe']
        self.assertFalse(self._am(texts)._is_youtube_home_screen())

    def test_not_while_blocking(self):
        texts = ['233K · 7mo ago', '4.9M · 1mo ago']
        self.assertFalse(self._am(texts, blocking=True)._is_youtube_home_screen())

    def test_ad_words_still_win(self):
        texts = ['233K · 7mo ago', '4.9M · 1mo ago', 'Skip in', 'Sponsored']
        self.assertFalse(self._am(texts)._is_youtube_home_screen())

    def test_regex(self):
        R = AutonomousMode.COMPACT_AGE_RE
        for s in ('7mo ago', '1y ago', '12 h ago', '3d ago', '2w ago', '10 min ago', '5hr ago'):
            self.assertTrue(R.search(s), s)
        for s in ('a year ago', 'chicago', 'mo ago', '1999 ago', 'demo ago'):
            self.assertFalse(R.search(s), s)


if __name__ == '__main__':
    unittest.main()
