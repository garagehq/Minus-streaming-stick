#!/usr/bin/env python3
"""A skipped ad's block ends through the normal end path.

minus, 2026-10-30: "[SKIP] Forcing unblock after skip" cleared the flags and
blocking_source itself. d1 vote history still held the ad's "yes"
votes, so the next decision logged "d1 detected ad ... No (p=0.0004)", and
the block's end was logged "stopped by unknown" (3x in 25 min).
"""

import logging
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))

import test_static_resume_release as tsr  # noqa: E402


class TestSkipRelease(unittest.TestCase):

    def _blocking(self):
        m = tsr.TestStaticResumeRelease._minus(self)
        m._skip_release = False
        m.ocr_ad_detected = True
        m.d1_ad_detected = True
        m._update_blocking_state()
        self.assertTrue(m.ad_detected)
        m.blocking_start_time = time.time()          # inside the min duration
        m._current_min_blocking_duration = lambda: 5.0
        m.d1_decision_history.extend([True] * 6)    # the ad's own votes
        return m

    def _skip(self, m):
        # What _unblock_after_skip leaves behind.
        m.ocr_ad_detected = False
        m.d1_ad_detected = False
        m._skip_release = True

    def test_skip_ends_the_block_and_clears_d1_history(self):
        m = self._blocking()
        self._skip(m)
        with self.assertLogs(level=logging.WARNING) as logs:
            m._update_blocking_state()
        self.assertFalse(m.ad_detected)
        self.assertIsNone(m.blocking_source)
        self.assertEqual(len(m.d1_decision_history), 0)
        self.assertFalse(m._skip_release)
        self.assertTrue(any('stopped by SKIP' in l for l in logs.output), logs.output)

    def test_skip_overrides_the_ad_clock(self):
        m = self._blocking()
        m._ad_clock_says_playing = lambda now: True
        self._skip(m)
        m._update_blocking_state()
        self.assertFalse(m.ad_detected)

    def test_skip_thread_keeps_blocking_source_for_the_tick(self):
        src = (ROOT / 'minus.py').read_text()
        body = src[src.index('def _unblock_after_skip'):src.index('threading.Thread(target=_unblock_after_skip')]
        self.assertIn('self._skip_release = True', body)
        self.assertNotIn('self.blocking_source = None', body)


if __name__ == '__main__':
    unittest.main(verbosity=2)


class TestSkipVerified(unittest.TestCase):
    """minus, 2026-10-30 04:49: the skip press landed while "Skip in 1" was
    still counting, the forced unblock ran anyway, and the ad's sound played
    for ~2 s until it re-blocked. The unblock now waits for an OCR read taken
    after the press and keeps the block if the ad is still there."""

    def test_still_showing(self):
        import minus as M
        f = M.Minus._ad_still_showing_after_skip
        self.assertTrue(f(['Sponsored • Join Us Today', '90+', 'Skip I']))
        self.assertTrue(f(['Skip in', '3']))
        self.assertFalse(f(['CLEAN BANDIT']))
        self.assertFalse(f([]))
        self.assertFalse(f(None))

    def test_unblock_thread_checks_before_releasing(self):
        src = (ROOT / 'minus.py').read_text()
        body = src[src.index('def _unblock_after_skip'):src.index('threading.Thread(target=_unblock_after_skip')]
        check = body.index('_ad_still_showing_after_skip')
        self.assertLess(check, body.index('self._skip_release = True'))
        self.assertLess(check, body.index('self.audio.unmute()'))
        self.assertIn('last_ocr_texts_time', body)
        # minus 05:47: the first reads after a press lag the screen. A miss
        # needs every read across the window; one clean read releases.
        self.assertIn('pressed_at + 6.0', body)
        self.assertIn('gone = True', body)
        # A block that already ended must not leave a release behind.
        self.assertLess(body.index('if not self.ad_detected'), body.index('self._skip_release = True'))

    def test_new_block_clears_a_stale_release(self):
        m = TestSkipRelease._blocking(self)   # starts a block
        self.assertFalse(m._skip_release)
        src = (ROOT / 'minus.py').read_text()
        start = src.index('AD BLOCKING STARTED ({self._display_source_label()})')
        self.assertIn('self._skip_release = False', src[start:start + 200])

    def test_retry_flag_resets_when_the_block_ends(self):
        m = TestSkipRelease._blocking(self)
        m._skip_retry_used = True
        m.ocr_ad_detected = False
        m.d1_ad_detected = False
        m._skip_release = True
        m._update_blocking_state()
        self.assertFalse(m._skip_retry_used)


class TestSkipGraceOnlyAfterVerifiedSkip(unittest.TestCase):
    """minus, 2026-12-20 06:31 and 09:08: a skip press missed and paused the
    ad. The 3 s post-skip grace had started at the press, so OCR counted the
    frozen ad's frames as no-ad and the block ended over it ~3 s later; the
    6 s check then logged "Ad still on screen ... keeping the block" for a
    block that was already gone. The grace now starts only once
    _unblock_after_skip has seen the ad go, dated from the press."""

    def _src(self):
        return (ROOT / 'minus.py').read_text()

    def test_press_does_not_start_the_grace(self):
        src = self._src()
        press = src[src.index('if self.try_skip_ad():'):src.index('def _unblock_after_skip')]
        self.assertNotIn('self.last_skip_success_time =', press)

    def test_grace_starts_after_the_ad_is_seen_gone(self):
        src = self._src()
        body = src[src.index('def _unblock_after_skip'):src.index('threading.Thread(target=_unblock_after_skip')]
        sets = body.index('self.last_skip_success_time = pressed_at')
        # After the miss verdict has returned, and only on a confirmed skip.
        self.assertGreater(sets, body.index('"[SKIP] Ad still on screen 6 s after the skip press "'))
        self.assertGreater(sets, body.rindex('if gone:', 0, sets))
        # Set even when the block already ended on its own, before the release.
        self.assertLess(sets, body.index('if not self.ad_detected'))
        self.assertLess(sets, body.index('self._skip_release = True'))

    def test_grace_is_the_only_writer_outside_init(self):
        src = self._src()
        writes = [i for i in range(len(src))
                  if src.startswith('self.last_skip_success_time =', i)]
        self.assertEqual(len(writes), 2, 'one in __init__, one after a verified skip')
