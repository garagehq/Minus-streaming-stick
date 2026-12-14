"""The ad-break style lock (photos / vocab / fact) lapses 30 s after a block.

hide() is called by the detection loop on every cycle with nothing showing.
It renewed the lock's 30 s window each time, so the lock never lapsed: the
first style rolled after a restart served every ad until the next restart
(photos all night on minus, 2026-12-12; 227 of 230 blocks "reused").
"""

import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))


def _blocker(visible):
    from ad_blocker import DRMAdBlocker
    b = DRMAdBlocker.__new__(DRMAdBlocker)
    b._test_blocking_until = 0
    b._lock = threading.Lock()
    b._animating = False
    b._animation_direction = None
    b.current_source = 'ocr' if visible else None
    b.is_visible = visible
    b.audio = MagicMock()
    b.minus = None
    b.pipeline = None
    b._current_block_start = None
    b._total_blocking_time = 0.0
    b.CONTENT_KIND_COOLDOWN_SECONDS = 30.0
    b._content_kind_lock_until = 0.0
    for name in ('_set_led_state', '_stop_rotation_thread', '_stop_debug_thread',
                 '_clear_ad_countdown', '_blocking_api_call'):
        setattr(b, name, MagicMock())
    return b


class TestStyleLockLapses(unittest.TestCase):

    def test_idle_hide_does_not_renew_the_lock(self):
        b = _blocker(visible=False)
        b.hide()
        self.assertEqual(b._content_kind_lock_until, 0.0)

    def test_ending_a_block_starts_the_cooldown(self):
        b = _blocker(visible=True)
        before = time.time()
        b.hide()
        self.assertGreaterEqual(b._content_kind_lock_until, before + 29)

    def test_style_is_rolled_again_after_the_cooldown(self):
        b = _blocker(visible=True)
        b.hide()
        b._content_kind_lock_until = time.time() - 1   # 30 s later
        for _ in range(50):          # detection loop, nothing on screen
            b.hide()
        self.assertLess(b._content_kind_lock_until, time.time())


class TestVocabularyFormat(unittest.TestCase):

    def test_entries_fit_the_overlay(self):
        import vocabulary
        keys = set()
        for sp, pron, en, examples in vocabulary.SPANISH_VOCABULARY:
            self.assertNotIn(sp, keys)
            keys.add(sp)
            self.assertGreaterEqual(len(examples), 2, sp)
            for text in (sp, pron, en) + tuple(examples):
                text.encode('latin-1')
            for e in examples:
                self.assertLessEqual(len(e), 48, e)
        self.assertGreaterEqual(len(vocabulary.SPANISH_VOCABULARY), 1491)


if __name__ == '__main__':
    unittest.main()
