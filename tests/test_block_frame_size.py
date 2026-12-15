"""The block overlay is sized from the encoded frame, and that size stays right.

minus, 2026-12-15: after the thermal switch to 2K encode, the frame size was
read from ustreamer's 640x480 placeholder (served before capture starts), and
every block after was laid out for 640x480 on a 2560x1440 frame: the text and
preview small, in the top-left corner. All hardware is mocked.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))


def _jpeg(w, h):
    ok, enc = cv2.imencode('.jpg', np.zeros((h, w, 3), np.uint8))
    assert ok
    return enc.tobytes()


def _blocker(w=640, h=480):
    from ad_blocker import DRMAdBlocker
    b = DRMAdBlocker.__new__(DRMAdBlocker)
    b.ustreamer_port = 9090
    b._frame_width, b._frame_height = w, h
    b._preview_w, b._preview_h, b._preview_padding = int(w * .2), int(h * .2), int(h * .02)
    return b


class TestJpegSize(unittest.TestCase):

    def test_reads_header(self):
        from ad_blocker import DRMAdBlocker
        for w, h in ((640, 480), (2560, 1440), (3840, 2160), (1920, 1080)):
            self.assertEqual(DRMAdBlocker._jpeg_size(_jpeg(w, h)), (w, h))

    def test_garbage_is_none(self):
        from ad_blocker import DRMAdBlocker
        self.assertIsNone(DRMAdBlocker._jpeg_size(b'not a jpeg at all'))
        self.assertIsNone(DRMAdBlocker._jpeg_size(b''))


class TestDetectSkipsPlaceholder(unittest.TestCase):

    def test_offline_placeholder_not_trusted(self):
        b = _blocker(3840, 2160)
        online = iter([False, False, True])
        frames = iter([_jpeg(2560, 1440)])

        def urlopen(url, timeout=None):
            r = MagicMock()
            r.__enter__.return_value.read.return_value = next(frames)
            return r
        with patch.object(b, '_ustreamer_online', side_effect=lambda: next(online)), \
                patch('urllib.request.urlopen', side_effect=urlopen), patch('time.sleep'):
            self.assertEqual(b._detect_frame_resolution(attempts=6), (2560, 1440))

    def test_still_offline_keeps_current_size(self):
        b = _blocker(3840, 2160)
        with patch.object(b, '_ustreamer_online', return_value=False), \
                patch('urllib.request.urlopen') as u, patch('time.sleep'):
            self.assertFalse(b._update_frame_resolution(attempts=3))
            u.assert_not_called()
        self.assertEqual((b._frame_width, b._frame_height), (3840, 2160))


class TestSelfCorrects(unittest.TestCase):

    def test_two_frames_in_a_row_correct_the_size(self):
        b = _blocker(640, 480)
        with patch.object(b, '_ustreamer_online', return_value=True):
            b._check_frame_size(_jpeg(2560, 1440))
            self.assertEqual(b._frame_width, 640)
            b._check_frame_size(_jpeg(2560, 1440))
        self.assertEqual((b._frame_width, b._frame_height), (2560, 1440))
        self.assertEqual((b._preview_w, b._preview_h), (512, 288))

    def test_one_odd_frame_does_nothing(self):
        b = _blocker(2560, 1440)
        with patch.object(b, '_ustreamer_online', return_value=True):
            b._check_frame_size(_jpeg(640, 480))
            b._check_frame_size(_jpeg(2560, 1440))
            b._check_frame_size(_jpeg(640, 480))
        self.assertEqual(b._frame_width, 2560)

    def test_placeholder_while_offline_ignored(self):
        b = _blocker(2560, 1440)
        with patch.object(b, '_ustreamer_online', return_value=False):
            for _ in range(5):
                b._check_frame_size(_jpeg(640, 480))
        self.assertEqual(b._frame_width, 2560)


if __name__ == '__main__':
    unittest.main()
