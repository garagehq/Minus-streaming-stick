"""The block overlay follows ustreamer's encoded frame size.

The thermal mode restarts ustreamer with --encode-scale=2k (2560x1440), but
the ad blocker read the frame size once at startup, so the overlay text and
the preview stayed sized for 3840x2160: too big on the 2K frame (minus,
2026-11-28). Nothing here touches hardware.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))


def _jpeg(w, h):
    ok, buf = cv2.imencode('.jpg', np.zeros((h, w), np.uint8))
    assert ok
    return buf.tobytes()


class _Resp:
    def __init__(self, data):
        self.data = data

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _blocker(w=3840, h=2160):
    from ad_blocker import DRMAdBlocker
    b = DRMAdBlocker.__new__(DRMAdBlocker)
    b.ustreamer_port = 9090
    b._frame_width, b._frame_height = w, h
    b._preview_w, b._preview_h = int(w * 0.2), int(h * 0.2)
    b._preview_padding = int(h * 0.02)
    # /state is a second urlopen call; these tests feed /snapshot only.
    b._ustreamer_online = lambda: None
    return b


class TestFrameSize(unittest.TestCase):

    def test_update_follows_a_2k_encode(self):
        b = _blocker()
        with patch('ad_blocker.urllib.request.urlopen', return_value=_Resp(_jpeg(2560, 1440))):
            self.assertTrue(b._update_frame_resolution())
        self.assertEqual((b._frame_width, b._frame_height), (2560, 1440))
        self.assertEqual((b._preview_w, b._preview_h), (512, 288))
        # The text scales show() sends are derived from the width.
        self.assertEqual(max(3, min(12, b._frame_width // 384)), 6)
        self.assertEqual(max(2, min(5, b._frame_width // 960)), 2)

    def test_unreadable_snapshot_keeps_the_size(self):
        """A just-restarted ustreamer has no frame yet: keep the size we had
        (this used to fall back to 1920x1080)."""
        b = _blocker(2560, 1440)
        with patch('ad_blocker.urllib.request.urlopen', side_effect=OSError('503')), \
             patch('ad_blocker.time.sleep'):
            self.assertFalse(b._update_frame_resolution(attempts=3))
        self.assertEqual((b._frame_width, b._frame_height), (2560, 1440))

    def test_retries_until_the_first_frame(self):
        b = _blocker()
        responses = [OSError('503'), OSError('503'), _Resp(_jpeg(2560, 1440))]
        with patch('ad_blocker.urllib.request.urlopen', side_effect=responses) as uo, \
             patch('ad_blocker.time.sleep'):
            self.assertTrue(b._update_frame_resolution(attempts=6))
        self.assertEqual(uo.call_count, 3)
        self.assertEqual(b._frame_width, 2560)


class TestUstreamerRestartRereadsSize(unittest.TestCase):

    def test_restart_rereads_size_before_reapplying_the_block(self):
        from minus import Minus
        m = Minus.__new__(Minus)
        m.display_connected = False
        m.ustreamer_process = None
        m.ad_blocker = MagicMock()
        m.audio = None
        m.config = MagicMock(ustreamer_port=9090)
        m.device = '/dev/video0'
        m._detected_format = 'NV12'
        m.thermal_degraded = True
        m.THERMAL_CAPTURE_FPS = 30
        m._system_settings = {"capture_fps": 0}
        m._init_v4l2_device = MagicMock()
        order = []
        m.ad_blocker._update_frame_resolution.side_effect = lambda **kw: order.append(('size', kw))
        m._schedule_block_reapply = MagicMock(side_effect=lambda *a, **kw: order.append(('reapply',)))
        proc = MagicMock()
        proc.poll.return_value = None
        with patch('minus.subprocess.run'), patch('minus.time.sleep'), \
             patch('minus.probe_v4l2_device', return_value={'width': 3840, 'height': 2160}), \
             patch('minus.subprocess.Popen', return_value=proc) as popen:
            m._restart_ustreamer(even_without_display=True)
            cmd = popen.call_args[0][0]
        self.assertIn('--encode-scale=2k', cmd)
        self.assertEqual([o[0] for o in order], ['size', 'reapply'])
        self.assertGreater(order[0][1].get('attempts', 1), 1)

    def test_main_loop_is_held_off_while_ustreamer_is_replaced(self):
        """The main loop's "ustreamer process died" check started a second
        ustreamer in the gap between killing the old one and spawning the new
        one; _ustreamer_restarting covers that gap."""
        from minus import Minus
        m = Minus.__new__(Minus)
        m.display_connected = True
        m.ustreamer_process = MagicMock()
        m.ad_blocker = None
        m.audio = None
        m.config = MagicMock(ustreamer_port=9090)
        m.device = '/dev/video0'
        m._detected_format = 'NV12'
        m.thermal_degraded = True
        m._system_settings = {"capture_fps": 0}
        m._init_v4l2_device = MagicMock()
        seen = []
        proc = MagicMock()
        proc.poll.return_value = None

        def popen(*a, **kw):
            seen.append(m._ustreamer_restarting)
            return proc
        with patch('minus.subprocess.run'), patch('minus.time.sleep'),              patch('minus.kill_ustreamer', side_effect=lambda *a, **kw: seen.append(m._ustreamer_restarting)),              patch('minus.probe_v4l2_device', return_value={'width': 3840, 'height': 2160}),              patch('minus.subprocess.Popen', side_effect=popen):
            m._restart_ustreamer()
        self.assertEqual(seen, [True, True])
        self.assertFalse(m._ustreamer_restarting)


if __name__ == '__main__':
    unittest.main()
