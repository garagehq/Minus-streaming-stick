"""
Minus boot splash, INITIALIZING and NO SIGNAL screens (src/boot_screen.py,
DRMAdBlocker's loading / no-signal pipelines, plymouth/minus,
tools/install_boot_screen.sh, tools/render_screens.py output).

Run: python3 -m unittest tests.test_boot_screen
"""
import json
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'src'))

import boot_screen as bs  # noqa: E402

ASSETS = REPO / 'assets' / 'screens' / 'minus'
SCRIPT = REPO / 'plymouth' / 'minus' / 'minus.script'


def _nv12(b):
    import numpy as np
    a = np.frombuffer(b, np.uint8)
    return a[:bs.W * bs.H].reshape(bs.H, bs.W), a[bs.W * bs.H:].reshape(bs.H // 2, bs.W // 2, 2)


class TestAssets(unittest.TestCase):

    def test_everything_the_splash_and_screens_load_exists(self):
        for name in ('no_signal_background.png', 'no_signal_block.png',
                     'no_signal_block_nocursor.png', 'no_signal_block_glitch.png',
                     'initializing_background.png', 'initializing_cursor.png', 'layout.json'):
            self.assertTrue((ASSETS / name).exists(), name)
        script = SCRIPT.read_text(encoding='utf-8')
        for name in sorted(set(re.findall(r'"([a-z_0-9]+\.png)"', script))):
            self.assertTrue((ASSETS / 'plymouth' / name).exists(), name)
        for d in range(10):
            self.assertTrue((ASSETS / 'plymouth' / f'digit_{d}.png').exists())
        self.assertTrue(bs.available())

    def test_fonts_are_bundled_with_their_licences(self):
        fonts = REPO / 'assets' / 'fonts'
        for name in ('VT323-Regular.ttf', 'IBMPlexMono-Regular.ttf', 'IBMPlexMono-SemiBold.ttf',
                     'OFL-VT323.txt', 'OFL-IBMPlexMono.txt'):
            self.assertTrue((fonts / name).exists(), name)

    def test_script_numbers_match_the_layout(self):
        lay = json.loads((ASSETS / 'layout.json').read_text())['splash']
        script = SCRIPT.read_text(encoding='utf-8')

        def const(name):
            m = re.search(rf'^{name} = ([0-9.]+);', script, re.M)
            self.assertIsNotNone(m, name)
            return float(m.group(1))
        self.assertEqual(const('LOGO_X'), lay['logo']['x'])
        self.assertEqual(const('LOGO_Y'), lay['logo']['y'])
        self.assertEqual(const('CURSOR_X'), lay['cursor']['x'])
        self.assertEqual(const('CURSOR_Y'), lay['cursor']['y'])
        self.assertEqual(const('BAR_X'), lay['bar']['x'])
        self.assertEqual(const('BAR_CY'), lay['bar']['cy'])
        self.assertEqual(const('BAR_SEGMENTS'), lay['bar']['segments'])
        self.assertEqual(const('SEGMENT_W'), lay['bar']['segment_w'])
        self.assertEqual(const('SEGMENT_PAD'), lay['bar']['segment_pad'])
        self.assertEqual(const('PCT_X'), lay['percent']['x'])
        self.assertEqual(const('PCT_Y'), lay['percent']['y'])
        self.assertEqual(const('PCT_ADVANCE'), lay['percent']['advance'])
        self.assertEqual(const('STATUS_X'), lay['status']['x'])
        self.assertEqual(const('STATUS_Y'), lay['status']['y'])

    def test_script_finishes_on_minus_status(self):
        script = SCRIPT.read_text(encoding='utf-8')
        self.assertIn(f'status == "{bs.PLYMOUTH_FINISH}"', script)
        # State written inside functions must be global.x in Plymouth script.
        for name in ('bar', 'finishing', 'frame', 'glitch_left', 'next_glitch', 'lit'):
            self.assertNotRegex(script, rf'\n\s+{name} = ', name)

    def test_disable_switch(self):
        with patch.dict('os.environ', {'MINUS_BOOT_SCREEN': '0'}):
            self.assertFalse(bs.available())


class TestNoSignalScreen(unittest.TestCase):

    def _screen(self):
        t = [0.0]
        s = bs.NoSignalScreen(clock=lambda: t[0])
        return s, t

    def test_frame_is_nv12_1080p(self):
        s, _ = self._screen()
        self.assertEqual(len(s.frame()), bs.W * bs.H * 3 // 2)

    def test_bounces_inside_the_screen(self):
        s, t = self._screen()
        xs, ys = [], []
        for _ in range(2000):
            t[0] += 0.05
            s.frame()
            xs.append(s.x)
            ys.append(s.y)
        self.assertGreaterEqual(min(xs), s.min_x)
        self.assertLessEqual(max(xs), s.max_x)
        self.assertGreaterEqual(min(ys), s.min_y)
        self.assertLessEqual(max(ys), s.max_y)
        # It really travels: both walls in both directions.
        self.assertLess(min(xs), s.min_x + 10)
        self.assertGreater(max(xs), s.max_x - 10)
        self.assertGreater(max(ys) - min(ys), 300)

    def test_no_trails(self):
        """After moving, the frame outside the block and roll band is the
        background again (the dirty-rect restore works)."""
        import numpy as np
        s, t = self._screen()
        for _ in range(37):
            t[0] += 0.05
            s.frame()
        y, uv = _nv12(s.frame())
        x0, y0, w, h = s._prev
        mask = np.ones_like(y, dtype=bool)
        mask[max(y0 - 2, 0):y0 + h + 2, max(x0 - 2, 0):x0 + w + 2] = False
        if s._prev_roll:
            mask[s._prev_roll[0]:s._prev_roll[1]] = False
        self.assertTrue((y[mask] == s.frame_buf.base.y[mask]).all())

    def test_block_is_drawn_where_it_is(self):
        s, t = self._screen()
        t[0] = 100.0                       # roll bar off-screen? doesn't matter
        y, _ = _nv12(s.frame())
        x0, y0, w, h = s._prev
        block = y[y0:y0 + h, x0:x0 + w]
        self.assertGreater(int(block.max()), 200)          # white NO SIGNAL text

    def test_corner_hit_switches_to_glitch(self):
        s, t = self._screen()
        s.x, s.y = s.max_x - 1, s.max_y - 1
        s.vx, s.vy = 6.0, 4.0
        t[0] = 1.0
        s.frame()
        self.assertEqual(s.corner_hits, 1)
        self.assertGreater(s._corner_until, t[0])


class TestInitializingScreen(unittest.TestCase):

    LINES = [('ok', 'HDMI input', '3840x2160 @ 30  NV12'), ('wait', 'VLM', 'loading')]

    def test_lines_redrawn_only_when_they_change(self):
        s = bs.InitializingScreen(clock=lambda: 0.0)
        with patch.object(s, '_draw_lines', wraps=s._draw_lines) as draw:
            s.frame(self.LINES)
            s.frame(self.LINES)
            s.frame(self.LINES + [('ok', 'OCR', 'PP-OCRv6')])
        self.assertEqual(draw.call_count, 2)

    def test_lines_show_up(self):
        s = bs.InitializingScreen(clock=lambda: 0.0)
        empty, _ = _nv12(s.frame([]))
        empty = empty.copy()
        full, _ = _nv12(s.frame(self.LINES))
        cfg = json.loads((ASSETS / 'layout.json').read_text())['initializing']['lines']
        band = slice(cfg['y'], cfg['y'] + cfg['step'] * 2)
        self.assertGreater(int((full[band] != empty[band]).sum()), 1000)

    def test_cursor_blinks(self):
        t = [0.0]
        s = bs.InitializingScreen(clock=lambda: t[0])
        a, _ = _nv12(s.frame(self.LINES))
        a = a.copy()
        t[0] = 0.6
        b, _ = _nv12(s.frame(self.LINES))
        self.assertFalse((a == b).all())


class TestReleasePlymouth(unittest.TestCase):

    def setUp(self):
        bs._plymouth_released = False

    def tearDown(self):
        bs._plymouth_released = True

    def _run(self, ping_rc):
        runs = []

        def run(args, timeout):
            runs.append(args[1:])
            return MagicMock(returncode=ping_rc)
        return runs, run

    def test_finishes_the_bar_then_quits_once(self):
        runs, run = self._run(0)
        with patch('shutil.which', return_value='/usr/bin/plymouth'), \
                patch('subprocess.run', side_effect=run), \
                patch.object(bs.time, 'sleep') as sleep:
            bs.release_plymouth()
            bs.release_plymouth()
        self.assertEqual(runs, [['--ping'], ['update', f'--status={bs.PLYMOUTH_FINISH}'],
                                ['quit', '--retain-splash']])
        sleep.assert_called_once_with(bs.PLYMOUTH_END_ANIM_S)

    def test_nothing_when_not_running(self):
        runs, run = self._run(1)
        with patch('shutil.which', return_value='/usr/bin/plymouth'), \
                patch('subprocess.run', side_effect=run):
            bs.release_plymouth()
        self.assertEqual(runs, [['--ping']])

    def test_no_plymouth_installed(self):
        with patch('shutil.which', return_value=None), patch('subprocess.run') as r:
            bs.release_plymouth()
        r.assert_not_called()


class TestInstaller(unittest.TestCase):

    def test_installer_keeps_splash_until_minus(self):
        sh = (REPO / 'tools' / 'install_boot_screen.sh').read_text(encoding='utf-8')
        self.assertIn('dropin plymouth-quit-wait.service "-/bin/true"', sh)
        self.assertIn('--on-active=180', sh)            # failsafe if Minus never draws
        self.assertIn('plymouth.ignore-serial-consoles', sh)
        self.assertIn('MINUS_SCREEN_THEME:-minus', sh)
        self.assertIn('PREREQ="plymouth"', sh)          # font hook runs after plymouth's

    def test_install_sh_runs_it(self):
        sh = (REPO / 'install.sh').read_text(encoding='utf-8')
        self.assertIn('tools/install_boot_screen.sh', sh)
        self.assertIn('fsck.repair=yes', sh)
        self.assertIn('journald/90-minus.conf', sh)


class TestPipelines(unittest.TestCase):
    """The pipelines DRMAdBlocker builds for its two screens (needs gi)."""

    def setUp(self):
        bs._plymouth_released = True     # never run the real plymouth here
        try:
            import ad_blocker  # noqa: F401
        except Exception as e:           # no GStreamer bindings (dev machine)
            self.skipTest(f'ad_blocker not importable: {e}')

    def _blocker(self):
        import threading
        import ad_blocker
        b = object.__new__(ad_blocker.DRMAdBlocker)
        b.pipeline = None; b.bus = None; b.connector_id = 215; b.plane_id = 192
        b._build_lock = threading.RLock()
        b._stop_watchdog_thread = lambda: None
        b._stop_loading_animation = lambda: None
        b._stop_no_signal_animation = lambda: None
        b._start_loading_animation = MagicMock()
        b._start_no_signal_animation = MagicMock()
        b._start_screen_animation = MagicMock()
        b._set_led_state = lambda *_: None
        b.status_lines_provider = lambda: [('ok', 'HDMI input', 'x')]
        return ad_blocker, b

    def _start(self, method, available=True):
        ab, b = self._blocker()
        with patch.object(ab, 'probe_drm_output', return_value={'connector_id': 215}), \
                patch.dict('os.environ', {'MINUS_BOOT_SCREEN': '1' if available else '0'}), \
                patch.object(ab, 'Gst') as G:
            G.StateChangeReturn.FAILURE = 'fail'
            pipe = G.parse_launch.return_value
            pipe.set_state.return_value = 'ok'
            src = MagicMock()
            pipe.get_by_name.side_effect = lambda n: src if n == 'screen_src' else None
            if method == 'no_signal':
                self.assertTrue(b.start_no_signal_mode(skip_dpms=True))
            else:
                self.assertTrue(b.start_loading_mode())
            frames = [c[0][0] for c in G.Buffer.new_wrapped.call_args_list]
        return b, G.parse_launch.call_args[0][0], src, frames

    def test_no_signal_is_the_animated_screen(self):
        b, desc, src, frames = self._start('no_signal')
        self.assertIn('appsrc name=screen_src', desc)
        self.assertIn('format=NV12,width=1920,height=1080,framerate=20/1', desc)
        self.assertNotIn('textoverlay', desc)
        self.assertEqual(len(frames[0]), bs.W * bs.H * 3 // 2)   # first frame before PLAYING
        b._start_screen_animation.assert_called_once()
        b._start_no_signal_animation.assert_not_called()

    def test_initializing_is_the_animated_screen(self):
        b, desc, src, frames = self._start('loading')
        self.assertIn('framerate=5/1', desc)
        b._start_screen_animation.assert_called_once()
        b._start_loading_animation.assert_not_called()

    def test_falls_back_to_text(self):
        b, desc, _, _ = self._start('no_signal', available=False)
        self.assertIn('textoverlay', desc)
        b._start_no_signal_animation.assert_called_once()
        b, desc, _, _ = self._start('loading', available=False)
        self.assertIn('INITIALIZING', desc)
        b._start_loading_animation.assert_called_once()


if __name__ == '__main__':
    unittest.main()
