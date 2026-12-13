"""The VLM -> d1 rename (2026-12) keeps what is already on boxes working:
saved settings, the screenshots folder, old env vars, and the updater of a
box that has not updated yet (it reads vlm_ready after the restart)."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))


class TestSavedSettings(unittest.TestCase):

    def test_old_vlm_keys_load_as_d1(self):
        import minus
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'settings.json'
            f.write_text(json.dumps({'vlm_preload': False, 'block_falloff': False}))
            m = minus.Minus.__new__(minus.Minus)
            with patch.object(minus, 'SYSTEM_SETTINGS_FILE', f):
                s = m._load_system_settings()
        self.assertIs(s['d1_preload'], False)
        self.assertNotIn('vlm_preload', s)
        self.assertIs(s['block_falloff'], False)

    def test_new_key_wins_over_old(self):
        import minus
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'settings.json'
            f.write_text(json.dumps({'vlm_preload': False, 'd1_preload': True}))
            m = minus.Minus.__new__(minus.Minus)
            with patch.object(minus, 'SYSTEM_SETTINGS_FILE', f):
                s = m._load_system_settings()
        self.assertIs(s['d1_preload'], True)


class TestScreenshotsFolder(unittest.TestCase):

    def test_vlm_spastic_moves_to_d1_spastic_keeping_names(self):
        from screenshots import ScreenshotManager
        with tempfile.TemporaryDirectory() as d:
            old = Path(d) / 'vlm_spastic'
            old.mkdir()
            (old / 'vlm_spastic_2x_1.png').write_bytes(b'x')
            ScreenshotManager(Path(d))
            self.assertFalse(old.exists())
            self.assertTrue((Path(d) / 'd1_spastic' / 'vlm_spastic_2x_1.png').exists())

    def test_merges_when_both_exist(self):
        from screenshots import ScreenshotManager
        with tempfile.TemporaryDirectory() as d:
            old, new = Path(d) / 'vlm_spastic', Path(d) / 'd1_spastic'
            old.mkdir()
            new.mkdir()
            (old / 'a.png').write_bytes(b'x')
            (new / 'b.png').write_bytes(b'y')
            ScreenshotManager(Path(d))
            self.assertEqual(sorted(p.name for p in new.iterdir()), ['a.png', 'b.png'])
            self.assertFalse(old.exists())


class TestOldEnvNames(unittest.TestCase):

    def test_minus_vlm_env_still_applies(self):
        env = dict(os.environ, MINUS_VLM_ALONE_THRESHOLD='9')
        env.pop('MINUS_D1_ALONE_THRESHOLD', None)
        out = subprocess.run(
            [sys.executable, '-c',
             'import sys; sys.path.insert(0, "src"); import config;'
             'print(config.MinusConfig().d1_alone_threshold)'],
            cwd=ROOT, env=env, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), '9')


class TestStatusAlias(unittest.TestCase):

    def test_status_reports_vlm_ready_alias(self):
        src = (ROOT / 'minus.py').read_text()
        self.assertIn("'vlm_ready':", src)
        self.assertIn("'d1_ready':", src)


class TestUpdaterReadsBothNames(unittest.TestCase):

    def test_d1_ready_from_either_key(self):
        import minus_update
        self.assertTrue(minus_update.d1_ready({'d1_ready': True}))
        self.assertTrue(minus_update.d1_ready({'vlm_ready': True}))
        self.assertFalse(minus_update.d1_ready({}))

    def test_preload_falls_back_to_the_old_route(self):
        import minus_update
        calls = []

        def urlopen(url, timeout=5):
            calls.append(url)
            if 'd1-preload' in url:
                raise OSError('404')
            r = MagicMock()
            r.read.return_value = json.dumps({'vlm_preload': False}).encode()
            r.__enter__ = lambda s: s
            r.__exit__ = lambda *a: False
            return r
        with patch.object(minus_update, 'status_json', return_value={'vlm_ready': True}), \
                patch('urllib.request.urlopen', side_effect=urlopen):
            self.assertFalse(minus_update.d1_must_come_back())
        self.assertTrue(any('vlm-preload' in c for c in calls))


if __name__ == '__main__':
    unittest.main()
