"""
d1 decider with its model files missing.

Minus starts the d1 decider only when every RKNN graph is in the model
directory; otherwise it reports d1 as off (OCR-only) instead of retrying a
load that cannot succeed, with the webui showing "d1: Off" rather than
"Loading" forever.
"""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))


class TestD1ModelPresent(unittest.TestCase):

    def _model_dir(self, names):
        d = tempfile.mkdtemp()
        for name in names:
            (Path(d) / name).write_bytes(b'x')
        return d

    def test_all_graphs(self):
        from d1_decider import model_present, D1Manager
        self.assertTrue(model_present(self._model_dir(D1Manager.GRAPHS)))

    def test_missing_a_graph(self):
        from d1_decider import model_present, D1Manager
        self.assertFalse(model_present(self._model_dir(D1Manager.GRAPHS[:2])))

    def test_no_dir(self):
        from d1_decider import model_present
        self.assertFalse(model_present('/nonexistent/minus-v0.3'))

    def test_minus_gates_on_the_model_not_an_axera_card(self):
        src = (ROOT / 'minus.py').read_text()
        self.assertIn('not d1_model_present()', src)
        self.assertNotIn('axera_card_present', src)


class TestD1OffInWebui(unittest.TestCase):

    def test_badge_and_settings_say_off(self):
        html = (ROOT / 'src' / 'templates' / 'index.html').read_text(encoding='utf-8')
        self.assertIn("d1Status.textContent = 'Vision: Off'", html)
        self.assertNotIn("'Not initialized'", html)
        self.assertIn('toggle.disabled = !data.initialized', html)


class TestNoAxeraLeft(unittest.TestCase):
    """The box decides on the RK3588 NPU only: nothing may load the Axera runtime."""

    def test_no_axera_runtime_in_src(self):
        for p in [ROOT / 'minus.py', *sorted((ROOT / 'src').glob('*.py'))]:
            text = p.read_text(encoding='utf-8').lower()
            for needle in ('import axengine', 'from axengine', 'axcl-smi', 'axcl_smi', 'ax_pcie_dev_host'):
                self.assertNotIn(needle, text, f'{p.name} still references {needle}')
        self.assertFalse((ROOT / 'src' / 'd1.py').exists())


if __name__ == '__main__':
    unittest.main()
