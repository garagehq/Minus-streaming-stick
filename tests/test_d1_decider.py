#!/usr/bin/env python3
"""d1-omni decider (src/d1_decider.py): the decider contract on a fake RKNN runtime."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

import d1_decider as d1  # noqa: E402


class FakeRKNN:
    """Records the core mask; returns canned logits per graph."""
    outputs = {}

    def __init__(self, verbose=False):
        self.path = None

    def load_rknn(self, path):
        self.path = path
        self.rknn_data = b'model bytes'
        return 0

    def init_runtime(self, core_mask=None):
        self.core_mask = core_mask
        return 0

    def inference(self, inputs):
        name = Path(self.path).name
        if name.startswith('vision'):
            n = inputs[0].shape[1] // 4
            return [np.zeros((1, n, 1024), np.float32)]
        return [np.array([FakeRKNN.outputs[name]], np.float32)]

    def release(self):
        pass


@pytest.fixture
def engine(monkeypatch, tmp_path):
    api = types.ModuleType('rknnlite.api')
    api.RKNNLite = FakeRKNN
    FakeRKNN.NPU_CORE_2 = 4
    monkeypatch.setitem(sys.modules, 'rknnlite', types.ModuleType('rknnlite'))
    monkeypatch.setitem(sys.modules, 'rknnlite.api', api)
    e = d1.D1Manager(model_dir=str(tmp_path), size=256)
    assert e.load_model() and e.is_ready
    img = tmp_path / 'f.png'
    Image.new('RGB', (1920, 1080), (40, 80, 120)).save(img)
    return e, str(img)


def test_patch_layout_matches_d1():
    """(row, column, channel) 16x16 patches of the squashed frame, scaled to [-1, 1]."""
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, (64, 48, 3), dtype=np.uint8)
    x = d1.patches(Image.fromarray(arr), 32)
    assert x.shape == (1, 4, 768)
    sq = (np.asarray(Image.fromarray(arr).resize((32, 32), Image.BILINEAR), np.float32) - 127.5) / 127.5
    assert np.allclose(x[0, 1], sq[0:16, 16:32].reshape(-1))      # top-right patch, channel last
    assert np.allclose(x[0, 2], sq[16:32, 0:16].reshape(-1))      # bottom-left patch


def test_detect_ad_contract(engine):
    e, img = engine
    FakeRKNN.outputs['decide_ad_fp16.rknn'] = [-3.0, 3.0]          # (no, yes)
    is_ad, text, elapsed, conf = e.detect_ad(img)
    assert is_ad is True and text.startswith('Yes') and conf > 0.99 and elapsed >= 0
    FakeRKNN.outputs['decide_ad_fp16.rknn'] = [2.0, -2.0]
    is_ad, text, _, conf = e.detect_ad(img)
    assert is_ad is False and text.startswith('No') and conf > 0.95


def test_screen_query_contract(engine):
    e, img = engine
    FakeRKNN.outputs['decide_screen_fp16.rknn'] = [0.1, 0.0, 0.2, 3.0, 0.0]
    cls, elapsed = e.query_image(img, "Classify this TV screen: PLAYING, PAUSED, DIALOG, MENU, or SCREENSAVER?")
    assert cls == 'MENU' and elapsed >= 0


def test_uses_npu_core_2_and_all_graphs(engine):
    e, _ = engine
    assert {Path(g.path).name for g in (e.vision, e.ad, e.screen)} == set(d1.D1Manager.GRAPHS)
    assert all(g.core_mask == 4 for g in (e.vision, e.ad, e.screen))


def test_model_file_copy_is_dropped_after_load(engine):
    """rknnlite's copy of the .rknn bytes is 2.7 GB of duplicate RAM once loaded."""
    e, _ = engine
    assert all(g.rknn_data is None for g in (e.vision, e.ad, e.screen))


def test_missing_image_and_not_ready(engine, tmp_path):
    e, _ = engine
    assert e.detect_ad(str(tmp_path / 'nope.png'))[0] is False
    e.release()
    assert e.detect_ad('x')[1] == 'd1 not ready'


def test_worker_runs_d1_only():
    src = (ROOT / 'src' / 'decider_worker.py').read_text()
    assert "from d1_decider import D1Manager" in src
    assert "from vlm import" not in src and "DECIDER" not in src


def test_model_manifest_matches_the_engine():
    import json
    m = json.loads((ROOT / 'models' / 'd1_model.json').read_text())
    assert set(m['files']) == set(d1.D1Manager.GRAPHS)
    assert all(len(f['sha256']) == 64 and f['size'] > 0 for f in m['files'].values())
    assert m['input_size'] == 320 and m['local_dir'].endswith(m['name'])
