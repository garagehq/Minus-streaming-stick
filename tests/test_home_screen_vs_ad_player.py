#!/usr/bin/env python3
"""Ads for streaming services are not home screens.

minus, 2026-12-18 08:02: a YouTube ad, "2026 - Year in Search ... youtube.com",
matched the home-screen words 'search' and 'youtube', and every frame was
dropped as "home screen detected" with "Skip in" and "Send to phone" on screen.
234 such frames in 14 days, nearly all Disney+ / Hulu / Amazon ads.
"""

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

minus = pytest.importorskip('minus')
from ocr import PaddleOCR  # noqa: E402


def box():
    m = minus.Minus.__new__(minus.Minus)
    m.__dict__.update(
        home_screen_keywords={'home', 'disney+', 'netflix', 'youtube', 'hulu', 'prime video',
                              'amazon', 'settings', 'search', 'library', 'movies', 'tv shows'},
        home_screen_detected=False, home_screen_detect_time=0.0)
    # The real set, from __init__ source, so the test follows the code.
    src = (ROOT / 'minus.py').read_text()
    i = src.index('self.AD_PLAYER_UI_KEYWORD_NAMES = frozenset({')
    m.AD_PLAYER_UI_KEYWORD_NAMES = eval(src[i + len('self.AD_PLAYER_UI_KEYWORD_NAMES = '):
                                            src.index('})', i) + 2])
    return m


def frame(m, texts, now=None):
    ocr = PaddleOCR.__new__(PaddleOCR)
    _, matched, all_texts, _ = ocr.check_ad_keywords(
        [{'text': t, 'box': None, 'confidence': 0.9} for t in texts])
    m._update_home_screen(' '.join(all_texts).lower(), matched, now)
    return matched


@pytest.mark.parametrize('texts', [
    ['Sponsored • 2026 – Year in Search', 'Skip in', ' Send to phone', 'youtube.com', 'G'],
    ['Sponsored • Hulu on Disney+', ' Send to phone', 'Skip in', '22', 'disneyplus.com', 'hulu'],
    ['Sponsored • Shop holiday deals now', ' Send to phone', 'Skip in', 'amazon.com', 'movies'],
])
def test_streaming_service_ads_are_not_home_screens(texts):
    m = box()
    matched = frame(m, texts)
    assert matched, 'the ad must still be detected'
    assert not m.home_screen_detected


def test_an_ad_right_after_a_home_screen_clears_the_flag():
    m = box()
    now = time.time()
    frame(m, ['Home', 'Search', 'Movies', 'TV Shows'], now)
    assert m.home_screen_detected
    frame(m, ['Sponsored', 'Skip in', ' Send to phone', 'youtube.com'], now + 1)
    assert not m.home_screen_detected


def test_a_home_screen_with_a_sponsored_row_is_still_a_home_screen():
    m = box()
    frame(m, ['Home', 'Search', 'Sponsored', 'Netflix', 'Prime Video'])
    assert m.home_screen_detected


def test_player_ui_names_are_ones_ocr_emits():
    m = box()
    src = (ROOT / 'src' / 'ocr.py').read_text()
    for name in m.AD_PLAYER_UI_KEYWORD_NAMES:
        assert f"'{name}'" in src, name
