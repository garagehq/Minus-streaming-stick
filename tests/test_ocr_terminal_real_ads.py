#!/usr/bin/env python3
"""A real ad's player labels must not read as "a screen full of our code".

minus, 2026-12-17: is_terminal_content treats 4+ distinct ad keywords on one
screen as Minus's own code or docs and the OCR hit is dropped. YouTube's ad
header alone ("Sponsored", "Visit advertiser", "Skip in", "Send to phone")
reached 4 once 'send to phone' became a keyword, and 'ad' was counted inside
"ready, already". Two ads were read correctly and ignored for 2 s and 5 s.
The texts below are the logged OCR output of those frames.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

ocr = pytest.importorskip('ocr')


def check(texts):
    found, _matched, _texts, terminal = ocr.PaddleOCR.check_ad_keywords(
        [{'text': t} for t in texts])
    return found, terminal


REAL_AD_FRAMES = [
    # Four player labels at once
    ['Sponsored • Visit advertiser', '26', 'Skip in', ' Send to phone',
     'shop.slimjim.com', '4 hours 27 minutes', 'System Update'],
    ['Sponsored • Visit advertiser', 'Skip in', ' Send to phone', 'FHD',
     'shop.slimjim.com', '23'],
    # 'ad' inside the ad's caption ("ready, already")
    ['Sponsored · Now l know.', 'Skip in', ' Send to phone', '1', 'thorne.com',
     'So you ready, already?', 'THORNE'],
    # Player labels plus the advertiser's own calls to action
    ['Sponsored • Visit advertiser', 'Skip in', ' Send to phone',
     'Shop now', 'Limited time offer', 'Learn more'],
]


@pytest.mark.parametrize('texts', REAL_AD_FRAMES)
def test_real_ad_header_is_an_ad_not_terminal(texts):
    found, terminal = check(texts)
    assert found
    assert not terminal


def test_a_screen_listing_many_keywords_is_still_terminal():
    # What the rule is for: our keyword list or docs shown on screen.
    found, terminal = check([
        "'shop now', 'buy now', 'learn more',",
        "'download now', 'install now', 'get the app',",
        "'limited time', 'offer ends', 'order now', 'sign up'",
    ])
    assert found
    assert terminal


def test_keywords_count_as_whole_words_only():
    # 'ad' in already/ready/shadow, 'ads' in roads, 'skip' in skipper
    assert not ocr.PaddleOCR.is_terminal_content(
        ['already ready', 'shadow roads', 'skipper', 'promoted to captain',
         'sign up today', 'learn more about boats'])
