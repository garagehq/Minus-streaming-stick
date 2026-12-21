#!/usr/bin/env python3
"""'Ad N' countdowns match in any real casing, but not OCR's 'aD' misreads.

minus, 2026-10-29: a gas station's LED price sign (3.05 / 3.08) in a music
video read as "aD88" and matched the countdown rule: a 5 s false block while
d1 said no at 98-100%.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

ocr = pytest.importorskip('ocr')


def countdown(text):
    _found, matched, _texts, _term = ocr.PaddleOCR.check_ad_keywords([{'text': text}])
    return any(k == 'ad countdown' for k, _ in matched)


def names(text):
    _found, matched, _texts, _term = ocr.PaddleOCR.check_ad_keywords([{'text': text}])
    return [k for k, _ in matched]


@pytest.mark.parametrize('text', ['Ad 10', 'AD 30', 'Ad 28', '/Ad 5'])
def test_real_countdowns_match(text):
    assert countdown(text)


@pytest.mark.parametrize('text', ['Ad5', 'AD15', 'AD10'])
def test_unspaced_countdown_is_reported_apart(text):
    """Unspaced: a real Hulu "AD10" (d1 agreed) but also "AD2"/"AD7" from a
    music video's graphics (d1 sure there was no ad). Reported under its own
    name, which Minus only blocks on when something agrees (2026-12-21)."""
    assert not countdown(text)
    assert 'ad countdown (unspaced)' in names(text)


@pytest.mark.parametrize('text', ['aD88', 'aD 30', 'ad 5', ' ad  1', 'ad0',
                                  'AD1957', 'Ad 123'])
def test_misread_casing_or_length_does_not_match(text):
    """Lowercase / odd casing is OCR noise (" ad  1" from stage lights,
    2026-12-21); three or more digits is not a countdown ("AD1957")."""
    assert not countdown(text)
    assert 'ad countdown (unspaced)' not in names(text)
