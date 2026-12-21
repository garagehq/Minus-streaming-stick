#!/usr/bin/env python3
"""The word "ad" counts as the ad label only when it looks like one.

Real frames from minus, 2026-12-19..21. Each "should not" case below was a
short false block: the word was part of a subtitle, a song lyric or a page,
or OCR made it out of stage lights. Each "should" case was a real ad.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

ocr = pytest.importorskip('ocr')


def names(*texts):
    _f, matched, _t, _term = ocr.PaddleOCR.check_ad_keywords([{'text': t} for t in texts])
    return [k for k, _ in matched]


@pytest.mark.parametrize('frame', [
    ('a newspaper advertisement.', 'So l replied to'),               # subtitle
    ('-"Would you like to save the world"', '- An advertisement?'),  # subtitle
    ('Los anuncios de esta mañana,', 'Disculpen, estudiantes,'),     # subtitle
    ('3', 'npr', 'n', 'BlMEs', ' ad  1', 'K  Vl IW el'),             # stage, OCR noise
    ('npr', ' ad  pm d', 'ne Cugel s al'),                           # stage, OCR noise
    ('peeG', 'FX', 'aD'),                                            # misread casing
    ('No More Waiting, Counters or Ads.', 'Reinforcements Have Arrived.'),  # web page
])
def test_ad_words_in_running_text_are_not_the_label(frame):
    got = names(*frame)
    assert got == ['ad word in text'], got


@pytest.mark.parametrize('frame', [
    ('Ad',), ('AD',), ('Ad · 0:27',), ('Anuncio',), ('Ad 1 of 2',),
    ('Sponsored', 'Ad'),
])
def test_the_label_still_matches_as_before(frame):
    got = names(*frame)
    assert got and 'ad word in text' not in got, got


def test_hulu_timer_in_its_own_element_is_strong():
    """Hulu draws "Ad" and the remaining time as two elements; only a bare
    'ad' used to match, so the strong-keyword overrides never applied."""
    for frame in (('0:13', 'Ad'), ('CRUISES', 'o:07', 'Ad'), ('Ad', 'O:54'),
                  ('C', 'Ad', '2:00'), ('&TAMPA BAY', '1:50', 'Ad')):
        assert 'ad with timestamp (cross-element)' in names(*frame), frame


def test_no_timer_element_no_cross_match():
    assert 'ad with timestamp (cross-element)' not in names('Ad', 'Season 2')
    assert 'ad with timestamp (cross-element)' not in names('Episode 9', '0:13')


def test_word_ad_with_a_clock_on_a_busy_page_is_not_cross_matched():
    """More than 10 elements is a page or a menu, not the ad player."""
    frame = ['Ad', '0:13'] + [f'row {i}' for i in range(12)]
    assert 'ad with timestamp (cross-element)' not in names(*frame)
