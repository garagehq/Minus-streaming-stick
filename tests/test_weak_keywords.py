#!/usr/bin/env python3
"""Calls to action that also appear inside videos are weak keywords.

minus, 2026-12-17: NPR's "Sign up today" banner in Tiny Desk videos matched
'sign up' and started a text-only block four times in one night (7-10 s each)
while d1 said no-ad at 100%. Over 14 days 'sign up' alone started 12 blocks,
none confirmed by d1. A weak keyword alone neither starts nor sustains a block.
"""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

ocr = pytest.importorskip('ocr')
SRC = (ROOT / 'minus.py').read_text()


def weak_names():
    body = re.search(r'self\.WEAK_AD_KEYWORD_NAMES = frozenset\(\{(.*?)\}\)', SRC, re.S).group(1)
    body = re.sub(r'#.*', '', body)
    return set(re.findall(r"'([^']+)'", body))


@pytest.mark.parametrize('text', ['Sign up today', 'better. Sign up todiyt'])
def test_the_banner_matches_only_a_weak_keyword(text):
    found, matched, _texts, _term = ocr.PaddleOCR.check_ad_keywords(
        [{'text': 'npr'}, {'text': text}, {'text': 'npr.org/tinydeskcontest'}])
    assert found
    assert {kw for kw, _ in matched} <= weak_names()


def test_a_real_ad_header_is_not_weak_only():
    _found, matched, _texts, _term = ocr.PaddleOCR.check_ad_keywords(
        [{'text': 'Sponsored'}, {'text': 'Skip in'}, {'text': 'Sign up'}])
    assert not {kw for kw, _ in matched} <= weak_names()
