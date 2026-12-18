#!/usr/bin/env python3
"""YouTube's ready Skip button reads as "Skip I" (the skip-next icon as a
capital I). minus, Dec 2026: 4360 such reads in 3 days, against 250 plain
"Skip"; 61 of 225 blocks never pressed a ready button."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from skip_detection import check_skip_opportunity  # noqa: E402


@pytest.mark.parametrize('frame', [
    ['Sponsored • Hulu on Disney+', ' Send to phone', '38', 'Skip I', 'disneyplus.com'],
    ['Sponsored • 2026 – Year in Search', ' Send to phone', '90+', 'Skip I(', 'youtube.com'],
    ['Sponsored', '23', 'SkipI'],
])
def test_icon_read_as_capital_i_is_ready(frame):
    ready, text, countdown = check_skip_opportunity(frame)
    assert ready and countdown == 0, frame


@pytest.mark.parametrize('frame', [
    ['Sponsored', 'Skip in'],          # countdown, digit missed
    ['Sponsored', 'Skip in', '4'],
    ['Sponsored', 'Skipi'],            # can be a clipped "Skip in"
    ['Sponsored', 'Skip in('],
    ['Skip Intro'],                    # a show's own button
    ['Skip Index'],
])
def test_countdown_and_other_text_is_not_ready(frame):
    ready, _, _ = check_skip_opportunity(frame)
    assert not ready, frame
