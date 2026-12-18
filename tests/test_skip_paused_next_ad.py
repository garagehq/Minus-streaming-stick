#!/usr/bin/env python3
"""A skip press that paused the next ad is undone with one play/pause.

minus, 2026-12-17: the skip press (select) landed as one ad handed over to
the next. The new ad showed "Skip in 3" with no button, select paused it, it
went silent, and 'No Blocking Without Sound' ended the block with the frozen
ad on screen. Three times in one night.
"""

import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

minus = pytest.importorskip('minus')
M = minus.Minus


def box(quiet, device='fire_tv', blocking=True, read_age=0.5):
    ctrl = MagicMock()
    ctrl.is_connected.return_value = True
    ctrl.send_command.return_value = True
    b = SimpleNamespace(
        SKIP_PAUSED_QUIET_S=M.SKIP_PAUSED_QUIET_S,
        SKIP_PAUSED_FRESH_READ_S=M.SKIP_PAUSED_FRESH_READ_S,
        ad_detected=blocking,
        last_ocr_texts_time=time.time() - read_age,
        _skip_resume_sent=False,
        _input_quiet_seconds=lambda: quiet,
        _get_configured_device_type=lambda: device,
        fire_tv_controller=ctrl, roku_controller=ctrl)
    b._send_device_command = lambda c: M._send_device_command(b, c)
    return b, ctrl


def test_silence_that_began_after_the_press_sends_play_pause_once():
    b, ctrl = box(quiet=5.0)
    pressed = time.time() - 6.0
    assert M._resume_if_skip_paused(b, pressed)
    ctrl.send_command.assert_called_once_with('play_pause')
    assert not M._resume_if_skip_paused(b, pressed)      # once per block
    assert ctrl.send_command.call_count == 1


@pytest.mark.parametrize('quiet', [None, 1.0, 30.0])
def test_sound_still_on_or_silent_before_the_press_does_nothing(quiet):
    # None: audio unknown; 1 s: still playing; 30 s: a silent ad, not our pause
    b, ctrl = box(quiet=quiet)
    assert not M._resume_if_skip_paused(b, time.time() - 6.0)
    ctrl.send_command.assert_not_called()


def test_a_skip_that_worked_into_a_dark_gap_does_nothing():
    """minus 2026-12-18 07:39: the press skipped the ad, the screen went dark
    and silent before the next ad, and the last OCR texts were still the old
    ad's. The block had ended and the read was 4 s old."""
    for kw in ({'blocking': False}, {'read_age': 4.0}):
        b, ctrl = box(quiet=4.0, **kw)
        assert not M._resume_if_skip_paused(b, time.time() - 6.0), kw
        ctrl.send_command.assert_not_called()


def test_roku_uses_its_own_remote():
    b, ctrl = box(quiet=5.0, device='roku')
    assert M._resume_if_skip_paused(b, time.time() - 6.0)
    ctrl.send_command.assert_called_once_with('play_pause')


def test_wired_into_the_missed_skip_branch():
    src = (ROOT / 'minus.py').read_text()
    i = src.index('self.ad_blocker.set_skip_status(False, "Skip missed")')
    assert 'self._resume_if_skip_paused(pressed_at)' in src[i:i + 200]
