#!/usr/bin/env python3
"""Autonomous session stats count the ads blocked and skipped in the session.

minus, 2026-12-17: 22 minutes into a session with three blocks, /api/autonomous
still said ads_detected=0. record_ad_detected / record_ad_skipped existed and
were tested, but nothing called them.
"""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

minus = pytest.importorskip('minus')
note = minus.Minus._note_autonomous


def test_counts_during_a_session():
    mode = MagicMock(session_active=True)
    box = SimpleNamespace(autonomous_mode=mode)
    note(box, 'detected')
    note(box, 'skipped')
    mode.record_ad_detected.assert_called_once_with()
    mode.record_ad_skipped.assert_called_once_with()


def test_does_not_count_outside_a_session():
    mode = MagicMock(session_active=False)
    note(SimpleNamespace(autonomous_mode=mode), 'detected')
    mode.record_ad_detected.assert_not_called()


def test_no_autonomous_mode_and_stats_errors_are_harmless():
    note(SimpleNamespace(autonomous_mode=None), 'detected')
    mode = MagicMock(session_active=True)
    mode.record_ad_detected.side_effect = RuntimeError('boom')
    note(SimpleNamespace(autonomous_mode=mode), 'detected')


def test_block_start_and_skip_success_are_wired():
    src = (ROOT / 'minus.py').read_text()
    start = src.index('logger.warning(f"AD BLOCKING STARTED')
    assert "self._note_autonomous('detected')" in src[start:start + 300]
    skip = src.index('[SKIP] Skip command sent! Unblocking after brief delay')
    assert "self._note_autonomous('skipped')" in src[skip:skip + 300]


def test_session_active_follows_the_session():
    am = pytest.importorskip('autonomous_mode')
    assert isinstance(am.AutonomousMode.session_active, property)
