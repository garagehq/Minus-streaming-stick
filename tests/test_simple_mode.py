"""Debug off (the default) shows plain wording on the TV and in the web UI;
Debug on keeps the technical detail (detector names, model status, panels)."""

import re
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))


def _blocker(debug):
    from ad_blocker import DRMAdBlocker
    b = DRMAdBlocker.__new__(DRMAdBlocker)
    b._debug_overlay_enabled = debug
    b._pick_content_kind = lambda: 'fact'
    return b


@pytest.mark.parametrize('source', ['ocr', 'd1', 'both', 'ocr+asr', 'both+asr'])
def test_blocking_header_plain_without_debug(source):
    text = _blocker(False)._get_blocking_text(source)
    assert text.startswith('[ BLOCKING ADS ]\n')
    assert not re.search(r'OCR|D1|ASR', text.split('\n')[0])


def test_blocking_header_names_detectors_with_debug():
    assert _blocker(True)._get_blocking_text('both+asr').startswith('[ BLOCKING // TEXT+VISION+SOUND ]')


def _minus(debug):
    from minus import Minus
    m = Minus.__new__(Minus)
    m._system_settings = {'debug_overlay': debug}
    m._last_signal_info = (3840, 2160, 30.0)
    m._detected_format = 'NV12'
    m.ustreamer_process = MagicMock(poll=MagicMock(return_value=None))
    m.audio = MagicMock(is_running=True, capture_device='hw:4,0', playback_device='hw:0,0')
    m.ocr = MagicMock(is_ready=True)
    m.d1 = MagicMock(is_ready=False)
    m.d1_disabled = False
    m.asr = None
    return m


def test_initializing_lines_plain_without_debug():
    lines = _minus(False)._boot_status_lines()
    assert [(s, n) for s, n, _ in lines] == [
        ('ok', 'Picture'), ('ok', 'Sound'), ('wait', 'Ad blocker')]
    text = ' '.join(f'{n} {d}' for _, n, d in lines)
    for word in ('OCR', 'd1', 'ASR', 'ustreamer', 'NPU', 'hw:', '3840', 'NV12'):
        assert word not in text


def test_initializing_ad_blocker_ready_once_models_load():
    m = _minus(False)
    m.d1.is_ready = True
    assert _minus(False)._boot_status_lines_simple()[-1][2] == 'getting ready'
    assert m._boot_status_lines_simple()[-1] == ('ok', 'Ad blocker', 'ready')
    m.d1_disabled = True
    m.d1.is_ready = False
    assert m._boot_status_lines_simple()[-1] == ('ok', 'Ad blocker', 'ready')


def test_initializing_lines_detailed_with_debug():
    names = [n for _, n, _ in _minus(True)._boot_status_lines()]
    assert names[:5] == ['HDMI input', 'ustreamer', 'audio', 'OCR', 'd1']


def test_debug_defaults_off():
    from minus import Minus
    m = Minus.__new__(Minus)
    m._system_settings = {}
    assert m.debug_overlay_enabled is False


def test_model_notices_hidden_without_debug():
    import overlay
    n = overlay.SystemNotification.__new__(overlay.SystemNotification)
    n.show = MagicMock()
    n.hide = MagicMock()
    n._current_text = None
    with patch.object(overlay, 'debug_enabled', lambda: False):
        for f in (n.show_d1_loading, n.show_d1_ready, n.show_d1_failed,
                  n.show_d1_unloading, n.show_d1_disabled):
            f()
        n.show.assert_not_called()
        n.show_system_ready()
        n.show.assert_called_once()
    with patch.object(overlay, 'debug_enabled', lambda: True):
        n.show_d1_ready()
        assert 'D1 READY' in n.show.call_args[0][0]


def test_loading_notice_cleared_when_debug_turned_off():
    import overlay
    n = overlay.SystemNotification.__new__(overlay.SystemNotification)
    n.show = MagicMock()
    n.hide = MagicMock()
    n._current_text = '[ LOADING D1 ]\n\nminus-v0.3'
    with patch.object(overlay, 'debug_enabled', lambda: False):
        n.show_d1_ready()
    n.hide.assert_called_once()


def test_web_ui_hides_technical_panels():
    html = (ROOT / 'src' / 'templates' / 'index.html').read_text()
    css = (ROOT / 'src' / 'static' / 'style.css').read_text()
    assert 'html:not(.debug-mode) .debug-only' in css
    assert re.search(r'class="tab-nav-btn debug-only" onclick="showTab\(\'screenshots\'\)"', html)
    for h2 in ('Detection Settings', 'Autonomous Mode', 'System Updates', 'Logs',
               'ADB Keys (Fire TV)', 'Recent Detections'):
        i = html.index(f'<h2>{h2}</h2>')
        assert 'debug-only' in html[html.rindex('<section', 0, i):i], h2
    # The Debug switch itself is always visible
    i = html.index('id="debug-toggle"')
    assert 'debug-only' not in html[html.rindex('<section', 0, i):i]


def test_status_reports_debug():
    src = (ROOT / 'minus.py').read_text()
    assert "'debug': self.debug_overlay_enabled" in src
