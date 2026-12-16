"""How Minus and the web API drive the status strip beyond plain state
changes: the ``updating`` state held for the length of an update run, and
the one-shot ``/api/leds/effect`` endpoint. No hardware."""

import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
sys.path.insert(0, str(Path(__file__).parent.parent))


def _minus(baseline='idle'):
    from minus import Minus
    m = Minus.__new__(Minus)
    m.status_leds = MagicMock()
    m.status_leds.enabled = True
    m._baseline_led_state = lambda: (
        'updating' if getattr(m, '_update_led_active', False) else baseline)
    return m


def _states(m):
    return [c.args[0] for c in m.status_leds.set_state.call_args_list]


class TestUpdatingState(unittest.TestCase):

    def test_update_shows_updating_then_returns_to_baseline(self):
        m = _minus(baseline='autonomous')
        running = threading.Event()
        running.set()
        m.note_update_started(running.is_set, poll_s=0.02)
        self.assertEqual(_states(m), ['updating'])
        time.sleep(0.1)
        self.assertEqual(_states(m), ['updating'])       # still running
        running.clear()                                  # ended, no restart
        time.sleep(0.2)
        self.assertEqual(_states(m), ['updating', 'autonomous'])
        self.assertFalse(m._update_led_active)

    def test_ordinary_states_do_not_replace_updating(self):
        m = _minus()
        running = threading.Event()
        running.set()
        m.note_update_started(running.is_set, poll_s=0.02)
        for state in ('idle', 'no_signal', 'paused', 'autonomous',
                      'initializing', 'wifi_setup'):
            m._set_led_state(state)
        self.assertEqual(set(_states(m)), {'updating'})
        running.clear()
        time.sleep(0.2)

    def test_block_and_error_show_over_updating(self):
        m = _minus()
        running = threading.Event()
        running.set()
        m.note_update_started(running.is_set, poll_s=0.02)
        m._set_led_state('blocking')
        m._set_led_state('error')
        self.assertEqual(_states(m)[-2:], ['blocking', 'error'])
        running.clear()
        time.sleep(0.2)

    def test_second_start_does_not_spawn_second_watcher(self):
        m = _minus()
        running = threading.Event()
        running.set()
        m.note_update_started(running.is_set, poll_s=0.02)
        m.note_update_started(running.is_set, poll_s=0.02)
        self.assertEqual(_states(m), ['updating'])
        running.clear()
        time.sleep(0.2)
        self.assertEqual(_states(m), ['updating', 'idle'])

    def test_baseline_reports_updating_first(self):
        from minus import Minus
        m = Minus.__new__(Minus)
        m._update_led_active = True
        self.assertEqual(Minus._baseline_led_state(m), 'updating')

    def test_watcher_survives_a_raising_probe(self):
        m = _minus()

        def boom():
            raise OSError('status file gone')
        m.note_update_started(boom, poll_s=0.02)
        time.sleep(0.2)
        self.assertFalse(m._update_led_active)
        self.assertEqual(_states(m), ['updating', 'idle'])

    def test_no_strip_is_a_noop(self):
        m = _minus()
        m.status_leds = None
        m.note_update_started(lambda: False, poll_s=0.02)   # must not raise
        time.sleep(0.1)


class TestEffectEndpoint(unittest.TestCase):

    def _client(self, ctrl):
        from webui import WebUI
        minus = MagicMock()
        minus.status_leds = ctrl
        return WebUI(minus).app.test_client(), minus

    def test_identify_is_played(self):
        ctrl = MagicMock()
        ctrl.enabled = True
        ctrl.play_effect.return_value = True
        client, _ = self._client(ctrl)
        r = client.post('/api/leds/effect', json={'effect': 'identify'})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.get_json()['success'])
        self.assertGreater(r.get_json()['seconds'], 0)
        ctrl.play_effect.assert_called_once_with('identify')

    def test_unknown_effect_is_400_with_the_list(self):
        ctrl = MagicMock()
        ctrl.enabled = True
        ctrl.play_effect.return_value = False
        client, _ = self._client(ctrl)
        r = client.post('/api/leds/effect', json={'effect': 'disco'})
        self.assertEqual(r.status_code, 400)
        self.assertIn('identify', r.get_json()['effects'])

    def test_disabled_strip_is_403(self):
        ctrl = MagicMock()
        ctrl.enabled = False
        client, _ = self._client(ctrl)
        r = client.post('/api/leds/effect', json={'effect': 'identify'})
        self.assertEqual(r.status_code, 403)
        ctrl.play_effect.assert_not_called()

    def test_no_module_is_503(self):
        client, _ = self._client(None)
        r = client.post('/api/leds/effect', json={'effect': 'identify'})
        self.assertEqual(r.status_code, 503)

    def test_starting_an_update_tells_minus(self):
        ctrl = MagicMock()
        from webui import WebUI
        minus = MagicMock()
        minus.status_leds = ctrl
        ui = WebUI(minus)
        uc = MagicMock()
        uc.last.return_value = {'updatable': True}
        uc.start_update.return_value = {'success': True}
        ui._updates = uc
        r = ui.app.test_client().post('/api/updates/apply')
        self.assertEqual(r.status_code, 200)
        minus.note_update_started.assert_called_once_with(uc.busy)

    def test_refused_update_does_not_light_the_strip(self):
        from webui import WebUI
        minus = MagicMock()
        ui = WebUI(minus)
        uc = MagicMock()
        uc.last.return_value = {'updatable': True}
        uc.start_update.return_value = {
            'success': False, 'error': 'an update is already running'}
        ui._updates = uc
        ui.app.test_client().post('/api/updates/apply')
        minus.note_update_started.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
