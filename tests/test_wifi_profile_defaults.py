"""
Saved Wi-Fi networks retry forever and carry backup DNS; the Wi-Fi radio
is found by its exact device type.

- NetworkManager stops auto-connecting a profile after 4 failed attempts
  for ~5 min, so a unit that booted while its network was down ignored it
  for minutes after it came back (kingblocker9000, 2026-11-18).
- With the radio off, nmcli lists the wifi-p2p device first, and ':wifi'
  is a substring of ':wifi-p2p'.

No test reaches a real nmcli call.

Run: python3 -m unittest tests.test_wifi_profile_defaults
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.wifi_manager import WiFiManager  # noqa: E402


def make_manager():
    with patch.object(WiFiManager, '_detect_wifi_interface', return_value='wlan-test'):
        mgr = WiFiManager()
    mgr._run_nmcli = MagicMock(return_value=(True, ''))
    return mgr


class TestProfileDefaults(unittest.TestCase):

    def _mgr(self, profiles):
        mgr = make_manager()
        calls = []

        def nmcli(args, timeout=30):
            calls.append(args)
            if args[:3] == ['-t', '-f', 'UUID,TYPE,NAME,DEVICE']:
                return True, ''.join(f"{u}:{t}:{n}:{d}\n" for u, t, n, d, _, _ in profiles)
            if args[:1] == ['-g']:
                p = next(p for p in profiles if p[0] == args[-1])
                return True, f"{p[4]}\n{p[5]}"
            return True, ''
        mgr._run_nmcli = nmcli
        return mgr, calls

    def test_sets_retries_and_dns_where_missing(self):
        mgr, calls = self._mgr([
            ('u-home', '802-11-wireless', 'Home', 'wlan0', '-1', ''),        # needs both
            ('u-done', '802-11-wireless', 'Office', '', '0', '1.1.1.1,9.9.9.9'),  # done
            ('u-ap', '802-11-wireless', 'Hotspot', '', '-1', ''),            # setup AP: skipped
            ('u-ts', 'tun', 'tailscale0', 'tailscale0', '-1', ''),           # not Wi-Fi
        ])
        self.assertEqual(mgr.ensure_profile_defaults(), 1)
        mods = [a for a in calls if a[:2] == ['connection', 'modify']]
        self.assertEqual(len(mods), 1)
        self.assertEqual(mods[0][2], 'u-home')
        self.assertIn('connection.autoconnect-retries', mods[0])
        self.assertIn('ipv4.dns', mods[0])
        self.assertIn(['device', 'reapply', 'wlan0'], calls)   # active: applied now

    def test_existing_dns_is_kept(self):
        mgr, calls = self._mgr([('u', '802-11-wireless', 'Office', '', '-1', '10.0.0.53')])
        mgr.ensure_profile_defaults()
        mod = next(a for a in calls if a[:2] == ['connection', 'modify'])
        self.assertNotIn('ipv4.dns', mod)                       # their own DNS untouched
        self.assertIn('connection.autoconnect-retries', mod)

    def test_nmcli_failure_changes_nothing(self):
        mgr = make_manager()
        mgr._run_nmcli = MagicMock(return_value=(False, 'nmcli missing'))
        self.assertEqual(mgr.ensure_profile_defaults(), 0)

    def test_runs_when_monitor_starts(self):
        mgr = make_manager()
        mgr.ensure_profile_defaults = MagicMock(return_value=0)
        mgr.is_wifi_connected = MagicMock(return_value=True)

        def stop(_):
            mgr._monitor_running = False
        mgr._monitor_running = True
        with patch('src.wifi_manager.time.sleep', side_effect=stop):
            mgr._monitor_loop()
        mgr.ensure_profile_defaults.assert_called_once()


class TestInterfaceDetection(unittest.TestCase):

    def test_p2p_device_is_not_the_radio(self):
        out = 'p2p-dev-wlP2p33s0:wifi-p2p\nwlP2p33s0:wifi\nlo:loopback\n'
        with patch('src.wifi_manager.subprocess.run',
                   return_value=MagicMock(stdout=out, returncode=0)):
            mgr = WiFiManager()
        self.assertEqual(mgr._interface, 'wlP2p33s0')


if __name__ == '__main__':
    unittest.main()
