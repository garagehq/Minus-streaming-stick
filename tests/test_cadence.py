"""Frame cadence: film rate inside live content is a commercial break.

src/cadence.py (classifier + tracker + poller) and its use in the decision
engine (minus.py). The replay test runs a recorded live game
(tests/cadence_corpus/) through the tracker.
"""

import json
import os
import sys
import time
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))

import cadence as cad  # noqa: E402

CORPUS = os.path.join(os.path.dirname(__file__), 'cadence_corpus',
                      'live_game_prime_2026-12-21.json')


def frames_from(pattern, capture_fps=30.0, t_end=100.0, new_mad=3.0, rep_mad=0.1):
    """(capture_time, mad) pairs for a repeat pattern ('r' repeat, '.' new)."""
    dt = 1.0 / capture_fps
    n = len(pattern)
    return [(t_end - (n - 1 - i) * dt, rep_mad if ch == 'r' else new_mad)
            for i, ch in enumerate(pattern)]


def pulldown(src_fps, capture_fps, n=60):
    """Repeat pattern of src_fps content captured at capture_fps."""
    out, shown = [], -1
    for i in range(n):
        pic = int(i * src_fps / capture_fps)
        out.append('r' if pic == shown else '.')
        shown = pic
    return ''.join(out)


class TestClassify(unittest.TestCase):

    def cls(self, pattern, capture_fps=30.0):
        return cad.classify(frames_from(pattern, capture_fps)).cls

    def test_24_fps_at_30_is_film(self):
        self.assertEqual(self.cls(pulldown(24, 30)), cad.FILM)

    def test_24_fps_at_60_is_film(self):
        self.assertEqual(self.cls(pulldown(24, 60, 120), 60.0), cad.FILM)

    def test_30_fps_at_30_is_video(self):
        self.assertEqual(self.cls('.' * 60), cad.VIDEO)

    def test_30_fps_at_60_is_video(self):
        self.assertEqual(self.cls(pulldown(30, 60, 120), 60.0), cad.VIDEO)

    def test_18_fps_bumper_is_low(self):
        self.assertEqual(self.cls(pulldown(18, 30)), cad.LOW)

    def test_still_screen(self):
        self.assertEqual(self.cls('r' * 60), cad.STILL)

    def test_stall_is_irregular_not_film(self):
        # A live game stuttering (minus 2026-12-21 19:22:09)
        self.assertEqual(self.cls('.........r.rrr.........r..rr.....rr..r.r'), cad.IRREGULAR)
        self.assertEqual(self.cls('...........rr...rrr........rrrr.r.r.r...'), cad.IRREGULAR)

    def test_a_cut_inside_a_film_window_keeps_the_rhythm(self):
        self.assertEqual(self.cls('....r....r....rr...r....r....r....r....r'), cad.FILM)

    def test_too_few_frames(self):
        self.assertIsNone(cad.classify(frames_from('....')))

    def test_first_frame_marker_is_ignored(self):
        f = frames_from(pulldown(24, 30))
        f[0] = (f[0][0], -1.0)
        self.assertEqual(cad.classify(f).cls, cad.FILM)

    def test_dither_level_difference_counts_as_repeat(self):
        # Repeats read 0.00-0.09 through /cadence (minus 2026-12-21)
        f = frames_from(pulldown(24, 30), rep_mad=0.09)
        self.assertEqual(cad.classify(f).cls, cad.FILM)

    def test_slow_live_video_is_not_repeats(self):
        # A crowd shot or slow pan: every picture new, 0.2-0.8 apart
        self.assertEqual(cad.classify(frames_from('.' * 60, new_mad=0.25)).cls, cad.VIDEO)


def window(t, cls, fps=None):
    return cad.Window(t=t, cls=cls, src_fps=fps or {cad.VIDEO: 30.0, cad.FILM: 24.0,
                                                   cad.LOW: 18.0}.get(cls, 0.0),
                      repeat_ratio=0.0, capture_fps=30.0, pattern='')


class TestTracker(unittest.TestCase):

    def feed(self, tr, t0, t1, cls):
        changes = []
        t = t0
        while t < t1:
            ch = tr.feed(window(t, cls))
            if ch:
                changes.append((t, ch))
            t += 1.0
        return changes

    def live(self, seconds=120):
        tr = cad.CadenceTracker()
        self.feed(tr, 0, seconds, cad.VIDEO)
        self.assertTrue(tr.live)
        return tr

    def test_film_after_live_video_is_a_break(self):
        tr = self.live()
        ch = self.feed(tr, 120, 130, cad.FILM)
        self.assertEqual(ch, [(124.0, 'start')])
        self.assertTrue(tr.active)

    def test_film_without_live_baseline_is_a_movie(self):
        tr = cad.CadenceTracker()
        self.feed(tr, 0, 30, cad.VIDEO)              # too short to be live
        self.assertEqual(self.feed(tr, 30, 200, cad.FILM), [])

    def test_live_rate_again_ends_it(self):
        tr = self.live()
        self.feed(tr, 120, 150, cad.FILM)
        ch = self.feed(tr, 150, 160, cad.VIDEO)
        self.assertEqual(ch, [(153.0, 'end')])

    def test_cuts_and_black_frames_inside_do_not_end_it(self):
        tr = self.live()
        self.feed(tr, 120, 130, cad.FILM)
        self.feed(tr, 130, 145, cad.IRREGULAR)
        self.feed(tr, 145, 150, cad.STILL)
        self.feed(tr, 150, 155, cad.LOW)
        self.assertTrue(tr.active)

    def test_long_still_resets_everything(self):
        tr = self.live()
        self.feed(tr, 120, 130, cad.FILM)
        ch = self.feed(tr, 130, 145, cad.STILL)
        self.assertEqual(ch, [(140.0, 'end')])
        self.assertFalse(tr.live)
        # back to film right after (an app switch to a movie): no break
        self.assertEqual(self.feed(tr, 145, 300, cad.FILM), [])

    def test_film_stretch_longer_than_any_break_is_a_programme(self):
        tr = self.live()
        ch = self.feed(tr, 120, 120 + cad.CadenceTracker.MAX_BREAK_S + 5, cad.FILM)
        self.assertEqual([c for _, c in ch], ['start', 'end'])
        self.assertFalse(tr.live)

    def test_unconfirmed_film_blip_lapses(self):
        tr = self.live()
        self.feed(tr, 120, 122, cad.FILM)
        self.feed(tr, 122, 140, cad.IRREGULAR)
        self.assertIsNone(tr.film_since)
        self.assertFalse(tr.active)

    def test_baseline_does_not_grow_during_a_break(self):
        tr = self.live(100)
        self.feed(tr, 100, 110, cad.FILM)
        before = tr.live_s
        self.feed(tr, 110, 112, cad.VIDEO)           # a 30 fps ad, 2 s
        self.assertEqual(tr.live_s, before)


class TestReplayLiveGame(unittest.TestCase):
    """22 minutes of a live game with three breaks, probed on minus 2026-12-21."""

    @classmethod
    def setUpClass(cls):
        with open(CORPUS) as f:
            cls.fx = json.load(f)
        tr = cad.CadenceTracker()
        cls.active = []
        for t, cap_ms, _ratio, _mad, pattern in cls.fx['samples']:
            dt = cap_ms / 1000.0
            n = len(pattern)
            fr = [(t - (n - 1 - i) * dt, 0.1 if ch == 'r' else 3.0)
                  for i, ch in enumerate(pattern)]
            tr.feed(cad.classify(fr))
            cls.active.append((t, tr.active))

    def in_break(self, t):
        return any(a <= t < b for a, b in self.fx['breaks'])

    def test_every_break_is_caught_within_12_s(self):
        for a, b in self.fx['breaks']:
            first = next((t for t, on in self.active if on and a <= t < b), None)
            self.assertIsNotNone(first, f'break {a}-{b} missed')
            self.assertLessEqual(first - a, 12.0)    # 3 s probe windows

    def test_most_of_each_break_is_covered(self):
        on = sum(1 for t, a in self.active if a and self.in_break(t))
        total = sum(1 for t, _ in self.active if self.in_break(t))
        self.assertGreaterEqual(on / total, 0.85)

    def test_no_false_break_in_the_game(self):
        # The break ends one window (3 s) after the game returns.
        late = [t for t, a in self.active if a and not self.in_break(t)
                and not any(b <= t <= b + 3.0 for _, b in self.fx['breaks'])]
        self.assertEqual(late, [])


class TestMonitorIngest(unittest.TestCase):

    def test_ingest_dedups_and_classifies(self):
        m = cad.CadenceMonitor()
        # 130 s of live video, polled in 1 s batches that overlap
        t = 0.0
        for _ in range(130):
            batch = frames_from('.' * 40, t_end=t + 1.0)
            m.ingest(batch)
            t += 1.0
        self.assertTrue(m.tracker.live)
        pat = pulldown(24, 30, 30)
        changes = []
        for _ in range(8):
            changes.append(m.ingest(frames_from(pat, t_end=t + 1.0)))
            t += 1.0
        self.assertIn('start', changes)
        self.assertTrue(m.break_active)
        # a repeated poll with nothing new changes nothing
        self.assertIsNone(m.ingest(frames_from(pat, t_end=t - 1.0)))

    def test_snapshot_shape(self):
        snap = cad.CadenceMonitor().snapshot()
        for k in ('break', 'live', 'live_s', 'class', 'src_fps', 'available'):
            self.assertIn(k, snap)


class TestChannelGraphics(unittest.TestCase):
    """News footage is film-rate too; the channel's graphics tell it from an ad."""

    BUG = ['ZONE', 'NEWS4', 'LIVE']

    def graphics(self, before, during):
        g = cad.ChannelGraphics()
        for i in range(60):
            g.note(before, t=i * 0.5)               # 0-30 s
        for i in range(12):
            g.note(during, t=30.0 + i * 0.5)        # film rate since 30 s
        return g.gone(30.0, now=36.0)

    def test_ad_clears_the_graphics(self):
        self.assertIs(self.graphics(self.BUG, ['TOP DOCTORS IN AMERICA']), True)

    def test_news_story_keeps_them(self):
        # minus 2026-12-21 20:16: a court story in ~20 fps footage
        self.assertIs(self.graphics(self.BUG, ['PLEADS NOT GUILTY', 'ZONE', 'NEWS4']), False)

    def test_unknown_without_steady_words(self):
        self.assertIsNone(self.graphics([], ['BUY NOW']))
        self.assertIsNone(cad.ChannelGraphics().gone(None))

    def test_graphics_coming_back_is_noticed(self):
        g = cad.ChannelGraphics()
        for i in range(60):
            g.note(self.BUG, t=i * 0.5)
        for i in range(10):
            g.note(['BUY NOW'], t=30.0 + i * 0.5)
        self.assertIs(g.gone(30.0, now=35.0), True)
        for i in range(10):
            g.note(self.BUG, t=35.0 + i * 0.5)
        self.assertIs(g.gone(30.0, now=40.0), False)


class _Cad:
    def __init__(self, on, gone=True):
        self.break_active = on
        self.graphics_gone = gone

    def snapshot(self):
        return {'src_fps': 24.0, 'live_s': 400}


class TestDecisionEngine(unittest.TestCase):
    """The cadence starts a block nothing else saw, and holds one the other
    detectors let go of while the break is still on."""

    def _start(self, cadence_on, **kw):
        from test_asr import TestDecisionEngineASRGate
        m = TestDecisionEngineASRGate._make_minus(self, asr_verdict='unknown')
        m._system_settings = {}
        m.audio.seconds_since_audible = MagicMock(return_value=0.0)
        m.cadence = _Cad(cadence_on)
        for k, v in kw.items():
            setattr(m, k, v)
        m._update_blocking_state()
        return m

    def test_break_starts_a_cadence_block(self):
        m = self._start(True)
        self.assertTrue(m.ad_detected)
        self.assertEqual(m.blocking_source, 'cadence')

    def test_graphics_on_screen_or_unknown_do_not_start(self):
        for gone in (False, None):
            self.assertFalse(self._start(True, cadence=_Cad(True, gone)).ad_detected)

    def test_no_break_no_block(self):
        self.assertFalse(self._start(False).ad_detected)

    def test_home_screen_suppresses(self):
        self.assertFalse(self._start(True, home_screen_detected=True).ad_detected)

    def test_silence_suppresses(self):
        from test_asr import TestDecisionEngineASRGate
        m = TestDecisionEngineASRGate._make_minus(self, asr_verdict='unknown')
        m._system_settings = {}
        m.audio.seconds_since_audible = MagicMock(return_value=60.0)
        m.cadence = _Cad(True)
        m._update_blocking_state()
        self.assertFalse(m.ad_detected)

    def test_no_monitor_is_harmless(self):
        m = self._start(False)
        del m.cadence
        m._update_blocking_state()
        self.assertFalse(m.ad_detected)

    def _mid_block(self, source, cadence_on):
        from test_asr import TestOCRTriangulationVeto
        m = TestOCRTriangulationVeto._make_minus(
            self, blocking_elapsed=20.0, d1_no_ad_ratio=0.0,
            asr_verdict='unknown', source=source)
        m._system_settings = {}
        m._ad_clock_says_playing = lambda now: False
        m.audio.seconds_since_audible = MagicMock(return_value=0.0)
        m.cadence = _Cad(cadence_on)
        return m

    def test_holds_a_d1_block_while_the_break_is_on(self):
        m = self._mid_block('d1', True)
        m.ocr_ad_detected = False
        m.d1_ad_detected = False
        m.d1_no_ad_count = 5                     # d1 says the ad is over
        m._update_blocking_state()
        self.assertTrue(m.ad_detected)

    def test_does_not_hold_once_the_graphics_are_back(self):
        m = self._mid_block('d1', True)
        m.cadence = _Cad(True, gone=False)
        m.ocr_ad_detected = False
        m.d1_ad_detected = False
        m.d1_no_ad_count = 5
        m._update_blocking_state()
        self.assertFalse(m.ad_detected)

    def test_d1_block_ends_once_the_break_does(self):
        m = self._mid_block('d1', False)
        m.ocr_ad_detected = False
        m.d1_ad_detected = False
        m.d1_no_ad_count = 5
        m._update_blocking_state()
        self.assertFalse(m.ad_detected)

    def test_cadence_block_ends_with_the_break(self):
        m = self._mid_block('cadence', False)
        m.ocr_ad_detected = False
        m.d1_ad_detected = False
        m._update_blocking_state()
        self.assertFalse(m.ad_detected)

    def test_cadence_block_kept_while_d1_sees_the_ad(self):
        m = self._mid_block('cadence', False)
        m.ocr_ad_detected = False
        m.d1_ad_detected = True
        m._update_blocking_state()
        self.assertTrue(m.ad_detected)

    def test_label(self):
        m = self._start(True)
        self.assertEqual(m._display_source_label(), 'Cadence')
        m.blocking_asr_confirmed = True
        self.assertEqual(m._display_source(), 'cadence+asr')


if __name__ == '__main__':
    unittest.main()
