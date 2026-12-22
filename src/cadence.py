"""Frame cadence: a film-rate stretch inside live content is a commercial break.

A streaming device sends one fixed output mode (3840x2160 at 59.94 Hz on
minus), so the frame rate a picture was made at shows up only as repeats:
ustreamer captures at 30 (or 60) fps and 24 fps content repeats every fourth
or fifth capture. Live TV (sports, news, live channels) is made at 30 or 60
fps; the ads dropped into it are usually film-rate (24 fps). Measured on a
live Prime Video basketball game (minus, 2026-12-21): the game read ~30 new
pictures a second, 71 of 71 ad samples in three breaks read 24 (or ~18 fps
bumpers), and d1 called the two longer breaks no-ad (p 0.0006-0.35) -- Minus
blocked 18 of those 71 samples. On-demand video carries no such signal: a
24 fps show and its 24 fps ads look the same (Pluto, Netflix, Hulu, YouTube).

So the signal is a SHIFT: film rate after a stretch of live-rate video.
Film rate alone is just a movie. And a shift alone is not always an ad: a
newscast showed 35 s of ~20 fps footage in a court story (minus 2026-12-21
20:16). The channel's own graphics tell them apart (ChannelGraphics): the
score bug, logo or lower third stays up over a story and is gone in an ad.

ustreamer measures the difference between consecutive captures before any
overlay is drawn (GET /cadence, garagehq/ustreamer libs/cadence.c), so the
signal keeps working while a block is on screen.
"""

import json
import logging
import re
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from statistics import median
from typing import List, Optional, Sequence, Tuple

logger = logging.getLogger('Minus.Cadence')

# Mean |difference| of ustreamer's 64x36 block-mean signature, in grey
# levels. A capture that repeats the previous picture reads 0.00-0.09 (the
# source's dither averages out); new pictures of slow live video (a crowd, a
# slow pan) read 0.2-0.8 and anything moving more. Measured on minus
# 2026-12-21; 0.5, tuned on decoded JPEG thumbnails, counted slow live video
# as repeats.
REPEAT_MAD = 0.15

# Classes of a ~2 s window.
STILL = 'still'          # (almost) nothing changes: menus, pauses, black
FILM = 'film'            # regular repeats, 20-26.5 new pictures a second
LOW = 'low'              # regular repeats, 12-20 a second (bumpers, slates)
VIDEO = 'video'          # 28+ a second: live TV
IRREGULAR = 'irregular'  # repeats with no rhythm: stutter, buffering, slow scenes

FILM_FPS = (20.0, 26.5)
LOW_FPS = (12.0, 20.0)
VIDEO_MIN_FPS = 28.0


@dataclass
class Window:
    t: float              # capture time of the last frame (monotonic)
    cls: str
    src_fps: float        # new pictures a second
    repeat_ratio: float
    capture_fps: float
    pattern: str          # 'r' repeat, '.' new picture


def classify(frames: Sequence[Tuple[float, float]]) -> Optional[Window]:
    """Classify consecutive (capture_time, mad) pairs, mad from the frame before.

    None when there are too few frames to say anything."""
    frames = [f for f in frames if f[1] >= 0]
    if len(frames) < 10:
        return None
    dts = [b[0] - a[0] for a, b in zip(frames, frames[1:])]
    dt = median(dts)
    if dt <= 0:
        return None
    rep = [m < REPEAT_MAD for _, m in frames]
    ratio = sum(rep) / len(rep)
    capture_fps = 1.0 / dt
    src_fps = capture_fps * (1.0 - ratio)
    pattern = ''.join('r' if r else '.' for r in rep)
    w = Window(t=frames[-1][0], cls=IRREGULAR, src_fps=round(src_fps, 1),
               repeat_ratio=round(ratio, 3), capture_fps=round(capture_fps, 1),
               pattern=pattern)
    if ratio >= 0.9:
        w.cls = STILL
    elif src_fps >= VIDEO_MIN_FPS:
        w.cls = VIDEO
    elif _regular(rep):
        if FILM_FPS[0] <= src_fps < FILM_FPS[1]:
            w.cls = FILM
        elif LOW_FPS[0] <= src_fps < LOW_FPS[1]:
            w.cls = LOW
    return w


def _regular(rep: Sequence[bool]) -> bool:
    """Repeats come in a rhythm (pulldown), not in bursts (stutter).

    Each picture of constant-rate content is held for the same number of
    captures, give or take one, so the runs of repeats start at regular
    intervals and have regular lengths: 24 at 30 is one repeat every 5
    captures (....r), 24 at 60 runs of 1 and 2 every 2-3 (.r.rr), 18 at 30
    single repeats 2-3 apart (..r.r). A cut inside an ad can add or drop one
    repeat, so three quarters of both must sit on the commonest value or
    next to it. A stall is a burst of repeats at a random moment."""
    runs = []                           # (start, length) of each run of repeats
    for i, r in enumerate(rep):
        if r and (i == 0 or not rep[i - 1]):
            runs.append([i, 1])
        elif r:
            runs[-1][1] += 1
    if len(runs) < 3:
        return False
    return (_clustered([b[0] - a[0] for a, b in zip(runs, runs[1:])])
            and _clustered([n for _, n in runs]))


def _clustered(values: Sequence[int]) -> bool:
    mode = max(sorted(set(values)), key=values.count)
    return sum(1 for v in values if abs(v - mode) <= 1) >= 0.75 * len(values)


class CadenceTracker:
    """Turns a stream of windows into 'a break in live content is on'.

    live      : at least LIVE_BASELINE_S of live-rate video since the last
                reset (a long still screen -- a menu, a pause, an app switch --
                or a film-rate stretch too long to be a break resets it).
    break on  : film/low-rate windows spanning FILM_CONFIRM_S while live,
                without live-rate video in between. Irregular windows and
                short stills inside (cuts between and within ads, black
                frames) don't interrupt it: on a live game (minus 2026-12-21)
                38% of the in-break windows had a cut that broke the rhythm.
    break off : live-rate video for VIDEO_END_S, a still screen for
                STILL_RESET_S, or the film stretch passing MAX_BREAK_S (that
                is a film-rate programme, not a break; the baseline resets).
                A film run that never confirmed lapses after GAP_TOLERANCE_S
                without another film window.
    """

    LIVE_BASELINE_S = 90.0
    FILM_CONFIRM_S = 4.0
    VIDEO_END_S = 3.0
    STILL_RESET_S = 10.0
    GAP_TOLERANCE_S = 8.0
    MAX_BREAK_S = 360.0

    def __init__(self):
        self.live_s = 0.0
        self.film_since: Optional[float] = None
        self.film_last: Optional[float] = None
        self.video_since: Optional[float] = None
        self.still_since: Optional[float] = None
        self.active = False
        self.last: Optional[Window] = None
        self._last_t: Optional[float] = None
        self.events: deque = deque(maxlen=20)

    def reset_baseline(self, why: str):
        if self.live_s or self.active:
            self.events.append((time.time(), f'baseline reset: {why}'))
        self.live_s = 0.0
        self._end_break()

    def _end_break(self):
        self.active = False
        self.film_since = None
        self.film_last = None

    @property
    def live(self) -> bool:
        return self.live_s >= self.LIVE_BASELINE_S

    def feed(self, w: Window) -> Optional[str]:
        """Update with one window; returns 'start' / 'end' on a transition."""
        was = self.active
        step = 0.0 if self._last_t is None else max(0.0, min(w.t - self._last_t, 5.0))
        self._last_t = w.t
        self.last = w
        t = w.t

        if w.cls == STILL:
            self.still_since = self.still_since if self.still_since is not None else t
            if t - self.still_since >= self.STILL_RESET_S:
                self.reset_baseline('still screen')
        else:
            self.still_since = None

        if w.cls == VIDEO:
            self.video_since = self.video_since if self.video_since is not None else t
            if self.film_since is None:
                self.live_s += step
            if t - self.video_since >= self.VIDEO_END_S:
                self._end_break()
        else:
            self.video_since = None

        if w.cls in (FILM, LOW):
            if self.film_since is None:
                if self.live:
                    self.film_since = t
            self.film_last = t
        if self.film_since is not None:
            if (not self.active and self.film_last is not None
                    and t - self.film_last > self.GAP_TOLERANCE_S):
                self._end_break()
            elif t - self.film_since >= self.MAX_BREAK_S:
                self.reset_baseline(f'film rate for {t - self.film_since:.0f}s '
                                    f'(a programme, not a break)')
            elif self.film_last - self.film_since >= self.FILM_CONFIRM_S:
                self.active = True

        if self.active != was:
            return 'start' if self.active else 'end'
        return None

    def snapshot(self) -> dict:
        w = self.last
        return {
            'break': self.active,
            'live': self.live,
            'live_s': round(self.live_s),
            'class': w.cls if w else None,
            'src_fps': w.src_fps if w else None,
            'capture_fps': w.capture_fps if w else None,
        }


class ChannelGraphics:
    """Did the channel's steady on-screen words vanish when the film rate began?

    Steady: words OCR read in at least half of its reads over the
    LOOKBACK_S before the shift (score bug, logo, lower third). Times are
    monotonic, the clock of ustreamer's capture times."""

    LOOKBACK_S = 30.0
    RECENT_S = 4.0
    MIN_BEFORE = 8
    MIN_RECENT = 3
    BACK_SHARE = 0.2

    def __init__(self):
        self._reads: deque = deque(maxlen=400)
        self._since: Optional[float] = None
        self._steady: frozenset = frozenset()

    def note(self, texts, t: Optional[float] = None):
        words = frozenset(re.findall(r'[A-Z0-9]{3,}', ' '.join(map(str, texts or [])).upper()))
        self._reads.append((time.monotonic() if t is None else t, words))

    def gone(self, since: Optional[float], now: Optional[float] = None) -> Optional[bool]:
        """True: they vanished; False: still (or again) on screen; None: unknown."""
        if since is None:
            return None
        now = time.monotonic() if now is None else now
        reads = list(self._reads)
        if since != self._since:        # a new shift: fix what was steady before it
            before = [w for t, w in reads if since - self.LOOKBACK_S <= t < since]
            self._since = since
            self._steady = frozenset()
            if len(before) >= self.MIN_BEFORE:
                self._steady = frozenset(
                    x for x in frozenset().union(*before)
                    if sum(x in w for w in before) * 2 >= len(before))
        recent = [w for t, w in reads if t >= max(since, now - self.RECENT_S)]
        if not self._steady or len(recent) < self.MIN_RECENT:
            return None
        seen = frozenset().union(*recent)
        return len(self._steady & seen) < self.BACK_SHARE * len(self._steady)


class CadenceMonitor:
    """Polls ustreamer's /cadence once a second and feeds a CadenceTracker.

    A daemon thread; one small HTTP request a second (~4 KB of JSON), so it
    costs the main process next to nothing. Fails quiet: an ustreamer
    without /cadence (older build) just leaves the signal off."""

    WINDOW_S = 2.0
    POLL_S = 1.0

    def __init__(self, port: int = 9090, on_change=None):
        self.url = f'http://127.0.0.1:{port}/cadence?frames=160'
        self.tracker = CadenceTracker()
        self.graphics = ChannelGraphics()
        self.on_change = on_change
        self._frames: deque = deque(maxlen=400)
        self._seen_t = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.available: Optional[bool] = None

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name='cadence', daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()

    @property
    def break_active(self) -> bool:
        with self._lock:
            return self.tracker.active

    @property
    def graphics_gone(self) -> Optional[bool]:
        """ChannelGraphics verdict for the current film-rate stretch."""
        with self._lock:
            since = self.tracker.film_since
        return self.graphics.gone(since)

    def snapshot(self) -> dict:
        with self._lock:
            d = self.tracker.snapshot()
        d['available'] = self.available
        return d

    def _fetch(self) -> List[Tuple[float, float]]:
        with urllib.request.urlopen(self.url, timeout=2) as r:
            return [(float(t), float(m)) for t, m in json.load(r).get('frames', [])]

    def ingest(self, frames: List[Tuple[float, float]]) -> Optional[str]:
        """Add newly fetched frames and classify the last WINDOW_S of them."""
        new = [f for f in frames if f[0] > self._seen_t]
        if not new:
            return None
        self._seen_t = new[-1][0]
        # A frame's mad is relative to the frame before it in the dump; the
        # first one of each dump is -1 and is kept out of the window.
        self._frames.extend(new)
        end = self._frames[-1][0]
        win = [f for f in self._frames if f[0] > end - self.WINDOW_S]
        w = classify(win)
        if w is None:
            return None
        with self._lock:
            return self.tracker.feed(w)

    def _run(self):
        fails = 0
        while not self._stop.wait(self.POLL_S):
            try:
                change = self.ingest(self._fetch())
                self.available = True
                fails = 0
            except Exception as e:      # noqa: BLE001 - keep polling
                fails += 1
                if fails == 3:
                    logger.info(f"[Cadence] /cadence unavailable ({e}); signal off until it answers")
                    self.available = False
                continue
            if change and self.on_change:
                try:
                    self.on_change(change, self.snapshot())
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"[Cadence] on_change failed: {e}")
