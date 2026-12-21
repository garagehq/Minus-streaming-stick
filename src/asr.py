"""
ASR-based ad-content confirmation/veto via faster-whisper.

Role in the detection stack:
  OCR  → reads text *on the screen*           — authoritative for blocking
  d1  → classifies the *visual frame*        — primary AD/NO-AD signal
  ASR  → reads marketing-language *in speech* — confirms or vetoes d1

ASR is intentionally NOT a primary trigger. It only:
  (1) CONFIRMS a d1-alone block when marketing keywords are heard
      (becomes blocking_source "d1+asr" — higher confidence label).
  (2) VETOES a d1-alone block start, OR force-stops an active d1-only
      block, when the audio is clearly show dialog with no marketing
      language (zero marker hits over the rolling window).
  (3) Returns "unknown" when it has no signal yet (cold start, music-only,
      whisper hallucinations on silence). "unknown" lets d1 fire normally
      — we never let an ASR outage prevent legitimate blocking.

The OCR-driven paths (`blocking_source` "ocr" / "both") are NOT consulted
against ASR. OCR text on the screen is authoritative.

Engine: faster-whisper tiny.en (CTranslate2 int8). See
docs/ASR.md for the benchmark that drove this choice — 25% faster than
whisper.cpp at the same 10/10 corpus accuracy with cleaner transcripts.

Safety architecture (matches OCR/d1 worker pattern):
  - Audio comes from a parallel `tee` branch on the existing
    AudioPassthrough GStreamer pipeline (see AudioASRTap in src/audio.py).
    The tap is leaky so a slow ASR can never backpressure the audio
    passthrough to the TV.
  - faster-whisper runs in a CHILD PROCESS (src/asr_worker.py
    ASRProcess), not in this thread. This restores the hard-timeout
    safety story we previously got "for free" from invoking whisper.cpp
    as a binary subprocess: if the worker hangs, we kill the OS process.
  - This module runs a Python *thread* that pulls snapshots, calls the
    worker, and updates the rolling history.

Cost on RK3588 (measured, see docs/ASR.md):
  - faster-whisper tiny.en, 3 threads, 5-second window: ~1.14 s
    inference latency. With a 2-second snapshot cadence that leaves
    ~75% CPU idle margin in the ASR worker.
  - Model load: ~1 s for cached, ~3 s on first HF download.
  - Memory: model + CT2 runtime + ring buffer ≈ 250 MB.

whisper-tiny mis-transcribes like OCR mis-reads. The keyword set in
`asr_keywords.py` is designed for that constraint: phrase-level
matching with multiple variants per phrase, regex shape-matchers for
prices/URLs/phone numbers, and an exclusion list for show-dialog
mentions of money. If quality is insufficient with tiny.en, swap the
model via MINUS_ASR_MODEL=base.en — keyword module needs no change.
"""

import logging
import os
import re
import threading
import time
from collections import deque
from typing import Optional

from asr_keywords import count_marker_hits, explain_hits, strong_marker_hits
from asr_worker import ASRProcess, resolve_engine

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Defaults — overridable via env vars matching the existing MINUS_* pattern.
# ---------------------------------------------------------------------------
# Model name accepted by faster_whisper.WhisperModel(). Built-in sizes
# include 'tiny.en', 'base.en', 'small.en', 'medium.en', and 'large'.
# Can also be a path to a local model directory.
DEFAULT_ASR_MODEL = 'tiny.en'
ASR_MODEL = os.environ.get('MINUS_ASR_MODEL', DEFAULT_ASR_MODEL)


def is_asr_available() -> bool:
    """Whether the ASR backend is importable. Installs without
    faster-whisper installed will skip the tap branch entirely,
    keeping the audio pipeline byte-identical to pre-ASR shape."""
    try:
        from sensevoice_npu import is_available as _sensevoice_available
        if _sensevoice_available():
            return True
    except Exception:
        pass
    for mod in ('faster_whisper', 'moonshine_voice'):
        try:
            __import__(mod)
            return True
        except ImportError:
            continue
    return False


class ASRManager:
    """faster-whisper-driven ad-content confirmation/veto.

    Public API used by Minus:
      start()              → spawn worker + start background inference thread
      stop()               → signal shutdown
      verdict()            → 'confirm' / 'veto' / 'unknown'
      get_status()         → dict for /api/status surface
      is_enabled           → bool (set externally)
      enabled              → settable; False short-circuits verdict to 'unknown'

    Thread safety: `_history`, `last_*` attributes are guarded by `_lock`.
    `verdict()` is safe to call from the OCR/d1 decision loop hot path
    (single lock acquisition, O(window-size) iteration, no I/O).
    """

    # Rolling history window. Chosen to match d1 sliding-window
    # cadence — 8s is "the last few iterations" so a single noisy hit
    # doesn't carry forever, and a streak of cleanness over 4+ seconds
    # provides enough evidence to veto.
    HISTORY_WINDOW_S = 8.0
    # No veto for this long after a marker was heard (see verdict()).
    AD_CONTEXT_S = float(os.environ.get('MINUS_ASR_AD_CONTEXT_S', '30'))

    # How often to invoke whisper. Overlapping windows catch short bursts
    # of marketing copy that a non-overlapping grid might split. Env-
    # overridable (MINUS_ASR_INTERVAL).
    INFERENCE_INTERVAL_S = float(os.environ.get('MINUS_ASR_INTERVAL', '1.5'))

    # Audio window length per inference. Moonshine latency scales with how
    # much SPEECH is in the window — on dense continuous speech a 5s window
    # takes ~3.3s on the throttled RK3588 (too slow). A 2s window is ~1.6s
    # (p50), comfortably under 2s even on wall-to-wall casual speech.
    # Since ASR is now a CONFIRM-ONLY signal (the veto was removed), shorter
    # transcripts are low-cost: a CTA split across two windows still lands in
    # the 8s rolling history, and a missed confirm only changes the source
    # LABEL, never whether a block fires. Env-overridable (MINUS_ASR_WINDOW).
    WINDOW_SECONDS = float(os.environ.get('MINUS_ASR_WINDOW', '2.0'))

    def __init__(self, audio_tap, *, model_name: str = None, cpu_threads: int = 3):
        """audio_tap must be an AudioASRTap (see src/audio.py).
        It exposes `snapshot_to_wav(seconds)` returning True on success.
        """
        self._tap = audio_tap
        self._model_name = model_name or ASR_MODEL
        # What the worker actually runs (status/logs). SenseVoice on the NPU
        # costs a fixed ~0.38 s per window whatever its length, so it takes
        # 3 s windows (recall 85% vs 77% at 2 s on the asr-first benchmarks)
        # every second, unless MINUS_ASR_WINDOW / MINUS_ASR_INTERVAL say so.
        self.engine = resolve_engine()
        if self.engine == 'sensevoice':
            self.model_label = 'sensevoice-small-npu'
            if 'MINUS_ASR_WINDOW' not in os.environ:
                self.WINDOW_SECONDS = 3.0
            if 'MINUS_ASR_INTERVAL' not in os.environ:
                self.INFERENCE_INTERVAL_S = 1.0
        else:
            self.model_label = f"{self.engine}:{self._model_name}"
        self._cpu_threads = cpu_threads

        # Worker process (hard-timeout via process kill — see asr_worker.py)
        self._process = ASRProcess(model_name=self._model_name,
                                   cpu_threads=self._cpu_threads)

        # Runtime state
        self.is_running = False
        self.enabled = True
        self.inference_count = 0
        self.timeout_count = 0
        self.failure_count = 0
        self.killed_count = 0
        self.worker_restarts = 0         # dead/failed worker brought back
        self.worker_start_failures = 0   # restart attempts that failed
        self.last_transcript = ''
        self.last_marker_hits = 0
        self.last_inference_time = 0.0
        self.last_inference_latency = 0.0

        # Rolling history: (timestamp, marker_hits, transcript_alpha_word_count)
        self._history = deque(maxlen=32)
        self._last_hit_time = 0.0
        self._lock = threading.RLock()

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ----- lifecycle -----

    def start(self):
        if self.is_running:
            return
        if not is_asr_available():
            logger.warning("[ASR] no ASR engine installed (SenseVoice/moonshine/faster-whisper) — ASR disabled")
            return

        # A worker that fails to load now is retried by the loop with
        # backoff (_ensure_worker), so a failed boot load never leaves ASR
        # off for the rest of the boot.
        if not self._process.start():
            logger.warning(f"[ASR] worker process failed to start — retrying in "
                           f"{self._retry_delay(1):.0f}s (backoff to "
                           f"{self.WORKER_RETRY_MAX_S:.0f}s)")

        self._stop_event.clear()
        self.is_running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name='ASR')
        self._thread.start()
        logger.info(f"[ASR] started (model={self.model_label}, "
                    f"window={self.WINDOW_SECONDS}s, interval={self.INFERENCE_INTERVAL_S}s, "
                    f"threads={self._cpu_threads})")

    def stop(self):
        if not self.is_running:
            return
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        self.is_running = False
        # Stop the worker process
        try:
            self._process.stop()
        except Exception as e:
            logger.debug(f"[ASR] worker stop error: {e}")
        logger.info(f"[ASR] stopped after {self.inference_count} inferences "
                    f"(timeouts={self.timeout_count}, killed={self.killed_count}, "
                    f"failures={self.failure_count})")

    # ----- main loop -----

    def _loop(self):
        # Give the audio tap a moment to fill the ring buffer with at
        # least one window's worth of data. Without this we'd start
        # producing empty/short transcripts immediately on boot.
        if not self._stop_event.wait(self.WINDOW_SECONDS + 0.5):
            pass

        # Worker restart state (see _ensure_worker).
        retry = {'fails': 0 if self._worker_alive() else 1}
        retry['next'] = (time.monotonic() + self._retry_delay(1)
                         if retry['fails'] else 0.0)

        while not self._stop_event.is_set():
            try:
                if not self.enabled:
                    self._stop_event.wait(self.INFERENCE_INTERVAL_S)
                    continue

                if not self._ensure_worker(retry):
                    self._stop_event.wait(1.0)
                    continue

                if not self._tap.snapshot_to_wav(self.WINDOW_SECONDS):
                    # Tap not ready (not enough audio yet, or stalled).
                    self._stop_event.wait(self.INFERENCE_INTERVAL_S)
                    continue

                status, transcript, latency = self._process.transcribe(
                    self._tap.wav_path)
                self._record_result(status, transcript, latency)
            except Exception as e:
                logger.error(f"[ASR] loop iteration failed: {e}")
                self.failure_count += 1

            self._stop_event.wait(self.INFERENCE_INTERVAL_S)

    # ----- worker recovery -----

    # Backoff between attempts to bring a dead/failed worker back: 5, 10,
    # 20, ... seconds, capped at WORKER_RETRY_MAX_S. Retries never stop
    # while ASR is running; the cap keeps a permanently broken model
    # (missing files, NPU fault) from spawning a worker every few seconds.
    WORKER_RETRY_BASE_S = float(os.environ.get('MINUS_ASR_RETRY_BASE_S', '5'))
    WORKER_RETRY_MAX_S = float(os.environ.get('MINUS_ASR_RETRY_MAX_S', '300'))

    @classmethod
    def _retry_delay(cls, fails: int) -> float:
        return min(cls.WORKER_RETRY_BASE_S * (2 ** max(fails - 1, 0)),
                   cls.WORKER_RETRY_MAX_S)

    def _worker_alive(self) -> bool:
        p = getattr(self._process, 'process', None)
        return bool(self._process.is_ready and p is not None and p.is_alive())

    def _ensure_worker(self, retry: dict) -> bool:
        """True if the worker is ready for a transcribe. Otherwise, once its
        backoff has elapsed, try to start it again (blocks up to the worker
        load timeout). `retry` holds {'fails', 'next'} for the loop.

        Covers a load that failed at startup and a worker that died later
        (crash, or a hard-timeout restart whose reload failed): before this,
        either left ASR off until the service restarted."""
        if self._worker_alive():
            return True
        now = time.monotonic()
        if retry['fails'] == 0:
            # Was healthy and just died: retry right away.
            logger.warning("[ASR] worker not running — restarting it")
            retry['next'] = now
        if now < retry['next']:
            return False
        attempt = retry['fails'] + 1
        ok = self._process.start()
        if self._stop_event.is_set():
            # stop() ran while we were loading; don't leave a worker behind.
            if ok:
                self._process.stop()
            return False
        if ok:
            self.worker_restarts += 1
            logger.info(f"[ASR] worker back up (attempt {attempt})")
            retry['fails'] = 0
            return True
        retry['fails'] = attempt
        retry['next'] = time.monotonic() + self._retry_delay(attempt)
        self.worker_start_failures += 1
        logger.warning(f"[ASR] worker start attempt {attempt} failed — next try in "
                       f"{self._retry_delay(attempt):.0f}s")
        return False

    def _record_result(self, status: str, transcript: str, latency: float):
        hits = count_marker_hits(transcript) if status == 'ok' else 0
        now = time.time()
        with self._lock:
            self.inference_count += 1
            if status == 'timeout':
                self.timeout_count += 1
            elif status == 'killed':
                self.killed_count += 1
            elif status == 'error':
                self.failure_count += 1
            self.last_inference_time = now
            self.last_inference_latency = latency
            if status == 'ok':
                self.last_transcript = transcript
                self.last_marker_hits = hits
                alpha_word_count = len(re.findall(r'[a-z]{2,}', transcript.lower()))
                strong = strong_marker_hits(transcript) if hits else 0
                self._history.append((now, hits, alpha_word_count, strong))
                if hits > 0:
                    self._last_hit_time = now
                cutoff = now - self.HISTORY_WINDOW_S
                while self._history and self._history[0][0] < cutoff:
                    self._history.popleft()

        if status == 'ok' and (hits > 0 or len(transcript) >= 20):
            preview = transcript[:80].replace('\n', ' ')
            if hits > 0:
                markers = explain_hits(transcript)[:5]
                logger.info(f"[ASR] hits={hits} ({latency:.2f}s) markers={markers} text='{preview}'")
            else:
                logger.debug(f"[ASR] hits=0 ({latency:.2f}s) text='{preview}'")
        elif status != 'ok':
            logger.debug(f"[ASR] inference {status} ({latency:.2f}s)")

    # ----- decision API -----

    def confirms_strongly(self, window_s: float = None) -> bool:
        """Did the last `window_s` (default the 8 s window) sound clearly
        like an ad? Two or more markers in one transcript, or one that is
        not common in songs and ordinary speech (asr_keywords.
        LOOSE_ASR_MARKERS, brand names).

        verdict() says 'confirm' on any single marker; that is right for
        labelling and holding blocks, but a weak on-screen read (a lone "ad"
        in noise) needs more than one sung "don't wait" to vouch for it.
        """
        if not self.is_running or not self.enabled:
            return False
        cutoff = time.time() - (window_s if window_s else self.HISTORY_WINDOW_S)
        with self._lock:
            recent = [h for h in self._history if h[0] >= cutoff]
        # Two markers in one transcript, not one marker heard twice: a
        # chorus repeats ("brand new" in back-to-back windows, 12:19).
        most = max((h[1] for h in recent), default=0)
        strong = sum(h[3] for h in recent if len(h) > 3)
        return strong >= 1 or most >= 2

    def verdict(self, window_s: float = None) -> str:
        """Three-state output: 'confirm' / 'veto' / 'unknown'.

        Used by Minus._update_blocking_state for d1-alone start
        gate and the mid-block force-stop. See the module-level docstring
        for the role contract.

        Decision rule:
          - disabled or not running        → 'unknown' (never blocks d1)
          - any marker hits in window      → 'confirm' (marketing heard)
          - no hits AND ≥1 inference with
            transcribed speech in window   → 'veto'   (show audio, not ad)
          - otherwise                      → 'unknown' (no useful signal)
        """
        if not self.is_running or not self.enabled:
            return 'unknown'
        now = time.time()
        with self._lock:
            # window_s: only inferences that finished this recently. The
            # start veto uses a short one so the audio it judges is the
            # audio of what d1 is looking at, not the video before it: an
            # 8 s window still held the previous music video's lyrics when a
            # Zepbound ad began and vetoed it (minus, 2026-10-19 09:28 UTC).
            cutoff = now - (window_s if window_s else self.HISTORY_WINDOW_S)
            recent = [h for h in self._history if h[0] >= cutoff]
        if not recent:
            return 'unknown'
        total_hits = sum(h[1] for h in recent)
        if total_hits > 0:
            return 'confirm'
        # Ad context: an ad that said something marketing-like in the last
        # AD_CONTEXT_S is most likely still the ad (they run 15-90 s, and
        # stretches of them -- side-effect lists, a jingle, a story -- have no
        # markers). Not 'confirm': that would hold a block on show content
        # after the ad; just no veto.
        last_hit = getattr(self, '_last_hit_time', 0.0)
        if last_hit and now - last_hit < self.AD_CONTEXT_S:
            return 'unknown'
        total_words = sum(h[2] for h in recent)
        if total_words >= 10:
            return 'veto'
        return 'unknown'

    # ----- test / diagnostics -----

    def test_transcribe(self, wav_path: str) -> dict:
        """Run a WAV through the live ASR worker and fold the result into the
        rolling state (so /api/status + the webui ASR-Live panel reflect it).

        Lets ASR be exercised end-to-end without live HDMI-RX audio (e.g. when
        the TV/HDMI-TX is off and the source sends digital silence). Starts the
        worker on demand if it isn't running yet.
        """
        if not is_asr_available():
            return {'success': False, 'error': 'faster-whisper/moonshine not installed'}
        # The worker is independent of the audio tap — it just transcribes a
        # file — so we can start it even if the audio pipeline never came up.
        if not self._process.is_ready:
            if not self._process.start():
                return {'success': False, 'error': 'ASR worker failed to start'}
            self.is_running = True
        status, text, latency = self._process.transcribe(wav_path)
        self._record_result(status, text, latency)
        hits = count_marker_hits(text) if status == 'ok' else 0
        return {
            'success': status == 'ok',
            'status': status,
            'transcript': text,
            'latency_s': round(latency, 3),
            'marker_hits': hits,
            'verdict': self.verdict(),
        }

    # ----- status surface -----

    def get_status(self) -> dict:
        with self._lock:
            history_len = len(self._history)
            recent_hits_sum = sum(h[1] for h in self._history)
        latency_stats = self._process.get_latency_stats() if self._process else {}
        return {
            'available': is_asr_available(),
            'enabled': self.enabled,
            'running': self.is_running,
            'engine': self.engine,
            'model': self.model_label,
            'inference_count': self.inference_count,
            'timeout_count': self.timeout_count,
            'killed_count': self.killed_count,
            'failure_count': self.failure_count,
            'worker_ready': self._worker_alive(),
            'worker_restarts': self.worker_restarts,
            'worker_start_failures': self.worker_start_failures,
            'verdict': self.verdict(),
            'history_window_s': self.HISTORY_WINDOW_S,
            'history_entries': history_len,
            'recent_hits_sum': recent_hits_sum,
            'last_transcript': self.last_transcript[:200],
            'last_marker_hits': self.last_marker_hits,
            'last_latency_s': round(self.last_inference_latency, 3),
            'p50_latency_s': latency_stats.get('p50_s', 0.0),
            'p95_latency_s': latency_stats.get('p95_s', 0.0),
            'max_latency_s': latency_stats.get('max_s', 0.0),
            'latency_samples': latency_stats.get('samples', 0),
        }
