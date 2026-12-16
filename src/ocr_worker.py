"""
OCR Worker Process - runs OCR in separate process for hard timeout capability.

This allows us to actually KILL stuck OCR inference instead of just timing out.
"""

import gc
import os
import re
import sys
import time
import multiprocessing as mp
from multiprocessing import Process, Queue, Event

# Use 'spawn' start method to avoid inherited file descriptors and process state issues
# This prevents "can only join a child process" errors from RKNN runtime
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass  # Already set


# Heap upkeep (minus, 2026-10-29 soak): the worker's RSS grew ~110 MB/h. The
# loop's gc.collect(0) after each reply frees rknnlite's per-call buffers,
# which sit in reference cycles until a collection. Before that, most of the
# growth was freed-but-unreturned glibc heap from the RKNN inference calls:
# malloc_trim(0) on the live worker gave back 109 MB at once. A smaller part
# (~30 MB/h) survived the trim. So the worker trims every TRIM_EVERY requests
# (~0.7 ms), and OCRProcess restarts it between requests once its RSS is still
# over RSS_CAP_MB (~1 s of models + warmup; at the observed rate about daily).
TRIM_EVERY = 500
RSS_CAP_MB = 1024


def _trim_heap():
    """malloc_trim(0): hand freed heap pages back to the kernel."""
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception:
        pass


def _rss_mb(pid):
    """RSS of `pid` in MB, or None if it can't be read."""
    try:
        with open(f'/proc/{pid}/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return None


def _ocr_worker_main(request_queue, response_queue, ready_event, shutdown_event):
    """
    Main function for OCR worker process.

    Loads models once, then processes requests until shutdown.
    """
    # Reset inherited signal handlers so SIGTERM from parent just exits cleanly
    # instead of running minus.stop() (inherited via fork), which deadlocks
    # and corrupts RKNN runtime state across subsequent worker respawns.
    import signal
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    import logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    logger = logging.getLogger('OCRWorker')

    try:
        # Import OCR (relative to this file, so the checkout location doesn't matter)
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from ocr import PaddleOCR
        from config import OCR_MODEL_DIR, resolve_ocr_models

        # Resolve the model set (PP-OCRv3 or v6 — each with its own dictionary
        # and DB thresholds; see config.OCR_MODEL_GENERATIONS).
        models = resolve_ocr_models()
        if not models:
            logger.error(f"[OCRWorker] Models not found in {OCR_MODEL_DIR}")
            return

        # Load models
        logger.info(f"[OCRWorker] Loading models ({models['version']}) from "
                    f"{models['base_dir']}...")
        ocr = PaddleOCR(models['det'], models['rec'], models['dict'],
                        db_params=models['db_params'])
        if not ocr.load_models():
            logger.error("[OCRWorker] Failed to load models")
            return

        # Extended warmup to ensure RKNN NPU is fully ready for real frames
        # 4 inferences with varying content to warm all code paths
        load_start = time.time()
        try:
            import numpy as np
            for i in range(4):
                # Create varied warmup images (noise, gradients, edges, text-like)
                if i == 0:
                    # Pure noise
                    warmup_img = np.random.randint(0, 255, (540, 960, 3), dtype=np.uint8)
                elif i == 1:
                    # Gradient (simulates video content)
                    arr = np.zeros((540, 960, 3), dtype=np.uint8)
                    arr[:, :, 0] = np.linspace(0, 255, 960).reshape(1, -1).astype(np.uint8)
                    arr[:, :, 1] = np.linspace(255, 0, 540).reshape(-1, 1).astype(np.uint8)
                    warmup_img = arr
                elif i == 2:
                    # High contrast edges (simulates text/UI elements)
                    arr = np.zeros((540, 960, 3), dtype=np.uint8)
                    arr[::2, :, :] = 255
                    warmup_img = arr
                else:
                    # Mixed content
                    warmup_img = np.random.randint(50, 200, (540, 960, 3), dtype=np.uint8)

                start_w = time.time()
                _ = ocr.ocr(warmup_img)
                logger.debug(f"[OCRWorker] Warmup {i+1}/4: {time.time() - start_w:.2f}s")

            total_time = time.time() - load_start
            logger.info(f"[OCRWorker] Warmup complete (4 inferences in {total_time:.1f}s)")
        except Exception as e:
            logger.warning(f"[OCRWorker] Warmup failed (non-fatal): {e}")

        logger.info("[OCRWorker] Models loaded, ready for requests")
        ready_event.set()

        # Process requests with keepalive
        last_inference_time = time.time()
        KEEPALIVE_INTERVAL = 20.0  # Run keepalive if idle for 20s
        served = 0

        while not shutdown_event.is_set():
            try:
                # Wait for request with timeout so we can check shutdown and keepalive
                try:
                    request = request_queue.get(timeout=1.0)
                except:
                    # No request - check if we need keepalive
                    if time.time() - last_inference_time > KEEPALIVE_INTERVAL:
                        try:
                            import numpy as np
                            warmup_img = np.random.randint(0, 255, (540, 960, 3), dtype=np.uint8)
                            _ = ocr.ocr(warmup_img)
                            gc.collect(0)
                            last_inference_time = time.time()
                            logger.debug("[OCRWorker] Keepalive inference completed")
                        except:
                            pass
                    continue

                if request is None:  # Shutdown signal
                    break

                frame_data, request_type = request

                # Convert frame back to numpy array if needed (Queue may serialize as list)
                if isinstance(frame_data, list):
                    frame_rgb = np.array(frame_data, dtype=np.uint8)
                else:
                    frame_rgb = frame_data

                if request_type == 'ocr':
                    reply = ('ok', ocr.ocr(frame_rgb))
                elif request_type == 'check_ad':
                    # OCR + keyword check (check_ad_keywords returns a 4-tuple)
                    ocr_results = ocr.ocr(frame_rgb)
                    is_ad, keywords, _texts, _terminal = ocr.check_ad_keywords(ocr_results)
                    reply = ('ok', (is_ad, keywords, ocr_results))
                else:
                    reply = ('error', 'Unknown request type')
                if reply[0] == 'ok':
                    last_inference_time = time.time()
                    served += 1
                    # Trim before replying, so OCRProcess's RSS check on
                    # this reply sees the trimmed heap.
                    if served % TRIM_EVERY == 0:
                        gc.collect(0)   # so the trim also returns what it frees
                        _trim_heap()
                response_queue.put(reply)
                # rknnlite's inference() leaves its ctypes input/output
                # buffers in reference cycles; without a collection they pile
                # up until Python's cyclic GC runs (worker swung 60-580 MB
                # over a soak, 2026-10-28). ~2 ms, after the reply.
                gc.collect(0)

            except Exception as e:
                logger.error(f"[OCRWorker] Error processing request: {e}")
                response_queue.put(('error', str(e)))

        logger.info("[OCRWorker] Shutting down")
        ocr.release()

    except Exception as e:
        import traceback
        print(f"[OCRWorker] Fatal error: {e}")
        traceback.print_exc()


class OCRProcess:
    """
    Manages OCR in a separate process with hard timeout capability.

    If inference takes longer than timeout, the process is KILLED and restarted.
    """

    # Kill OCR if a single inference takes longer than this. NOTE this covers
    # only the worker round-trip (IPC + PaddleOCR); snapshot capture happens
    # in the caller and is NOT included.
    #
    # 1.0s was too tight and sat right on top of the natural latency tail.
    # Measured over 57k successful frames (Aug 2026): p50 202ms, p90 336ms,
    # p99 845ms, p99.9 990ms, max 1093ms — so the slowest ~0.75% of frames
    # crossed the limit and were killed: 1933 kills in 4 days (~440/day),
    # each costing a worker kill + ~3s model reload = ~22 min/day with no
    # OCR, arriving in bursts of up to 100/hour where nearly every cycle
    # died and restarted. The slow frames are text-DENSE screens (sports
    # scoreboards, credits, menu grids); PaddleOCR recognises per detected
    # box, so latency scales with the number of text regions.
    #
    # 1.5s clears the observed maximum with ~40% headroom while still
    # catching a genuine hang quickly. Overridable per-instance from
    # MinusConfig.ocr_timeout (the documented --ocr-timeout flag, which
    # until now was parsed, stored, and never read by anything).
    DEFAULT_HARD_TIMEOUT = 1.5
    HARD_TIMEOUT = DEFAULT_HARD_TIMEOUT  # class-level fallback

    def __init__(self, hard_timeout: float = None):
        # Instance attribute shadows the class constant so existing
        # `self.HARD_TIMEOUT` reads keep working unchanged.
        if hard_timeout is not None:
            try:
                ht = float(hard_timeout)
                if ht > 0:
                    self.HARD_TIMEOUT = ht
            except (TypeError, ValueError):
                pass
        self.process = None
        self.request_queue = None
        self.response_queue = None
        self.ready_event = None
        self.shutdown_event = None
        self.is_ready = False
        self._restart_count = 0
        self._consecutive_timeouts = 0
        self._served = 0

    def start(self):
        """Start the OCR worker process."""
        if self.process is not None and self.process.is_alive():
            # Process running - check if ready
            if self.ready_event is not None and self.ready_event.is_set():
                self.is_ready = True
            return self.is_ready

        # Create communication queues
        self.request_queue = Queue()
        self.response_queue = Queue()
        self.ready_event = Event()
        self.shutdown_event = Event()

        # Start worker process
        self.process = Process(
            target=_ocr_worker_main,
            args=(self.request_queue, self.response_queue, self.ready_event, self.shutdown_event),
            daemon=True
        )
        self.process.start()
        self._served = 0  # in step with the new worker's own request count

        # Wait for models to load (up to 30s), polling on the monotonic
        # clock: a single ready_event.wait(timeout=30) has a wall-clock
        # deadline, which the boot NTP clock step on units without an RTC
        # battery expires at once (see ASRProcess.start).
        start = time.monotonic()
        while time.monotonic() - start < 30.0:
            if self.ready_event.wait(timeout=0.5):
                self.is_ready = True
                return True
            if not self.process.is_alive():
                break
        self.kill()
        return False

    def kill(self):
        """Kill the OCR worker process."""
        if self.process is not None:
            self.shutdown_event.set()
            # Try graceful shutdown first
            self.process.terminate()
            self.process.join(timeout=3.0)
            if self.process.is_alive():
                # Force kill if still running
                self.process.kill()
                self.process.join(timeout=1.0)
            self.process = None
        self.is_ready = False

    def restart(self):
        """Kill and restart the OCR worker.

        Uses exponential backoff if restarting frequently (prevents restart loops).
        """
        import logging
        logger = logging.getLogger('Minus.OCR')

        self._restart_count += 1
        self._consecutive_timeouts += 1

        # Calculate backoff based on consecutive timeouts
        # 1st timeout: 1s, 2nd: 2s, 3rd+: 4s max
        if self._consecutive_timeouts >= 3:
            backoff = 4.0
            logger.warning(f"[OCRProcess] Multiple timeouts ({self._consecutive_timeouts}), using {backoff}s backoff")
        elif self._consecutive_timeouts >= 2:
            backoff = 2.0
        else:
            backoff = 1.0

        self.kill()

        # Clear any stale responses
        if self.response_queue is not None:
            while not self.response_queue.empty():
                try:
                    self.response_queue.get_nowait()
                except:
                    break

        # Wait for NPU resources to be released
        time.sleep(backoff)

        return self.start()

    def ocr(self, frame_rgb):
        """
        Run OCR with hard timeout.

        Returns:
            list  — OCR ran. May be EMPTY, which is a real observation
                    ("this frame has no text"), i.e. genuine no-ad evidence.
            None  — OCR could NOT run (worker down, worker error, or hard
                    timeout + kill). This is absence of evidence, NOT evidence
                    of absence, and callers must not treat it as a no-ad vote.
                    Conflating the two is what made a block drop mid-ad
                    whenever a text-dense frame pushed inference past the
                    timeout — see the anti-waffle notes in minus.py.
        """
        if not self.is_ready or self.process is None or not self.process.is_alive():
            if not self.start():
                return None

        start_time = time.time()

        # Send request
        self.request_queue.put((frame_rgb, 'ocr'))

        # Wait for response with hard timeout
        try:
            status, result = self.response_queue.get(timeout=self.HARD_TIMEOUT)

            if status == 'ok':
                # Reset consecutive timeout counter on success
                self._consecutive_timeouts = 0
                self._check_worker_memory()
                return result if result is not None else []
            else:
                # Worker reported an error — it did not observe the frame.
                return None

        except:
            # TIMEOUT - kill the process
            elapsed = time.time() - start_time
            import logging
            logging.getLogger('Minus.OCR').warning(
                f"[OCRProcess] HARD KILL after {elapsed:.1f}s (timeout #{self._consecutive_timeouts + 1}) - restarting worker"
            )
            self.restart()
            return None

    def _check_worker_memory(self):
        """Every TRIM_EVERY replies (the worker trims just before that reply), replace
        the worker if its RSS is still over RSS_CAP_MB. Runs between requests,
        so no frame waits on a dying worker, and it is not a timeout: no
        backoff, and it does not count toward restart_count.

        Never raises: it runs inside ocr()'s try, whose bare except treats
        any exception as a hard timeout (frame lost, worker killed)."""
        import logging
        try:
            self._served = getattr(self, '_served', 0) + 1
            if self._served % TRIM_EVERY or self.process is None:
                return
            rss = _rss_mb(self.process.pid)
            if rss is None or rss <= RSS_CAP_MB:
                return
            logging.getLogger('Minus.OCR').info(
                f"[OCRProcess] Worker RSS {rss} MB after trim exceeds {RSS_CAP_MB} MB "
                f"({self._served} requests) - restarting it (planned)")
            self.kill()
            self.start()
        except Exception as e:
            logging.getLogger('Minus.OCR').warning(f"[OCRProcess] Worker memory check failed: {e}")

    def release(self):
        """Release the OCR worker process."""
        self.kill()

    def load_models(self):
        """Compatibility method - starts the worker process."""
        return self.start()

    @property
    def restart_count(self):
        return self._restart_count

    def check_ad_keywords(self, ocr_results):
        """
        Check OCR results for ad-related keywords.
        This runs locally (not in worker) since it's just string matching.

        Delegates to PaddleOCR.check_ad_keywords (src/ocr.py) — the single
        source of truth. This class used to carry its own copy of the
        keyword lists and patterns, and that copy silently drifted stale
        TWICE (missing "Ad1:09" timestamp handling in May 2026; missing
        the 'skip'/'sponsor'/'promoted'/Spanish keywords in Aug 2026 —
        real ads on screen matched nothing while the boot log printed the
        rich list from ocr.py). Do not reintroduce a local copy. See
        docs/ENGINEERING_NOTES.md, "OCR Worker Keyword-Pattern Drift".

        Returns:
            Tuple of (found_ad, matched_keywords, all_texts, is_terminal)
        """
        from ocr import PaddleOCR
        return PaddleOCR.check_ad_keywords(ocr_results)
