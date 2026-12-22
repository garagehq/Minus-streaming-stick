#!/usr/bin/env python3
"""
Minus - HDMI passthrough with ML-based ad detection.

Architecture:
- ustreamer captures from HDMI-RX and serves MJPEG stream + HTTP snapshot
- GStreamer with input-selector for instant video/blocking switching
- PaddleOCR on RKNN NPU core 0 detects ad-related text (~400ms)
- d1-omni-600M on RKNN NPU core 2 decides ad / screen state (~0.8s, one forward pass)
- Spanish vocabulary practice during ad blocks!

Key insight: Using GStreamer input-selector allows instant switching between
video and blocking overlay without any process restart or black screen gap.

Performance:
- Display: 30fps via GStreamer kmssink (NV12 → DRM plane 72)
- Snapshot: ~150ms non-blocking HTTP capture
- OCR: ~400-500ms per frame on RKNN NPU
- d1: ~0.8s per frame on RKNN NPU core 2 (320x320, fp16)
- Ad blocking: INSTANT switching via input-selector
"""

# ============================================================================
# EARLY BANDWIDTH FALLBACK CHECK
# Must run BEFORE any imports that might touch DRM/GStreamer
# ============================================================================
import os as _os
import subprocess as _subprocess
import time as _time

_FALLBACK_MARKER = '/tmp/minus_bandwidth_fallback_needed'
if _os.path.exists(_FALLBACK_MARKER):
    try:
        with open(_FALLBACK_MARKER, 'r') as _f:
            _connector_id = _f.read().strip()
        _os.remove(_FALLBACK_MARKER)
        print(f"[EARLY INIT] Bandwidth fallback marker found for connector {_connector_id}")

        # Aggressively kill ALL modetest and ustreamer processes to ensure DRM is free
        # The previous service instance might have left stuck processes
        print("[EARLY INIT] Killing any stuck DRM processes...")
        for _attempt in range(5):
            _subprocess.run(['pkill', '-9', 'modetest'], capture_output=True, timeout=2)
            # By path: ustreamer's process name is "main", not "ustreamer".
            _subprocess.run(['pkill', '-9', '-f', '^' + _os.environ.get(
                'MINUS_USTREAMER_PATH', '/home/radxa/ustreamer-patched') + '( |$)'],
                capture_output=True, timeout=2)
            _subprocess.run(['pkill', '-9', 'ustreamer'], capture_output=True, timeout=2)
            _time.sleep(0.5)

            # Check if any are still running
            _check = _subprocess.run(['pgrep', 'modetest'], capture_output=True)
            if _check.returncode != 0:  # No modetest found
                print(f"[EARLY INIT] DRM processes cleared after {_attempt + 1} attempts")
                break
        else:
            print("[EARLY INIT] Warning: Could not clear all modetest processes")

        # Wait for DRM to fully release
        _time.sleep(2)

        # Set color_format to YCbCr 4:2:0 (value=3) BEFORE any DRM processes start
        print(f"[EARLY INIT] Setting color_format to YCbCr 4:2:0 on connector {_connector_id}")

        # Try multiple times with short timeout
        for _attempt in range(5):
            # Kill any stuck modetest before each attempt
            _subprocess.run(['pkill', '-9', 'modetest'], capture_output=True, timeout=2)
            _time.sleep(0.3)

            try:
                _result = _subprocess.run(
                    ['sudo', 'modetest', '-M', 'rockchip', '-w', f'{_connector_id}:color_format:3'],
                    capture_output=True, text=True, timeout=5
                )
                if _result.returncode == 0:
                    print(f"[EARLY INIT] Bandwidth fallback applied successfully on attempt {_attempt + 1}")
                    break
                else:
                    print(f"[EARLY INIT] Attempt {_attempt + 1}: modetest returned {_result.returncode}")
            except _subprocess.TimeoutExpired:
                print(f"[EARLY INIT] Attempt {_attempt + 1}: timeout, killing modetest...")
                _subprocess.run(['pkill', '-9', 'modetest'], capture_output=True, timeout=2)
                _time.sleep(1)
        else:
            print("[EARLY INIT] Failed to apply bandwidth fallback after 5 attempts")

    except Exception as _e:
        print(f"[EARLY INIT] Error applying bandwidth fallback: {_e}")
        if _os.path.exists(_FALLBACK_MARKER):
            _os.remove(_FALLBACK_MARKER)

# Clean up early init variables
del _os, _subprocess, _time, _FALLBACK_MARKER
# ============================================================================

import argparse
import gc
import glob
import os
import sys
import signal
import time
import logging
import logging.handlers
import threading
import subprocess
import re
import json
import difflib
from pathlib import Path

# Memory diagnosis: MINUS_TRACEMALLOC=1 starts Python allocation tracing at
# import time so /api/debug/memory can attribute heap growth to call sites.
# ~1.5-2x allocation overhead — diagnosis only, not for steady-state use.
# Guard on __main__: multiprocessing's spawn start method re-imports this
# module as __mp_main__ inside every OCR/d1/ASR worker, and the env var is
# inherited — without the guard the workers would trace too (observed: d1
# model load blew past its 60s preload budget).
if os.environ.get('MINUS_TRACEMALLOC', '0') == '1' and __name__ == '__main__':
    import tracemalloc
    tracemalloc.start(int(os.environ.get('MINUS_TRACEMALLOC_FRAMES', '5')))
from datetime import datetime
# Process-based OCR/d1 workers handle timeouts internally (no ThreadPoolExecutor needed)

import numpy as np
import cv2

# System settings file
SYSTEM_SETTINGS_FILE = Path.home() / '.minus_system_settings.json'


# =============================================================================
# Console Blanking - Hide dmesg/login screen before GStreamer takes over
# =============================================================================
# Add src directory to path early so we can import console module
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from console import blank_console, restore_console


def _norm_alnum(s: str) -> str:
    """Lowercase alphanumeric-only — robust OCR-text identity key
    (drops the spacing/punctuation jitter OCR adds frame-to-frame)."""
    return ''.join(c.lower() for c in s if c.isalnum())


# Blank the console immediately on import (before any output)
blank_console()


# Note: Previously had SuppressLibjpegWarnings context manager here but it caused
# file descriptor leaks over time (~500k calls over 13hrs exhausted FD limit).
# libjpeg warnings are harmless, so we just let them through now.

# Set up logging with rotation (max 5MB, keep 3 backups)
log_format = '%(asctime)s [%(levelname).1s] %(message)s'
log_datefmt = '%Y-%m-%d %H:%M:%S'

# Configure root logger
root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)

# Remove any existing handlers to prevent duplicates
for handler in root_logger.handlers[:]:
    root_logger.removeHandler(handler)

# Add file handler with rotation
# Use /tmp/minus.log - sudoers allows passwordless management
log_file = Path('/tmp/minus.log')
try:
    if log_file.exists():
        try:
            with open(log_file, 'a'):
                pass
        except PermissionError:
            # Use sudo to fix permissions (sudoers.d/minus allows this)
            import subprocess
            subprocess.run(['sudo', 'rm', '-f', str(log_file)], capture_output=True)
    if not log_file.exists():
        log_file.touch(mode=0o666)
except Exception:
    pass

file_handler = logging.handlers.RotatingFileHandler(
    log_file,
    maxBytes=5*1024*1024,  # 5MB
    backupCount=3
)
file_handler.setFormatter(logging.Formatter(log_format, log_datefmt))
file_handler.setLevel(logging.INFO)
root_logger.addHandler(file_handler)

# Add console handler for terminal output
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(logging.Formatter(log_format, log_datefmt))
console_handler.setLevel(logging.INFO)
root_logger.addHandler(console_handler)

logger = logging.getLogger('Minus')

# Suppress OpenCV JPEG warnings (this only affects OpenCV's own logging, not libjpeg)
os.environ['OPENCV_LOG_LEVEL'] = 'ERROR'

# Import extracted modules
from drm import probe_drm_output
from v4l2 import probe_v4l2_device
from ustreamer_proc import kill_ustreamer
import ustreamer_proc
from config import MinusConfig, USTREAMER_PATH, OCR_MODEL_DIR, D1_MODEL_LABEL, D1_MODEL_DIR
from capture import UstreamerCapture
from screenshots import ScreenshotManager
from skip_detection import check_skip_opportunity, extract_ad_seconds_remaining

# Import OCR module
try:
    from ocr_worker import OCRProcess
    from ocr import PaddleOCR
    HAS_OCR = True
except ImportError as e:
    logger.warning(f"OCR module not available: {e}")
    HAS_OCR = False
    PaddleOCR = None

# Import AdBlocker module
try:
    from ad_blocker import AdBlocker
    HAS_ADBLOCKER = True
except ImportError as e:
    logger.warning(f"AdBlocker module not available: {e}")
    HAS_ADBLOCKER = False

# Import the d1 decider (process-based, so a stuck NPU call can be killed)
try:
    from decider_worker import DeciderProcess
    from d1_decider import model_present as d1_model_present
    HAS_D1 = True
except ImportError as e:
    logger.warning(f"d1 decider module not available: {e}")
    HAS_D1 = False

# Import Audio module
try:
    from audio import AudioPassthrough, AudioASRTap
    HAS_AUDIO = True
except ImportError as e:
    logger.warning(f"Audio module not available: {e}")
    HAS_AUDIO = False

# Import ASR module (faster-whisper-driven, runs in a subprocess worker
# for hard-timeout safety — see src/asr_worker.py). Optional — installs
# without faster-whisper will skip the audio-tap branch and the ASR
# thread, leaving the audio pipeline byte-identical to the pre-ASR shape.
try:
    from asr import ASRManager, is_asr_available
    HAS_ASR = True
except ImportError as e:
    logger.warning(f"ASR module not available: {e}")
    HAS_ASR = False
    def is_asr_available():
        return False

# Frame cadence (src/cadence.py): a film-rate stretch inside live content
# is a commercial break. Reads ustreamer's /cadence; stdlib only.
from cadence import CadenceMonitor

# Import Health Monitor
try:
    from health import HealthMonitor, hdmi_output_connected as _hdmi_output_connected
    HAS_HEALTH = True
except ImportError as e:
    logger.warning(f"Health module not available: {e}")
    HAS_HEALTH = False

    def _hdmi_output_connected():   # unknown without the health module: keep retrying
        return True

# Import Web UI
try:
    from webui import WebUI
    HAS_WEBUI = True
except ImportError as e:
    logger.warning(f"WebUI module not available: {e}")
    HAS_WEBUI = False

# Import Fire TV Setup Manager
try:
    from fire_tv_setup import FireTVSetupManager
    from autonomous_mode import AutonomousMode
    HAS_FIRE_TV = True
except ImportError as e:
    logger.warning(f"Fire TV module not available: {e}")
    HAS_FIRE_TV = False

# Import IR Transmitter (REI 8K HDMI switch control via PWM3)
try:
    from ir_transmitter import IRTransmitter
    HAS_IR = True
except ImportError as e:
    logger.warning(f"IR transmitter module not available: {e}")
    HAS_IR = False

# Import Status LED controller (WS2812B status strip on SPI0 MOSI)
try:
    from status_led_controller import StatusLEDController
    HAS_STATUS_LEDS = True
except ImportError as e:
    logger.warning(f"Status LED module not available: {e}")
    HAS_STATUS_LEDS = False

# Import Notification Overlay
try:
    from overlay import NotificationOverlay, SystemNotification
    import overlay as overlay_mod
    HAS_OVERLAY = True
except ImportError as e:
    logger.warning(f"Overlay module not available: {e}")
    HAS_OVERLAY = False

# Import WiFi Manager
try:
    from wifi_manager import get_wifi_manager, WiFiManager
    HAS_WIFI_MANAGER = True
except ImportError as e:
    logger.warning(f"WiFi Manager module not available: {e}")
    HAS_WIFI_MANAGER = False


class Minus:
    """
    Minus - HDMI passthrough with ML-based ad detection.

    Uses a single GStreamer pipeline with input-selector for instant
    switching between video and blocking overlay.
    """

    # Audio as a blocking input (setting `block_requires_audio`, default on),
    # for d1-alone detections only: menus, home-screen banners and paused
    # screens are silent and fool d1; ads on screen that OCR can read
    # block regardless. a d1-alone block doesn't start after this long
    # without audio, and ends after the longer one. See _audio_quiet_seconds().
    AUDIO_GATE_START_QUIET_S = float(os.environ.get('MINUS_AUDIO_GATE_START_S', '3'))
    AUDIO_GATE_STOP_QUIET_S = float(os.environ.get('MINUS_AUDIO_GATE_STOP_S', '10'))
    # The ad player's controls read this recently count as still on screen
    # (exempts a block from 'No Blocking Without Sound').
    AD_PLAYER_UI_HOLD_S = 5.0
    # An ASR veto (show dialog, no ad language) holds back a d1-alone block
    # only while d1 agreement is below this. See _update_blocking_state.
    ASR_VETO_MAX_D1_RATIO = float(os.environ.get('MINUS_ASR_VETO_MAX_D1', '0.95'))
    # ...and d1 overrules a veto only if its AD calls are also confident.
    ASR_VETO_MIN_D1_CONF = float(os.environ.get('MINUS_ASR_VETO_MIN_D1_CONF', '0.85'))
    # a d1-alone block needs d1's recent decisions to still say AD at the
    # moment it would start (the d1_ad_detected flag is sticky).
    D1_ALONE_START_MIN_RATIO = float(os.environ.get('MINUS_D1_ALONE_MIN_START', '0.6'))
    # ...and only on what ASR heard in the last few seconds (see the veto).
    ASR_VETO_WINDOW_S = float(os.environ.get('MINUS_ASR_VETO_WINDOW_S', '2.5'))

    # ── Thermal-degraded blocking parameters (src/thermal.py) ─────────────
    # Swapped in while the kernel is actively throttling the CPU; originals
    # are restored on recovery. Rationale: throttled cores slow OCR/d1
    # cadence, so the normal fast-stop tuning flip-flops the overlay.
    THERMAL_DEGRADED_PARAMS = {
        'OCR_STOP_THRESHOLD': 5,            # base 3 + 2; keeps the same
                                            # "stickier under throttle" offset
                                            # after the base moved 2 -> 3
        'D1_STOP_THRESHOLD': 3,
        'MIN_BLOCKING_DURATION_BASE': 5.0,  # longer default block hold
        'MIN_BLOCKING_DURATION_FLOOR_OCR': 2.5,
        'MIN_BLOCKING_DURATION_FLOOR_BOTH': 2.5,
        'MIN_BLOCKING_DURATION_FLOOR_D1': 1.5,
    }

    def __init__(self, config: MinusConfig = None):
        if config is None:
            config = MinusConfig()
        self.config = config
        self.device = config.device
        self.ustreamer_process = None
        self.frame_capture = None
        self.running = False
        self._stop_requested = False   # SIGTERM/SIGINT seen (see _install_shutdown_handlers)
        self.blocking_active = False
        self._hdmi_recovery_in_progress = False  # Prevent main loop interference during HDMI recovery
        self._hdmi_signal_lost = False  # Pause detection workers when HDMI signal is lost
        # False until run() finishes starting up. The health monitor uses it to
        # tell "ustreamer not started yet" apart from "no HDMI signal".
        self._startup_complete = False

        # ML processing
        self.ocr = None
        self.d1 = None
        self.ad_blocker = None
        self.audio = None
        self.health_monitor = None
        self.ml_thread = None
        self.d1_thread = None

        # Display state
        self.display_connected = False
        self.display_error = None
        self._display_retry_thread = None
        self._display_retry_interval = 7  # seconds between retry attempts
        # While HDMI-TX is absent the retry loop polls cheap sysfs at the
        # interval above but only emits an INFO line this often, so a TV
        # left off overnight doesn't bury the journal (was ~12,300 lines/day).
        self._DISPLAY_RETRY_NOTICE_INTERVAL = 300.0  # 5 min
        self._display_retry_last_notice = 0.0
        self._display_retry_started = 0.0

        # d1 degradation state
        self.d1_disabled = False
        self.d1_consecutive_timeouts = 0
        self.d1_max_timeouts = 5  # Disable d1 after this many consecutive timeouts

        # OCR detection state (PRIMARY - high trust)
        self.ocr_ad_detected = False
        self.ocr_ad_detection_count = 0
        self.ocr_no_ad_count = 0
        # Consecutive OCR cycles that produced no result at all (hard timeout
        # + worker kill, or worker error). Distinct from ocr_no_ad_count,
        # which counts frames OCR actually READ and found no ad in. See the
        # anti-waffle block in the OCR loop.
        self.ocr_failure_streak = 0
        # Consecutive OCR no-result cycles after which OCR is treated as having
        # no opinion, letting d1 end an OCR-source block. Env-tunable.
        self.OCR_DEGRADED_STREAK = int(os.environ.get('MINUS_OCR_DEGRADED_STREAK', '3'))
        self.last_ocr_ad_time = 0

        # d1 detection state (SECONDARY - contextual trust)
        self.d1_ad_detected = False
        self.d1_frame_count = 0
        self.d1_consecutive_ad_count = 0
        self.d1_no_ad_count = 0

        # d1 false-positive feedback loop.
        # When the user pauses during a d1-only block (blocking_source ==
        # "d1"), that's an explicit signal that d1 misclassified the
        # frame — they're saying "this is not actually an ad". Two
        # responses: (1) save d1-triggering frame to screenshots/
        # non_ads/ as training data so a future retrain has the example;
        # (2) put d1 contribution to blocking on a 5-min cooldown so the
        # same misclassified content doesn't immediately re-trigger if
        # the user resumes early. Only applies when blocking_source is
        # exactly "d1" — if OCR also confirmed (source "both"), the
        # block wasn't a d1-alone misclassification and we use the
        # existing pause behaviour. OCR-only blocks (source "ocr") are
        # also unaffected.
        self.d1_paused_until = 0.0
        self.D1_FALSE_POSITIVE_COOLDOWN = 300.0  # 5 minutes
        # The frame that most-recently caused a d1 AD verdict. Updated
        # in d1 dispatch loop every time `detect_ad` returns True,
        # cleared when a block ends. This is the frame we save as non_ad
        # when the user signals misclassification.
        self.last_d1_ad_frame = None
        self.last_d1_ad_frame_time = 0.0

        # d1 stability system - sliding window approach to prevent waffling
        # d1-omni-600M at 320x320: 98.6 % on the 800-image holdout, clean
        # video p_ad ~0.001-0.01, confident ads ~0.97-0.99. Validated live on
        # minus (2026-11-28, autonomous mode: no stuck blocks, no mid-show
        # d1-only phantoms).
        # At min_dec=3 / 0.70+0.10 hysteresis = 0.80 effective, a phantom
        # needs 3 consecutive non-ad frames called ads (~1e-6 per window at
        # ~1 % per-frame FP). Roll back to 5 / 0.80 if mid-show d1-only false
        # triggers appear.
        self.d1_decision_history = []      # List of (timestamp, is_ad) tuples
        self.d1_history_window = 8.0       # Look at last 8 seconds of decisions (sim sweeps)
        self.d1_min_decisions = 3          # Need 3 decisions to act solo (see comment block above)
        self.d1_start_agreement = 0.70     # 70% ad agreement to START blocking solo (+0.10 hysteresis → 0.80 effective, see comment block above; OCR-corroborated uses immediate shortcut at ~line 2778)
        self.d1_stop_agreement = 0.75      # Need 75% no-ad agreement to STOP blocking
        self.d1_hysteresis_boost = 0.10    # Extra agreement needed to change current state
        self.d1_start_threshold_cap = 0.95 # Cap on effective start threshold so hysteresis can't push it beyond what real-world noise allows

        # State change rate limiting
        self.d1_last_state_change = 0      # When d1 state last changed
        self.d1_min_state_duration = 8.0   # Min seconds before allowing state change
        self.d1_cooldown_active = False    # Currently in cooldown period

        # Legacy counters (still used for some logic)
        self.d1_waffle_count = 0           # How many recent flip-flops (used for logging)
        self.d1_last_state = None          # Last d1 state ('ad' or 'no-ad')
        self.d1_state_change_time = 0      # When state last changed

        # Home screen detection - suppress ad detection on streaming app interfaces
        # When OCR detects these keywords, both OCR and d1 ad detection is suppressed
        # (e.g., "Sponsored" rows on Fire TV home are promotional but not video ads)
        self.home_screen_keywords = {
            'home', 'disney+', 'netflix', 'youtube', 'hulu', 'prime video',
            'amazon', 'settings', 'search', 'library', 'watchlist', 'my stuff',
            'continue watching', 'recommended', 'trending', 'popular', 'new releases',
            'categories', 'genres', 'apps', 'channels', 'live tv',
            # Fire TV specific
            'surprise me', 'see more', 'for you',
            'recently added', 'top picks', 'movies', 'tv shows'
        }

        # Video player interface keywords - suppress d1 false positives on video UIs
        # d1 often thinks video player interfaces are ads
        self.video_interface_keywords = {
            # Video player controls/info
            'subscribe', 'subscribed', 'description', 'comments',
            'views', 'likes', 'share', 'save', 'download',
            # Time indicators (e.g., "3 years ago", "5 months ago")
            'ago', 'year', 'month', 'week', 'day', 'hour',
            # Music/video platforms
            'colors', 'vevo', 'official', 'music video', 'lyric',
            # Channel indicators
            'channel', 'playlist', 'queue', 'autoplay',
            # YouTube specific
            'show more', 'show less', 'read more',
        }

        self.last_ocr_texts = []            # Last OCR detected texts
        # Periodic non-ad screenshot sampler: capture the current frame as
        # training data every NONAD_SAMPLE_INTERVAL seconds while content
        # is playing normally (no block active, no static-screen freeze, no
        # ad keywords matched). Builds a steady stream of non-ad examples
        # for future d1 retraining beyond the user-pause feedback path.
        self._last_nonad_sample_time = 0.0
        self.NONAD_SAMPLE_INTERVAL = float(
            os.environ.get('MINUS_NONAD_SAMPLE_INTERVAL', '90'))
        # Most recent OCR matched keywords (list of (keyword, snippet) tuples).
        # Picked up by ad_blocker.show() to render a "(Ad) 0:30 left" hint in
        # the top-right of the blocking overlay when debug mode is on.
        self.last_matched_keywords = []
        # Ads carry their own duration ("Ad 0:15", "Skip in 5"). OCR reads it
        # every frame and the engine used to discard it, keeping only the
        # boolean "a keyword matched". It is the strongest evidence available
        # about whether the ad is still running, and about when it ends.
        from ad_countdown import AdCountdownTracker
        self.ad_countdown = AdCountdownTracker()
        self.AD_COUNTDOWN_ENABLED = os.environ.get('MINUS_AD_COUNTDOWN_DISABLE', '0') != '1'
        # Slack on the far end of the clock. Ad timers round down and the last
        # frame often lingers, so do not declare the ad over the instant the
        # clock hits zero.
        self.AD_COUNTDOWN_GRACE_S = float(os.environ.get('MINUS_AD_COUNTDOWN_GRACE', '2.0'))
        # Observability. Without these the only way to tell whether the clock
        # is doing anything is to infer it from block timings, which is
        # exactly the kind of guessing this feature exists to replace.
        self.ad_clock_stats = {
            'parsed': 0,        # frames any countdown signal was read from
            # Split out because 'parsed' alone hid the thing that mattered:
            # overnight it read 499 while only 6 of those were a real digit,
            # the rest being the flat SKIP_LABEL_ASSUMED_S guess.
            'real_digit': 0,    # ...of those, an actual number off the screen
            'assumed': 0,       # ...of those, the digit-less label fallback
            'holds': 0,         # stops vetoed because time remained
            'early_release': 0, # stops allowed early because it expired
            'pause_override': 0,  # holds abandoned because playback paused
            'last_value': None,
        }
        self._ad_clock_log_last = 0.0
        self.home_screen_detected = False   # True if home screen keywords found
        self.home_screen_detect_time = 0    # When home screen was last detected
        self.video_interface_detected = False  # True if video player interface detected
        self.video_interface_detect_time = 0   # When video interface was last detected

        # HDMI-IN audio_present cache (v4l2-ctl subprocess is expensive)
        self._hdmi_audio_present_cache = None
        self._hdmi_audio_present_cache_time = 0.0

        # Combined ad detection state
        self.ad_detected = False
        self.frame_count = 0
        self.blocking_start_time = 0
        self.blocking_source = None
        # Whether ASR has confirmed (marketing language heard) for the active
        # block. Kept SEPARATE from blocking_source (which stays the base
        # ocr/d1/both for all stop-logic checks) and only decorates the
        # DISPLAY label → ocr+asr / both+asr / d1+asr. Set at start from the
        # ASR verdict and upgraded mid-block when ASR later confirms (ASR
        # usually confirms a few seconds after an instant OCR block fires).
        self.blocking_asr_confirmed = False

        # Weighted detection parameters
        self.OCR_TRUST_WINDOW = 5.0
        self.D1_ALONE_THRESHOLD = self.config.d1_alone_threshold
        # MIN_BLOCKING_DURATION has a falloff. Each consecutive ad (second ad
        # that starts shortly after the previous one ended) shortens the
        # minimum block duration: 3.0 -> 2.5 -> 2.0 -> 1.5 -> 1.0 s.
        # Floor is 1.0s for OCR-only, 1.5s when OCR+d1 both agree (the extra
        # stagger lets d1's slower cycle catch up before we unblock). Counter
        # resets after MIN_DURATION_RESET_GAP seconds without any block.
        self.MIN_BLOCKING_DURATION_BASE = 3.0
        self.MIN_BLOCKING_DURATION_STEP = 0.5
        self.MIN_BLOCKING_DURATION_FLOOR_OCR = 1.0
        self.MIN_BLOCKING_DURATION_FLOOR_BOTH = 1.5
        # d1-only blocks get a very low minimum hold: the hardened
        # d1-only trigger above makes a false solo block rare, and when
        # one does slip through (e.g. mid-show) it should clear the
        # instant d1 flips to no-ad (gated only by D1_STOP_THRESHOLD,
        # ~1-2s) rather than being artificially held the 3.0s base.
        # OCR/both keep their anti-flicker floors (real ads with UI text).
        self.MIN_BLOCKING_DURATION_FLOOR_D1 = 0.5
        self.MIN_DURATION_RESET_GAP = 30.0  # seconds
        self.consecutive_ad_count = 0  # 0 = first ad, 1 = second, ...
        # Consecutive no-ad OCR cycles before an OCR-triggered block clears.
        #
        # Was 2, which assumed "consecutive misses during a real ad are
        # extremely rare". Production logs disproved that: measured over 24h
        # (101 ad breaks, 2309 OCR frames inside them, sampled from the RAW
        # keyword stream so block boundaries don't censor long runs), OCR
        # misses the ad keyword on 12.4% of frames while the ad is still on
        # screen, and the run-length distribution is
        #     1 miss: 15   2 misses: 118   3: 4   4: 6   5+: 0
        # Runs of exactly 2 dominate — exactly what threshold=2 trips on.
        # Result: 58.8% of blocks re-blocked within 5s, median block duration
        # 4.5s, and 300 mute/unmute cycles overnight (audio blipping through
        # the gaps, overlay flickering mid-ad-break).
        #
        # 3 is the knee of the curve. Driving the real DecisionEngine with
        # that measured distribution (tests/harness_ocr_stop_ab.py):
        #     threshold=2 -> 5.26 flaps/break, 100% of breaks flap
        #     threshold=3 -> 0.44 flaps/break  (-91.6%)
        #     threshold=4 -> 0.24              (-95.5%)
        #     threshold=5 -> 0                 (-100%)
        # and on the real video rig (block_latency_harness round1, 9/9 clean
        # both ways) recovery goes 1.06s -> 1.62s mean (max 1.86s), detect
        # unchanged at ~0.55s. 4 and 5 push recovery to 2.9s/3.8s, past the
        # documented 1.5-2.0s ceiling, so 3 buys ~92% of the fix for ~0.6s.
        self.OCR_STOP_THRESHOLD = 3
        # Adaptive anti-flap escalation.
        #
        # OCR_STOP_THRESHOLD counts FRAMES, but the thing it is resisting -- the
        # ad's keyword dropping out of the OCR text -- happens in SECONDS. When
        # the capture fix doubled detection cadence (2.0s -> 1.0s per frame) it
        # therefore halved this threshold's real tolerance, from 3x2.0=6s of
        # dropout down to 3x1.0=3s, without anyone changing the number. Measured
        # consequence: flap rate went 4.2% -> 66% between two nights on the same
        # threshold.
        #
        # Measured dropout runs inside 27 real ad episodes: lengths 1,2,3,4,5
        # occurred 7, 9, 23, 14, 2 times. Runs of exactly 3 are the MODE, so a
        # threshold of 3 sits precisely on the peak of the distribution. Raising
        # it outright to 6 (where exposure is 0) would hand back the whole
        # recovery win -- p50 3.0s becomes 6.0s -- on every ad, including the
        # well-behaved majority.
        #
        # So escalate only where flapping is actually observed: a re-block
        # within FLAP_REBLOCK_WINDOW_S of a stop is proof the stop was
        # premature, so each one raises the bar for the next stop in the same
        # episode. A clean ad keeps the fast 3-frame stop; a flappy one
        # ratchets to 6, where the measured exposure is zero.
        # The real fix for the frames-vs-seconds mismatch: a wall-clock floor
        # on how long the keyword must have been gone. 5.0s is the measured
        # knee -- dropout runs of 5+ frames occurred twice in 27 episodes and
        # 6+ never. Being in SECONDS, it keeps its meaning when cadence moves
        # (thermal throttling, load, a future capture change), which the frame
        # counter did not: that is exactly how a 2x cadence change silently
        # halved flap resistance and took the flap rate from 4.2% to 66%.
        self.OCR_STOP_MIN_SECONDS = float(
            os.environ.get('MINUS_OCR_STOP_MIN_SECONDS', '5.0'))
        # Ceiling for the escalating version of the floor below. Anti-flap
        # escalation used to raise only the FRAME count, but the frames were
        # never the binding constraint -- measured live, flapping blocks ended
        # at 5.1-5.7s "stopped by OCR", i.e. exactly ON the wall-clock floor,
        # with the ad text returning 1-2s later. The floor is what needs to
        # stretch on a flappy ad, and only on a flappy ad.
        self.OCR_STOP_MAX_SECONDS = float(
            os.environ.get('MINUS_OCR_STOP_MAX_SECONDS', '9.0'))
        self.FLAP_REBLOCK_WINDOW_S = float(
            os.environ.get('MINUS_FLAP_REBLOCK_WINDOW', '5.0'))
        self.OCR_STOP_THRESHOLD_MAX = int(
            os.environ.get('MINUS_OCR_STOP_THRESHOLD_MAX', '6'))
        self.flap_escalation = 0
        self.D1_STOP_THRESHOLD = 2

        # ── Thermal-degraded mode (src/thermal.py) ────────────────────────
        # See class-level THERMAL_DEGRADED_PARAMS. Degraded mode also caps
        # the display at a stable 30fps via ad_blocker.set_thermal_fps_cap;
        # everything is restored when the SoC has genuinely cooled
        # (hysteresis in ThermalGovernor).
        self.thermal_degraded = False
        self._thermal_saved_params = None
        # Capture-rate cap under thermal throttle. The display frame gate only
        # drops frames AFTER souphttpsrc/jpegparse — the CPU-bound half — so a
        # throttled box kept receiving and parsing 60fps of 4K MJPEG while
        # showing 30. It couldn't keep up: ~5 MB of unread frames sat in the
        # socket (+~2.7 MB in ustreamer's send buffer), i.e. the picture ran a
        # content-dependent fraction of a second late while audio stayed at its
        # fixed ~0.5 s — the slow A/V drift owners reported (2026-10-15, 85°C).
        # In degraded mode ustreamer itself is restarted with --desired-fps so
        # it ENCODES and sends only what will be shown (less VPU + CPU work,
        # nothing to back up); full rate comes back when the box cools.
        # 0 disables (old behaviour: display gate only).
        self.THERMAL_CAPTURE_FPS = int(os.environ.get('MINUS_THERMAL_CAPTURE_FPS', '30'))
        self.CAPTURE_FPS_SWITCH_MIN_S = float(os.environ.get('MINUS_CAPTURE_FPS_SWITCH_MIN_S', '600'))
        # Going back UP to the source rate waits until the box has been out of
        # degraded mode this long: at 30fps a box often cools below the exit
        # threshold within minutes, and restoring 60fps right away would just
        # heat it back up (a picture blip every cycle).
        self.CAPTURE_FPS_RESTORE_AFTER_S = float(os.environ.get('MINUS_CAPTURE_FPS_RESTORE_AFTER_S', '1800'))
        self._thermal_normal_since = 0.0
        self._capture_fps_cap = 0          # what the running ustreamer was started with (0 = source rate)
        self._encode_scale_running = 'passthrough'   # --encode-scale of the running ustreamer
        self._capture_fps_switch_at = 0.0
        self._capture_fps_lock = threading.Lock()
        self.thermal_monitor = None

        # OCR transience guard. OCR is normally fast-fire (1 frame → block
        # starts). But a single-frame OCR misread — a movie billboard with
        # "SKIP" visible briefly, a sign held by an actor reading
        # "Sponsored", a caption containing an ad-keyword word — should
        # NOT trigger blocking. Real ad UIs keep the keyword visible
        # continuously, so requiring 2 consecutive OCR-matched frames
        # before firing the first block rejects single-frame artifacts
        # at a ~500-1000ms latency cost on legitimate ads (OCR cadence
        # ~500ms/frame). Triangulation override: if d1-ad-detected OR
        # ASR-confirms in the same window, fast-fire on 1 frame —
        # all three signals agreeing makes the artifact case
        # vanishingly rare. env-overridable.
        self.OCR_TRANSIENCE_MIN_FRAMES = int(
            os.environ.get('MINUS_OCR_TRANSIENCE_MIN_FRAMES', '2'))

        # OCR triangulation veto. OCR is normally authoritative for
        # stopping its own block, but when both d1 and ASR have firmly
        # disagreed for several seconds, OCR is probably misreading a
        # TV-show artifact (sign in a scene, news-ticker text, captions
        # mentioning brands). Force-stop the block in that case. Gated
        # on minimum block duration so the system has time to gather
        # d1+ASR evidence before vetoing.
        self.OCR_TRIANGULATION_MIN_BLOCK_S = float(
            os.environ.get('MINUS_OCR_TRIANGULATION_MIN_BLOCK_S', '4.0'))
        # d1 "clearly says no-ad" threshold (sliding-window no_ad_ratio).
        # Higher than the start threshold (0.70) — we want HIGH confidence
        # before overriding OCR.
        self.OCR_TRIANGULATION_D1_NOAD_RATIO = float(
            os.environ.get('MINUS_OCR_TRIANGULATION_D1_NOAD_RATIO', '0.80'))
        # Sustained OCR overpowers the triangulation veto. If OCR has been
        # matching an ad keyword for ≥OCR_TRUSTED_DWELL_FRAMES consecutive
        # cycles, that's a STRONG indicator it really IS an ad — the ad UI
        # has been visible continuously for ~1.5s+ at OCR's ~500ms cadence.
        # In that case d1 saying no-ad (transient frame-classification
        # noise) and ASR saying veto (a quiet moment in the ad copy) are
        # NOT enough to override OCR. Prevents the veto from killing a
        # legitimate "Skip in 15" ad block when d1/ASR briefly disagree.
        self.OCR_TRUSTED_DWELL_FRAMES = int(
            os.environ.get('MINUS_OCR_TRUSTED_DWELL_FRAMES', '3'))
        # Transition-frame hold bridges a BRIEF black/solid screen between
        # two ads in a real break so the overlay doesn't flicker. But a
        # dark/low-detail lofi music video reads as "uniform" forever, so
        # an uncapped hold freezes ocr_no_ad_count / d1_no_ad_count and a
        # block never recovers (observed: a 46.9s d1 block held ~10s on
        # "WYS | Comforting You" after the ad ended). Real inter-ad gaps
        # are ≤~2s; cap the continuous hold so benign uniform content
        # can't defeat the no-ad stop. env-overridable.
        self.TRANSITION_HOLD_MAX_SECONDS = float(
            os.environ.get('MINUS_TRANSITION_HOLD_MAX', '3'))
        self.transition_hold_start = 0.0
        # Hard ceiling on one continuous block (any source). Legit ad
        # breaks — even multi-ad streaming pods — are well under this;
        # anything longer is a static weak-keyword false positive (see the
        # [SAFEGUARD] force-stop in _update_blocking_state). env-overridable.
        self.MAX_BLOCKING_DURATION = float(
            os.environ.get('MINUS_MAX_BLOCKING_DURATION', '150'))
        # Set when the MAX safeguard fires; suppresses re-blocking the
        # SAME frozen frame (stuck upstream stream) until the OCR text
        # meaningfully changes. Prevents the 150s→150s churn on a frozen
        # ad frame. (_safeguard_freeze_text = the frozen frame's OCR text.)
        self._safeguard_freeze_active = False
        self._safeguard_freeze_text = ''
        # EARLY frozen-stream detection. The MAX cap bounds a frozen
        # upstream stream to a single ~150s hold (no churn — the freeze
        # guard handles that), but a 150s hold still violates the
        # zero-multi-minute-holds goal and recurs (~daily). Signature is
        # unambiguous: OCR text byte-identical for tens of seconds WHILE
        # blocking, incl. a stuck "Skip in N" countdown. A real skippable
        # ad's countdown decrements every ≤3s, so its OCR text never
        # stays identical this long; real bumpers end well before 30s.
        # When OCR text is unchanged for FROZEN_EARLY_SECONDS while a
        # block is active, fire the SAME proven force-stop+freeze path as
        # the 150s cap — just earlier. Reuses _norm_alnum/difflib and the
        # validated _safeguard_freeze_* mechanism (only the trigger time
        # is new). env-overridable.
        self.FROZEN_EARLY_SECONDS = float(
            os.environ.get('MINUS_FROZEN_EARLY_SECONDS', '30'))
        self._ocr_text_stable_since = 0.0   # when OCR text last changed
        self._ocr_text_stable_norm = ''     # normalised text at that time
        self._ocr_text_frozen_for = 0.0     # seconds OCR text unchanged
        self.SKIP_DELAY_SECONDS = 4.5  # Wait 4s after ad starts before attempting skip (skip buttons rarely appear sooner)

        self._state_lock = threading.Lock()

        # Scene change detection
        self.prev_frame = None
        self.prev_frame_had_ad = False
        self.scene_skip_count = 0
        self.scene_change_threshold = self.config.scene_change_threshold
        self.max_scene_skip = 30  # Force OCR after this many consecutive skips
        # A frame with ad text normally forces the next OCR read even if the
        # picture is unchanged (so a block can start). But an ad left paused
        # with no block on (silent, so nothing may block it) was re-read
        # twice a second for 27 min, with d1 too: 6,000 log lines and the
        # SoC at 77 C, an hour before the box's first thermal cut (minus
        # 2026-12-21 00:55-01:22). After this many unchanged silent ad
        # frames, skip like any other unchanged frame; the force-run caps
        # still re-read it every so often, and any change or sound resumes.
        self.UNCHANGED_AD_FRAMES_BEFORE_SKIP = 6
        self.unchanged_ad_frames = 0
        self.d1_unchanged_ad_frames = 0

        # ── Idle capture backoff (frozen/paused screen) ───────────────────
        # The scene-change skip avoids OCR/d1 *inference* but NOT the
        # capture that precedes it: both loops call frame_capture.capture()
        # (4K JPEG over HTTP + cv2.imdecode + resize) every iteration and,
        # on a skip, slept only 0.1s (OCR) / 0.5s (d1) before capturing
        # again. On a genuinely paused screen that is a ~10Hz loop of 4K
        # JPEG decodes doing no useful work — measured as the dominant idle
        # cost while a user had the video paused for 15 min and the SoC sat
        # at 85C throttling.
        #
        # Once the screen has been unchanged for IDLE_BACKOFF_AFTER
        # consecutive cycles, grow the inter-capture sleep geometrically up
        # to IDLE_BACKOFF_MAX_S. ANY scene change resets it instantly, so
        # this only ever costs latency on the transition *out* of a freeze:
        # worst case an ad appearing on a frozen screen is noticed
        # IDLE_BACKOFF_MAX_S later than before. The existing force-run caps
        # (max_scene_skip / d1_max_scene_skip) are unchanged and still
        # catch an ad that appears without a scene change.
        self.IDLE_BACKOFF_AFTER = int(os.environ.get('MINUS_IDLE_BACKOFF_AFTER', '8'))
        self.IDLE_BACKOFF_MAX_S = float(os.environ.get('MINUS_IDLE_BACKOFF_MAX', '1.5'))

        # Static screen suppression - disable blocking for still ads
        # (e.g., paused video with ad, YouTube landing page with sponsored content)
        self.STATIC_TIME_THRESHOLD = 2.5  # Seconds of static screen to trigger suppression
        self.STATIC_OCR_THRESHOLD = 4     # OCR iterations without scene change
        self.DYNAMIC_COOLDOWN = self.config.dynamic_cooldown
        self.static_since_time = 0        # When screen became static (0 = not static)
        self.static_ocr_count = 0         # OCR iterations without scene change
        self.static_blocking_suppressed = False  # Currently suppressing due to static
        self.screen_became_dynamic_time = 0      # When screen went from static to dynamic
        # Set when the screen resumes after a static period while a block is
        # active. That block was judged on the paused frame, so the next
        # _update_blocking_state ends it instead of holding it on new content.
        self._static_resume_release = False
        self._skip_release = False   # set by the skip thread; the next tick ends the block
        self._skip_retry_used = False  # one retry per block when a skip press misses
        self._skip_resume_sent = False  # one play/pause per block to undo a press that paused the ad
        self.last_ocr_texts_time = 0.0

        # Strong-ad-signal override for static suppression. Some video ads
        # (Michelob "Skip MI 15", graphic banner ads, etc.) have so little
        # motion that the static detector triggers within 2.5s and the block
        # never gets to run. We can't lower the static threshold without
        # re-introducing pause-on-home-screen false positives. Instead, when
        # OCR matches keywords that ONLY appear in active video-ad UIs
        # (Skip Ad / Skip in / Ad N of M / Ad countdown / Ad with timestamp /
        # Visit advertiser), we treat the screen as "definitely a real ad"
        # and skip the suppressor entirely for STRONG_AD_HOLD_SECONDS.
        # Bare "Sponsored" / "Learn more" / "Shop now" remain weak signals —
        # those CAN appear on home screens / paused-on-ad tiles, so they
        # don't override suppression.
        self.STRONG_AD_KEYWORD_NAMES = frozenset({
            'skip ad', 'skip ads', 'skip in',
            'skip ad (fuzzy)', 'skip ad (fuzzy-spad)', 'skip ad (fuzzy-foad)',
            'video will play after ad',
            'visit advertiser', 'visitadvertiser',
            # YouTube TV ad button; ad-only (see ocr.py AD_KEYWORDS_EXACT).
            # Being here also makes it DEFINITIVE: blocks on the first frame
            # instead of waiting a second frame as bare 'sponsored' does.
            'send to phone',
            'ad X of Y', 'ad countdown',
            'ad with timestamp', 'ad with timestamp (cross-element)',
            # 'sponsored' promoted to STRONG per product decision (2026-05):
            # it should decisively trigger ad blocking. NOTE: this overrides
            # static-screen suppression, so a STATIC "Sponsored" promo/tile
            # (not on a detected home screen) can now block and hold until a
            # cap fires — bounded by FROZEN_EARLY_SECONDS (30s, frozen text)
            # and MAX_BLOCKING_DURATION (150s). This re-opens (in a bounded
            # form) the static-promo false-hold class that the weak-keyword
            # layer originally guarded; home-screen detection still suppresses
            # home/browse tiles. Revert by moving 'sponsored' back to WEAK.
            # 'sponsored (fuzzy)' carries the same strength — it is the same
            # signal read through an OCR misread ("Sponoed" on a live Netflix
            # static ad card, Aug 2026), and without STRONG status the static
            # suppressor keeps the card unblocked.
            'sponsored', 'sponsored (fuzzy)',
        })
        self.STRONG_AD_HOLD_SECONDS = 5.0
        self.last_strong_ad_time = 0.0
        # Last OCR read of the ad player's own controls (AD_PLAYER_UI_KEYWORD_NAMES).
        self.last_ad_player_ui_time = 0.0
        # WEAK keywords legitimately appear on static home / promo /
        # masthead screens (YouTube "Sponsored · Learn more / Shop now"
        # tiles), NOT exclusively in active video-ad UIs. If the matched
        # set is ENTIRELY weak and no STRONG keyword was seen within
        # STRONG_AD_HOLD_SECONDS, the frame is suppressed (routed to
        # no-ad accounting so a block decays and cannot start/sustain).
        # Real video ads always also surface a strong keyword (skip in /
        # countdown / visit advertiser) within that window, and d1
        # independently catches genuine ad video, so OCR can stay strict.
        # Generalised from the original bare-'sponsored'-only check after
        # a 150s d1+OCR hold on a static "Learn more · Sponsored" promo
        # (the pair evaded the sponsored-only test). Names must match what
        # OCRProcess.check_ad_keywords emits.
        self.WEAK_AD_KEYWORD_NAMES = frozenset({
            # 'sponsored' moved to STRONG_AD_KEYWORD_NAMES (see above).
            'learn more', 'shop now', 'buy now',
            'shop now (fuzzy)', 'shop now (fuzzy-shan)',
            # A call to action that shows up inside videos too (NPR's "Sign
            # up today" banner). In 14 days to 2026-12-17 it alone started 12
            # blocks: all 7-10 s, none ever confirmed by d1.
            'sign up',
        })
        # DEFINITIVE ad-UI keywords: the subset of STRONG that ONLY ever
        # appears inside an active video-ad overlay and is therefore
        # implausible as a single-frame OCR misread of show content. These
        # BYPASS the 2-frame transience guard and fire blocking on the FIRST
        # matched frame (saves ~one OCR cycle, ~0.8-1.5s, off detect latency —
        # the dominant ad-break activation tax). 'sponsored' is deliberately
        # EXCLUDED: it legitimately appears on home/promo tiles and as
        # show-content text, so it keeps the dwell. The transience guard's
        # cited artifact cases ("SKIP" on a billboard, "Sponsored" on a tile,
        # "BUY" in a caption) do NOT match any name below, so single-frame
        # fast-fire here reintroduces none of the FP risk the guard prevents.
        self.DEFINITIVE_AD_KEYWORD_NAMES = (
            self.STRONG_AD_KEYWORD_NAMES
            - frozenset({'sponsored', 'sponsored (fuzzy)'}))

        # The video-ad player's own controls. No home screen shows them, so a
        # frame with one is not a home screen, whatever else it says. Ads for
        # streaming services name the service and its site ("Hulu on
        # Disney+", "disneyplus.com", "2026 - Year in Search ... youtube.com"),
        # which matched two home-screen words and dropped 234 ad frames in
        # 14 days on minus (Dec 2026). Fuzzy skip matches and "Ad N" are left
        # out: they have false hits of their own.
        self.AD_PLAYER_UI_KEYWORD_NAMES = frozenset({
            'skip in', 'skip ad', 'skip ads', 'send to phone',
            'visit advertiser', 'visitadvertiser',
            'video will play after ad', 'ad X of Y',
        })

        self.d1_prev_frame = None
        self.d1_prev_frame_had_ad = False
        self.d1_scene_skip_count = 0
        self.d1_max_scene_skip = 10  # Force d1 after this many consecutive skips

        # Screenshot manager (organizes into ads/, non_ads/, d1_spastic/, static/ subdirs)
        self.screenshot_manager = ScreenshotManager(
            base_dir=Path(config.screenshot_dir),
            max_screenshots=config.max_screenshots
        )

        # Web UI state
        self.webui = None
        self.start_time = time.time()
        self.blocking_paused_until = 0  # Timestamp when pause expires
        # HDMI reconnect grace period: when the TV reconnects, blocking is
        # suppressed for HDMI_RECONNECT_GRACE_SECONDS so the user can grab the
        # remote and navigate without an overlay jumping in. The health monitor
        # sets hdmi_reconnect_time on reconnect; we compare against it each
        # cycle instead of persisting a "paused_until" to keep the two
        # suppression mechanisms independent.
        self.HDMI_RECONNECT_GRACE_SECONDS = 90.0
        self.hdmi_reconnect_time = 0.0
        # Ad's own countdown (seconds remaining) extracted from OCR, plus the
        # wall-clock time of the last update so the overlay can decay the bar
        # smoothly between OCR samples.
        self.ad_seconds_remaining = None
        self.ad_seconds_remaining_at = 0.0
        from collections import deque
        self.detection_history = deque(maxlen=50)  # Recent detections for web UI

        # System settings (loaded from ~/.minus_system_settings.json)
        self._system_settings = self._load_system_settings()

        # Anonymous ad-snapshot contribution — opt-in, default OFF. While off
        # it queues and sends nothing (see src/contribute.py, docs/PRIVACY.md).
        self.contributor = None
        self._contrib_last_block = (None, 0.0)   # (block id, end time) of the last finished block
        try:
            from contribute import SnapshotContributor
            self.contributor = SnapshotContributor(
                enabled=bool(self._system_settings.get('contribute_snapshots', False)))
        except Exception as e:
            logger.warning(f"[Contribute] unavailable: {e}")
        # Reconcile apt's unattended-upgrades config with the persisted
        # setting (idempotent; root-only, no-op when not root or not installed).
        try:
            self._apply_unattended_upgrades_setting()
        except Exception as e:
            logger.warning(f"[Upgrades] startup reconcile failed: {e}")

        # Remote control state
        self.fire_tv_setup = None
        self.fire_tv_controller = None
        self.roku_controller = None
        self._fire_tv_setup_thread = None

        # Night mode - automatic overnight YouTube playback for training data
        self.autonomous_mode = AutonomousMode()
        # Stand down the moment the TV is actually being watched.
        self.autonomous_mode.set_display_in_use_predicate(self._display_in_use)
        # ...and wake the source when it has powered its HDMI output down.
        self.autonomous_mode.set_signal_present_predicate(self._hdmi_signal_present)

        # IR transmitter (REI 8K HDMI switch). Constructor is hardware-free;
        # initialize() / first send() is what touches the PWM sysfs.
        self.ir_transmitter = IRTransmitter() if HAS_IR else None

        # Status LED strip (8× WS2812B on SPI0 MOSI). Constructor is hardware-
        # free; start() touches /dev/spidev0.0. If the user has the toggle
        # persisted to enabled, the thread is started near the end of __init__
        # so the "initializing" state shows until ad_blocker fires up.
        self.status_leds = (
            StatusLEDController() if HAS_STATUS_LEDS else None)
        if self.status_leds is not None:
            # Gate the strip on the HDMI-TX display being connected when
            # ``leds_require_display`` is set (default). State machine still
            # ticks normally — only the wire output is suppressed, so the
            # animation resumes seamlessly when the display comes back on.
            def _led_drive_predicate():
                if not self.leds_require_display:
                    return True
                return self.is_display_connected_live()
            self.status_leds.set_drive_predicate(_led_drive_predicate)

        # Skip opportunity state - CONSERVATIVE approach to avoid accidental pauses
        # Key principle: Only try to skip ONCE per ad. If it doesn't work, don't retry.
        self.auto_skip_enabled = True  # Enable auto-skip (fixed: now properly detects countdown)
        self.skip_available = False  # True when "Skip" button is ready (no countdown)
        self.skip_countdown = None   # Current countdown value (for tracking transitions)
        self.last_skip_countdown = None  # Previous countdown value (for detecting 1->0 transition)
        self.last_skip_text = None   # The detected skip text
        self.skip_attempted_this_ad = False  # Have we already tried to skip this ad?
        self.last_skip_attempt_time = 0  # When we last attempted a skip
        self.last_skip_success_time = 0  # When we last successfully skipped an ad
        self.SKIP_ATTEMPT_COOLDOWN = 10.0  # Don't try again for 10s after ANY attempt (prevents pause spam)
        # After a successful skip the skipped ad's end-card / transition
        # lingers briefly and still OCR-matches; during this window OCR ad
        # frames are routed to no-ad so the block decays and the
        # _unblock_after_skip reset isn't instantly undone.
        # 8s was TOO LONG: ad pods (skip ad 1 → ad 2 starts ~1-2s later)
        # are extremely common, and an 8s grace suppressed detection of
        # the NEXT ad for several seconds (observed: d1 flags ad 2 at
        # 100%/3 but AD BLOCKING STARTED withheld 2-3s by this grace).
        # 3s covers the typical skipped-ad end-card; the multi-minute
        # backstop the 8s was sized for is now redundant — the universal
        # MAX_BLOCKING_DURATION cap, weak-keyword suppression and the
        # transition-hold cap independently prevent long false holds.
        # env-overridable.
        self.SKIP_UNBLOCK_GRACE_SECONDS = float(
            os.environ.get('MINUS_SKIP_UNBLOCK_GRACE', '3'))

        # Accidental pause detection
        self.blocking_end_time = 0  # When blocking last ended
        self.PAUSE_DETECT_WINDOW = 1.5  # Window after skip to detect accidental pause
        self.accidental_pause_detected = False

        # Probe DRM output to auto-detect connector, plane, resolution, and audio device
        if config.drm_connector_id is None or config.drm_plane_id is None or config.output_width is None or config.audio_playback_device is None:
            logger.info("Probing DRM output for connected HDMI display...")
            drm_info = probe_drm_output()
            if drm_info['connector_id'] is not None:
                if config.drm_connector_id is None:
                    config.drm_connector_id = drm_info['connector_id']
                if config.drm_plane_id is None:
                    config.drm_plane_id = drm_info['plane_id']
                if config.output_width is None:
                    config.output_width = drm_info['width']
                if config.output_height is None:
                    config.output_height = drm_info['height']
                if config.audio_playback_device is None:
                    config.audio_playback_device = drm_info['audio_device']
                logger.info(f"DRM output: connector={config.drm_connector_id}, plane={config.drm_plane_id}, "
                           f"resolution={config.output_width}x{config.output_height}, "
                           f"audio={config.audio_playback_device}")
            else:
                # Fallback to defaults if no display detected
                logger.warning("No HDMI output detected, using defaults")
                config.drm_connector_id = config.drm_connector_id or 215
                config.drm_plane_id = config.drm_plane_id or 72
                config.output_width = config.output_width or 1920
                config.output_height = config.output_height or 1080
                config.audio_playback_device = config.audio_playback_device or 'hw:0,0'

        # Initialize OCR (with retry)
        self.ocr_disabled = False
        if config.no_ocr:
            logger.info("OCR disabled via --no-ocr flag")
            self.ocr_disabled = True
        elif HAS_OCR:
            det_model, rec_model, dict_path = self._find_model_paths()
            if det_model:
                # Use process-based OCR for hard timeout capability
                self.ocr = OCRProcess(hard_timeout=self.config.ocr_timeout)
                if self.ocr.start():
                    logger.info(f"OCR process started (hard {self.ocr.HARD_TIMEOUT:.1f}s "
                                f"timeout with keepalive)")
                else:
                    self.ocr = None
                    logger.error("OCR process failed to start - continuing without OCR")
            else:
                logger.warning("OCR model files not found - continuing without OCR")
        else:
            logger.warning("OCR module not available")
            self.ocr_disabled = True

        # Initialize ad blocker (manages display pipeline with input-selector)
        if HAS_ADBLOCKER:
            try:
                self.ad_blocker = AdBlocker(
                    connector_id=config.drm_connector_id,
                    plane_id=config.drm_plane_id,
                    minus_instance=self,
                    ustreamer_port=config.ustreamer_port,
                    output_width=config.output_width,
                    output_height=config.output_height
                )
                # Apply persisted greyscale-preview setting from disk
                if hasattr(self.ad_blocker, 'set_preview_grayscale'):
                    self.ad_blocker.set_preview_grayscale(self.greyscale_preview_enabled)
                # Apply persisted debug-overlay setting from disk
                if hasattr(self.ad_blocker, 'set_debug_overlay_enabled'):
                    self.ad_blocker.set_debug_overlay_enabled(self.debug_overlay_enabled)
                # Live status lines on the INITIALIZING screen.
                self.ad_blocker.status_lines_provider = self._boot_status_lines
                logger.info("AdBlocker initialized (instant input-selector switching)")
            except Exception as e:
                logger.exception(f"AdBlocker init failed: {e}")

        # Initialize d1
        if config.no_d1:
            logger.info("d1 disabled via --no-d1 flag")
        elif HAS_D1 and not d1_model_present():
            logger.info(f"d1 off: model files missing from {D1_MODEL_DIR}")
        elif HAS_D1:
            try:
                self.d1 = DeciderProcess()
                logger.info(f"d1 decider process initialized (hard {DeciderProcess.HARD_TIMEOUT:.0f}s timeout)")
            except Exception as e:
                logger.warning(f"d1 init failed: {e}")
                self.d1 = None

        # Initialize ASR (faster-whisper ad-content confirmation/veto) —
        # must be created BEFORE the audio passthrough so the tap can be
        # wired into the audio pipeline at construction time. The audio
        # tap is only created if faster-whisper is installed (otherwise
        # we leave the audio pipeline shape unchanged, no tee branch).
        self.asr_tap = None
        self.asr = None
        if HAS_ASR and is_asr_available():
            try:
                self.asr_tap = AudioASRTap()
                self.asr = ASRManager(self.asr_tap)
                # Honour the persisted on/off toggle. When off we still
                # construct the manager (so it can be re-enabled at
                # runtime via the web UI) but skip starting the worker.
                self.asr.enabled = bool(self._system_settings.get('asr_enabled', True))
                # ASRManager.get_status() exposes the engine + model name,
                # but it isn't ready yet at construction; read from the
                # manager attrs for the boot log line instead.
                logger.info(f"ASR initialized (faster-whisper "
                            f"{getattr(self.asr, 'model_label', self.asr._model_name)} + audio tap, "
                            f"enabled={self.asr.enabled})")
            except Exception as e:
                logger.warning(f"ASR init failed: {e} — running without ASR")
                self.asr_tap = None
                self.asr = None
        elif HAS_ASR:
            logger.info("ASR module loaded but faster-whisper not "
                        "available — running without ASR")

        # Frame cadence: film rate after live-rate video is a commercial
        # break (src/cadence.py). Polls ustreamer's /cadence once a second;
        # only with the setting `cadence_detection` (default off, see there).
        self.cadence = None
        if self._system_settings.get('cadence_detection', False):
            self.cadence = CadenceMonitor(port=config.ustreamer_port,
                                          on_change=self._on_cadence_change)
            self.cadence.start()

        # Initialize Audio passthrough
        if HAS_AUDIO:
            try:
                self.audio = AudioPassthrough(
                    capture_device=config.audio_capture_device,  # HDMI-RX audio (hw:4,0)
                    playback_device=config.audio_playback_device,  # HDMI-TX audio (auto-detected)
                    asr_tap=self.asr_tap  # Optional; None disables the tap branch entirely
                )
                # Keep the audio delay matched to the measured video latency
                # (av_sync.py), plus the owner's saved trim.
                self._init_av_sync()
                # Link audio to ad_blocker for mute control
                if self.ad_blocker:
                    self.ad_blocker.set_audio(self.audio)
                logger.info(f"Audio passthrough initialized ({config.audio_capture_device} -> {config.audio_playback_device})")
            except Exception as e:
                logger.warning(f"Audio init failed: {e}")
                self.audio = None

        # Initialize Health Monitor
        if HAS_HEALTH:
            try:
                self.health_monitor = HealthMonitor(self, check_interval=5.0)
                self.health_monitor.on_hdmi_lost(self._on_hdmi_lost)
                self.health_monitor.on_hdmi_restored(self._on_hdmi_restored)
                # even_without_display: ustreamer feeds OCR/d1/autonomous mode,
                # so a dead one must be restarted with the TV off too.
                self.health_monitor.on_ustreamer_stall(
                    lambda: self._restart_ustreamer(even_without_display=True))
                self.health_monitor.on_video_pipeline_stall(self._on_video_pipeline_stall)
                self.health_monitor.on_d1_failure(self._handle_d1_failure)
                self.health_monitor.on_memory_critical(self._handle_memory_critical)
                self.health_monitor.on_format_change(self._on_format_change)
                logger.info("Health monitor initialized")
            except Exception as e:
                logger.warning(f"Health monitor init failed: {e}")
                self.health_monitor = None

        # Initialize thermal monitor (adaptive degradation under throttle)
        if os.environ.get('MINUS_THERMAL_DISABLE', '0') != '1':
            try:
                from thermal import ThermalMonitor
                self.thermal_monitor = ThermalMonitor(on_change=self._on_thermal_change,
                                                      on_tick=self._maybe_switch_capture_fps)
                self.thermal_monitor.start()
                logger.info("Thermal monitor initialized")
            except Exception as e:
                logger.warning(f"Thermal monitor init failed: {e}")
                self.thermal_monitor = None

        # Initialize System Notification overlay (for d1 status, etc.)
        self.system_notification = None
        if HAS_OVERLAY:
            try:
                self.system_notification = SystemNotification(ustreamer_port=config.ustreamer_port)
                overlay_mod.set_debug_provider(lambda: self.debug_overlay_enabled)
                logger.info("System notification overlay initialized")
            except Exception as e:
                logger.warning(f"System notification init failed: {e}")
                self.system_notification = None

    def _find_model_paths(self):
        """Find the PaddleOCR models the OCR worker will load.

        This gates whether OCR starts at all, so it must ask exactly the
        question the worker asks. It used to run its own search -- a
        different folder list, and ppocrv3_* filenames only -- so a checkout
        carrying just the default v6 models reported "OCR model files not
        found" and ran with OCR disabled, while the worker would have loaded
        them fine. resolve_ocr_models() is now the single source of truth for
        both, and it honours MINUS_OCR_MODEL_VERSION the same way.
        """
        from config import resolve_ocr_models
        models = resolve_ocr_models()
        if not models:
            return None, None, None
        logger.info(f"Found OCR models ({models['version']}) at: {models['base_dir']}")
        return models['det'], models['rec'], models['dict']

    # ===== Health Recovery Methods =====

    def _any_hdmi_output_connected(self) -> bool:
        """True if any HDMI-TX output reads 'connected' in sysfs.

        Fast (no subprocess) — used to gate the expensive modetest probe in
        the display retry loop. Prefers the health monitor's implementation
        so there's one definition; falls back to reading sysfs directly when
        the health monitor isn't up. Fails OPEN (returns True) if sysfs is
        unreadable so a probing failure can never permanently block display
        recovery.
        """
        hm = getattr(self, 'health_monitor', None)
        if hm is not None and hasattr(hm, '_check_hdmi_output_connected'):
            try:
                return bool(hm._check_hdmi_output_connected())
            except Exception:
                pass
        try:
            paths = list(Path('/sys/class/drm').glob('card*-HDMI-A-*/status'))
            if not paths:
                return True  # unknown topology — don't block recovery
            for p in paths:
                if p.read_text().strip() == 'connected':
                    return True
            return False
        except Exception:
            return True

    def _on_thermal_change(self, degraded, snapshot):
        """Enter/exit thermal-degraded mode (called by ThermalMonitor).

        Degraded: swap in the stickier blocking parameters from
        THERMAL_DEGRADED_PARAMS and cap the display at a stable 30fps.
        Recovered: restore the exact original parameters and full frame rate.
        """
        try:
            self.thermal_degraded = degraded
            self._thermal_normal_since = 0.0 if degraded else time.time()
            if degraded:
                if self._thermal_saved_params is None:
                    self._thermal_saved_params = {
                        k: getattr(self, k) for k in self.THERMAL_DEGRADED_PARAMS}
                for k, v in self.THERMAL_DEGRADED_PARAMS.items():
                    setattr(self, k, v)
                logger.warning(
                    f"[Thermal] DEGRADED mode: display capped ~30fps, "
                    f"OCR_STOP={self.OCR_STOP_THRESHOLD} D1_STOP={self.D1_STOP_THRESHOLD} "
                    f"min_block_base={self.MIN_BLOCKING_DURATION_BASE}s "
                    f"(temp={snapshot.get('temp_c')}, throttled={snapshot.get('throttled')})")
            else:
                if self._thermal_saved_params is not None:
                    for k, v in self._thermal_saved_params.items():
                        setattr(self, k, v)
                    self._thermal_saved_params = None
                logger.warning(
                    f"[Thermal] NORMAL mode restored: full frame rate, "
                    f"OCR_STOP={self.OCR_STOP_THRESHOLD} D1_STOP={self.D1_STOP_THRESHOLD} "
                    f"min_block_base={self.MIN_BLOCKING_DURATION_BASE}s "
                    f"(temp={snapshot.get('temp_c')})")
            if self.ad_blocker:
                self.ad_blocker.set_thermal_fps_cap(degraded)
            self._maybe_switch_capture_fps()
        except Exception as e:
            logger.error(f"[Thermal] Failed to apply mode change: {e}")

    def _wanted_capture_fps(self) -> int:
        """Capture rate ustreamer should run at (0 = source rate).

        Fixed at 30 fps by default (system setting `capture_fps`, env
        MINUS_CAPTURE_FPS). Switching 60 <-> 30 with the temperature meant a
        ustreamer restart each time, and every restart cost something: the
        block on screen was lost mid-ad (the new ustreamer starts with
        blocking off), audio was rebuilt, and the video latency the audio
        delay is matched to changed underneath it (minus, 2026-10-18: three
        switches in two hours, two of them on false 85.0 C readings). A 4K
        source on this SoC spends most of its time at the thermal trip
        anyway, where it was capped to 30. 0 = the old behaviour: source rate,
        capped to THERMAL_CAPTURE_FPS only while thermally degraded.
        """
        fixed = os.environ.get('MINUS_CAPTURE_FPS')
        if fixed is None:
            fixed = (getattr(self, '_system_settings', None) or {}).get('capture_fps', 30)
        try:
            fixed = int(fixed)
        except (TypeError, ValueError):
            fixed = 30
        if fixed > 0:
            return fixed
        cap = getattr(self, 'THERMAL_CAPTURE_FPS', 30)
        if getattr(self, 'thermal_degraded', False) and cap > 0:
            return cap
        return 0

    @staticmethod
    def _desired_fps_arg(target: int, source_fps: int = 60) -> int:
        """The --desired-fps value that makes ustreamer actually send `target` fps.

        Old ustreamer passed a frame once 1/desired_fps had elapsed since the
        last one, so exactly 30 on a 60 fps source put the cutoff ON the second
        frame and capture jitter pushed it to the third: 20.4 fps on minus
        (2026-10-16). Minus asked for a cutoff half a frame early (40 for 30)
        to compensate. The garagehq fork now paces --desired-fps on a fixed
        schedule with a quarter-interval of slack ("stream: pace --desired-fps
        on a fixed schedule", 30.4 fps at 30 on 1080p60), so the target is
        passed as is; the old compensation would now give ~40 fps. The updater
        builds ustreamer and updates this code together.
        """
        if target <= 0:
            return 0
        return int(target)

    def _ustreamer_fps_args(self) -> list:
        """--desired-fps for a ustreamer being (re)started now; records what it got."""
        want = self._wanted_capture_fps()
        self._capture_fps_cap = want
        return [f'--desired-fps={self._desired_fps_arg(want)}'] if want > 0 else []

    def _wanted_encode_scale(self) -> str:
        """--encode-scale ustreamer should run at.

        Source resolution ("passthrough") normally; "2k" while thermally
        degraded (MINUS_THERMAL_ENCODE_SCALE): a 4K source keeps the SoC at its
        ~85 C trip, and encoding at 2560x1440 cuts the VPU's JPEG work and every
        MJPEG decode downstream (display, OCR/d1 snapshots) by ~2.25x. The
        fork's MPP encoder downscales with RGA (no CPU cost); smaller sources
        are never upscaled. Passthrough was chosen in 2026 because scaling then
        ran on the CPU and dropped frames. MINUS_ENCODE_SCALE fixes the scale
        whatever the temperature (e.g. "2k" always, as on asr-first)."""
        fixed = os.environ.get('MINUS_ENCODE_SCALE', '').strip()
        if fixed:
            return fixed
        if getattr(self, 'thermal_degraded', False):
            return os.environ.get('MINUS_THERMAL_ENCODE_SCALE', '2k').strip() or 'passthrough'
        return 'passthrough'

    def _ustreamer_encode_args(self) -> list:
        """--encode-scale for a ustreamer being (re)started now; records what it got."""
        scale = self._wanted_encode_scale()
        self._encode_scale_running = scale
        return [f'--encode-scale={scale}']

    def _maybe_switch_capture_fps(self, now=None):
        """Restart ustreamer at the capture rate and encode scale the thermal
        state wants, if they differ from what is running. Going hot switches at
        once; going back (source rate, full resolution) waits until the box has
        stayed cool for CAPTURE_FPS_RESTORE_AFTER_S. Rate-limited
        (CAPTURE_FPS_SWITCH_MIN_S) so a box hovering at the trip point can't
        flap; a skipped switch is retried on the next thermal change or
        watchdog tick. Runs the restart off the caller's thread (~3 s picture
        blip). Returns the action taken."""
        now = time.time() if now is None else now
        if not hasattr(self, '_capture_fps_lock'):    # partially built (tests)
            return 'unavailable'
        want = self._wanted_capture_fps()
        want_scale = self._wanted_encode_scale()
        old_scale = getattr(self, '_encode_scale_running', 'passthrough')
        if want == self._capture_fps_cap and want_scale == old_scale:
            return 'unchanged'
        restoring = ((want != self._capture_fps_cap and want == 0)
                     or (want_scale != old_scale and not getattr(self, 'thermal_degraded', False)))
        if restoring:
            # Back to the source rate / full resolution: only once the box
            # has stayed cool.
            normal_since = getattr(self, '_thermal_normal_since', 0.0)
            if not normal_since or now - normal_since < getattr(self, 'CAPTURE_FPS_RESTORE_AFTER_S', 1800.0):
                return 'cooling'
        if not self._is_ustreamer_running():
            return 'not-running'       # the next (re)start picks up the right rate
        # No input (NO SIGNAL / loading screen up): there's nothing to encode, so
        # nothing to save — and _restart_ustreamer() would rebuild the video
        # pipeline over the NO SIGNAL screen (the health monitor would still
        # think it was showing). Retried on the next tick once a picture is back.
        ab = getattr(self, 'ad_blocker', None)
        if getattr(self, '_hdmi_signal_lost', False) or \
                (ab is not None and getattr(ab, 'current_source', None) in ('no_hdmi_device', 'loading')):
            return 'no-signal'
        if self._capture_fps_switch_at and now - self._capture_fps_switch_at < self.CAPTURE_FPS_SWITCH_MIN_S:
            return 'rate-limited'
        if not self._capture_fps_lock.acquire(blocking=False):
            return 'busy'
        self._capture_fps_switch_at = now
        old = self._capture_fps_cap

        def _do():
            try:
                logger.warning(f"[Thermal] Capture {old or 'source'} fps / {old_scale} -> "
                               f"{want or 'source'} fps / {want_scale} (restarting ustreamer)")
                hm = getattr(self, 'health_monitor', None)
                if hm is not None:
                    # A deliberate restart must not look like the source vanishing.
                    hm.suppress_transitions(20)
                self._restart_ustreamer(even_without_display=True)
            finally:
                self._capture_fps_lock.release()
        threading.Thread(target=_do, name='capture-fps-switch', daemon=True).start()
        return 'switching'

    def _set_led_state(self, state):
        """Forward a state change to the status-LED strip. No-op if disabled
        or hardware missing. Errors are swallowed — LED issues must never
        crash core paths."""
        ctrl = getattr(self, 'status_leds', None)
        if ctrl is None or not ctrl.enabled:
            return
        # While an update is being installed the strip keeps saying so
        # ("don't unplug"); only an ad block or an error shows over it.
        if (getattr(self, '_update_led_active', False)
                and state not in ('blocking', 'error', 'off')):
            state = 'updating'
        try:
            ctrl.set_state(state)
        except Exception as e:
            logger.debug(f"[StatusLED] set_state({state}) failed: {e}")

    def note_update_started(self, still_running, poll_s=2.0):
        """An update run was launched: show ``updating`` on the strip until
        ``still_running()`` says it is over. A run that succeeds restarts
        Minus; one that ends without a restart (nothing to do, failed
        before the restart) puts the strip back on its usual state."""
        if getattr(self, '_update_led_active', False):
            return
        self._update_led_active = True
        self._set_led_state('updating')

        def _watch():
            try:
                while still_running():
                    time.sleep(poll_s)
            except Exception as e:
                logger.debug(f"[StatusLED] update watch failed: {e}")
            self._update_led_active = False
            self._set_led_state(self._baseline_led_state())
        threading.Thread(target=_watch, name='led-update-watch',
                         daemon=True).start()

    def _baseline_led_state(self):
        """Resolve what the LEDs should show when an acute state (blocking)
        ends. Priority high → low: updating, no_signal, wifi_setup, paused,
        autonomous, idle. The first thing that's currently true wins.

        Used by ad_blocker.hide(), resume_blocking(), and the autonomous
        deactivate hook. error is intentionally NOT in this list — it's a
        manual / subsystem-failure override that the next legitimate state
        change will overwrite anyway.
        """
        if getattr(self, '_update_led_active', False):
            return 'updating'
        # Prefer the health monitor's live `hdmi_signal` over the boolean we
        # toggle in _on_hdmi_lost / _on_hdmi_restored. The flag toggles only
        # on transitions, but the live status is always current.
        try:
            if self.health_monitor is not None:
                hs = self.health_monitor.get_status()
                if hs is not None and not hs.hdmi_signal:
                    return 'no_signal'
        except Exception:
            pass
        if getattr(self, '_hdmi_signal_lost', False):
            return 'no_signal'
        if self.wifi_manager is not None and getattr(
                self.wifi_manager, '_ap_mode_active', False):
            return 'wifi_setup'
        if self.is_blocking_paused():
            return 'paused'
        if getattr(self, '_autonomous_was_active', False):
            return 'autonomous'
        return 'idle'

    def _on_hdmi_lost(self):
        """Handle HDMI signal loss."""
        logger.warning("[Recovery] HDMI signal lost - showing NO SIGNAL display")
        # Pause detection workers to prevent memory leak from repeated snapshot timeouts
        self._hdmi_signal_lost = True
        self._set_led_state('no_signal')
        # Switch to standalone NO SIGNAL display (doesn't depend on ustreamer)
        if self.ad_blocker:
            self.ad_blocker.start_no_signal_mode()
        if self.audio:
            # Pause watchdog to prevent restart loops (source is unavailable)
            self.audio.pause_watchdog()
            self.audio.mute()

    def _on_hdmi_restored(self):
        """Handle HDMI signal restoration."""
        if getattr(self, '_startup_waiting_for_signal', False):
            # Minus started without a picture and its startup wait loop is
            # still running: that loop sees the signal too and starts the
            # display itself. Recovering here as well built a second video
            # pipeline a second later (minus, 2026-10-18).
            logger.info("[Recovery] HDMI signal restored during startup - the startup loop starts the display")
            self._hdmi_signal_lost = False
            return
        logger.info("[Recovery] HDMI signal restored - showing loading screen")

        # Resume detection workers
        self._hdmi_signal_lost = False

        # Set flag to prevent main loop from interfering with recovery
        self._hdmi_recovery_in_progress = True

        self._set_led_state('initializing')

        try:
            # Switch to loading display while we restart everything
            if self.ad_blocker:
                self.ad_blocker.start_loading_mode()

            # Restart ustreamer first to pick up new signal. Not its own
            # display restart: start() below brings the video up, and doing
            # both rebuilt the picture twice, each with a gap (2026-12-13).
            self._restart_ustreamer(restart_display=False)

            # Start the video as soon as ustreamer has frames (was a fixed 2 s
            # on top of the 2 s inside _restart_ustreamer).
            self._wait_for_ustreamer_frames(timeout=5.0)

            # Start the video pipeline (will transition from loading to live).
            # If HDMI-OUT (the TV) is still disconnected, this will fail —
            # kmssink can't open a DRM plane on a disconnected connector.
            # We MUST check the return value: previously we logged "recovery
            # complete" regardless and left self.display_connected stuck at
            # True, which prevented the display retry loop from ever firing
            # — the pipeline then stayed dead until the next service restart.
            pipeline_ok = False
            # No TV attached (free sysfs read, fails open): don't try. The
            # attempt could only fail, and logged an [E] "Failed to start
            # pipeline" on every source wake with the TV off -- nightly in
            # autonomous mode (minus, 2026-11-01 04:00).
            tv_attached = self._any_hdmi_output_connected()
            if self.ad_blocker and tv_attached:
                logger.info("[Recovery] Starting video pipeline...")
                pipeline_ok = bool(self.ad_blocker.start())

            if pipeline_ok:
                self.display_connected = True
                self.display_error = None
                if self.audio:
                    # Resume watchdog and restart pipeline (source is available again)
                    self.audio.resume_watchdog()
                    self.audio.unmute()
                    # The pipeline start above did a modeset; a PCM that kept
                    # streaming (or opened) during link training has a dead
                    # TX audio lane — re-prepare it once things settle.
                    self._schedule_audio_reprepare(reason="hdmi recovery")
                logger.info("[Recovery] HDMI recovery complete")
                self._set_led_state('idle')
            else:
                # Pipeline start failed — almost always because HDMI-OUT is
                # still disconnected. Mark display as down and hand off to
                # the retry loop, which will keep trying every 7s and pick up
                # the moment HDMI-OUT comes back.
                if tv_attached:
                    logger.warning(
                        "[Recovery] Display pipeline start failed (HDMI-OUT likely "
                        "disconnected) — marking display down and arming retry loop"
                    )
                else:
                    logger.info("[Recovery] No TV attached — the display retry loop "
                                "starts the display when one is connected")
                self.display_connected = False
                self.display_error = (
                    "Display output not available. Check HDMI-TX connection to TV/monitor."
                )
                self._start_display_retry_loop()
                # Capture must come back even with no TV: the pipeline routes
                # playback to fakesink without one, and ASR (and the audio gate)
                # listen on the capture side. Leaving the watchdog paused here
                # kept audio stopped after a source sleep/wake with the TV off
                # -- ASR deaf for the rest of the night (minus, 2026-10-19,
                # autonomous mode running with the projector off). Muting is
                # unchanged; the retry loop's success still does the full
                # resume + unmute.
                if self.audio:
                    try:
                        self.audio.resume_watchdog()
                    except Exception as e:
                        logger.warning(f"[Recovery] could not resume audio capture: {e}")
                # Audio stays muted; the retry loop's success unmutes it
                # (start_display_pipeline → main resume path).
                # LED state stays at no_signal — the display gate keeps the
                # strip dark while the retry loop runs.
        finally:
            self._hdmi_recovery_in_progress = False

    def _on_video_pipeline_stall(self):
        """Handle video pipeline stall detected by health monitor."""
        # Skip if display is disconnected (retry loop handles reconnection)
        if not self.display_connected:
            logger.debug("[Recovery] Skipping pipeline stall recovery - display disconnected")
            return

        logger.warning("[Recovery] Video pipeline stall detected - showing loading and restarting")
        if self.ad_blocker:
            # Show loading while we restart the pipeline
            self.ad_blocker.start_loading_mode()
            # Start will transition from loading to live
            self.ad_blocker.start()

    def _on_format_change(self, new_format: str):
        """Handle HDMI format/resolution change detected by health monitor.

        This enables seamless switching between different streaming devices
        (FireTV, Roku, AppleTV, etc.) without manual intervention.

        Args:
            new_format: New format string like 'NV24@1280x720'
        """
        logger.warning(f"[Recovery] HDMI format changed to {new_format} - restarting ustreamer")

        # No TV (never attached, or parked while it's off): ustreamer still
        # has to follow the new format -- OCR, d1 and autonomous mode read
        # its frames. Skipping it left them on a dead/garbled capture until a
        # TV came back. The display retry loop builds the display pipeline
        # against the new ustreamer when a TV is connected.
        if not self.display_connected:
            logger.info("[Recovery] No display - restarting ustreamer only for the new format")
            self._restart_ustreamer(even_without_display=True)
            return

        # Show loading screen while we adapt to new format
        if self.ad_blocker:
            self.ad_blocker.start_loading_mode()

        # Mute audio during transition
        if self.audio:
            self.audio.mute()

        # Restart ustreamer with the new format (start() below brings the
        # video up: one rebuild, not two)
        self._restart_ustreamer(restart_display=False)

        # Wait for ustreamer to be ready
        self._wait_for_ustreamer_frames(timeout=5.0)

        # Restart video pipeline to reconnect
        if self.ad_blocker:
            logger.info("[Recovery] Restarting video pipeline for new format...")
            self.ad_blocker.start()

        # Restore audio
        if self.audio:
            self.audio.unmute()

        logger.info(f"[Recovery] Format change complete - now running at {new_format}")

    def _ustreamer_captured_fps(self, timeout: float = 0.5):
        """ustreamer's captured_fps, or None when it doesn't answer."""
        try:
            import urllib.request
            url = f'http://localhost:{self.config.ustreamer_port}/state'
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return json.loads(r.read())['result']['source'].get('captured_fps', 0)
        except Exception:
            return None

    def _wait_for_ustreamer_frames(self, timeout: float = 5.0) -> bool:
        """Wait until ustreamer is capturing (captured_fps > 0)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            fps = self._ustreamer_captured_fps()
            if fps:
                return True
            time.sleep(0.1)
        logger.info(f"[Recovery] ustreamer not capturing yet after {timeout:.0f}s - starting the display anyway")
        return False

    def _restart_ustreamer(self, even_without_display: bool = False,
                           restart_display: bool = True):
        """Restart ustreamer process.

        even_without_display: restart even when no TV is attached (the
        thermal capture-rate switch: with the TV off, ustreamer still captures
        and encodes for OCR/d1 and the web preview, so the heat is the same).
        The display pipeline is only restarted when a display is connected.
        """
        # Skip if display is disconnected (retry loop handles reconnection)
        if not self.display_connected and not even_without_display:
            logger.debug("[Recovery] Skipping ustreamer restart - display disconnected")
            return

        logger.warning("[Recovery] Restarting ustreamer...")
        # The main loop watches self.ustreamer_process: between killing the old
        # process and assigning the new one it saw "ustreamer process died" and
        # started a second ustreamer over this one (minus, 2026-11-28).
        self._ustreamer_restarting = True
        try:
            # Kill existing ustreamer
            if self.ustreamer_process:
                self.ustreamer_process.terminate()
                try:
                    self.ustreamer_process.wait(timeout=2)
                except:
                    self.ustreamer_process.kill()

            kill_ustreamer(self.config.ustreamer_port)

            # Initialize V4L2 device with proper DV timings for the new source
            # This ensures proper format negotiation when switching between devices
            self._init_v4l2_device()

            # Re-probe the device in case format changed
            device_info = probe_v4l2_device(self.device)
            detected_format = device_info.get('ustreamer_format') or getattr(self, '_detected_format', 'NV12')
            width = device_info.get('width') or 3840
            height = device_info.get('height') or 2160
            resolution = f"{width}x{height}"

            video_format = detected_format

            # Update stored format info
            self._detected_format = video_format
            self._detected_resolution = resolution

            logger.info(f"[Recovery] Source outputs {detected_format} at {resolution}")

            # Restart with patched ustreamer using MPP hardware encoder
            # The patched ustreamer handles NV24→NV12 conversion internally
            port = self.config.ustreamer_port
            ustreamer_cmd = [
                USTREAMER_PATH,
                f'--device={self.device}',
                f'--format={video_format}',
                f'--resolution={resolution}',
                '--persistent',
                f'--port={port}',
                '--host=0.0.0.0',          # Bind to all interfaces for remote access
                '--encoder=mpp-jpeg',
                *self._ustreamer_encode_args(),  # source resolution; 2K while hot
                '--quality=80',
                '--workers=4',              # 4 parallel MPP encoders
                '--buffers=5',
                '--tcp-nodelay',           # Disable Nagle's algorithm for smoother streaming
            ] + self._ustreamer_fps_args()

            logger.info(f"[Recovery] Starting ustreamer: {' '.join(ustreamer_cmd)}")

            self.ustreamer_process = ustreamer_proc.spawn(ustreamer_cmd)

            # Ready once its HTTP server answers (usually <1 s); was a flat 2 s.
            deadline = time.time() + 2.0
            while (time.time() < deadline and self.ustreamer_process.poll() is None
                   and self._ustreamer_captured_fps(timeout=0.3) is None):
                time.sleep(0.1)

            if self.ustreamer_process.poll() is None:
                logger.info("[Recovery] ustreamer restarted successfully")
                if getattr(self, 'audio', None):
                    self.audio.request_calibration()   # its latency may have changed
                if getattr(self, 'ad_blocker', None):
                    # The new ustreamer may encode at another size (--encode-scale
                    # 2k while hot, back to the source size when cool): the block
                    # overlay's text and preview are sized from it, so read it
                    # again before the block is re-applied. Without this the
                    # overlay stayed sized for 4K on a 2K frame (too big).
                    try:
                        self.ad_blocker._update_frame_resolution(attempts=6)
                    except Exception as e:
                        logger.debug(f"[Recovery] frame size re-read failed: {e}")
                    # A new ustreamer starts with blocking off; an ad that was being
                    # blocked would play on screen until the next ad.
                    self._schedule_block_reapply()
                # Also restart video pipeline to reconnect to new ustreamer
                # (no display: the display retry loop starts it when one appears)
                if self.ad_blocker and self.display_connected and restart_display:
                    logger.info("[Recovery] Also restarting video pipeline...")
                    self.ad_blocker.restart()
            else:
                logger.error("[Recovery] ustreamer failed to restart: "
                             + ustreamer_proc.exit_report(self.ustreamer_process))

        except Exception as e:
            logger.error(f"[Recovery] Error restarting ustreamer: {e}")
        finally:
            self._ustreamer_restarting = False

    def _handle_d1_failure(self):
        """Handle d1 consecutive failures - degrade to OCR-only mode."""
        if not self.d1_disabled:
            self.d1_disabled = True
            logger.warning("[Recovery] d1 disabled due to failures - running OCR-only mode")
            # Try to restart d1 in background
            threading.Thread(target=self._try_restart_d1, daemon=True).start()

    def _try_restart_d1(self):
        """Attempt to restart d1 after a delay."""
        time.sleep(30)  # Wait 30 seconds before retry

        if self.d1 and not self.d1.is_ready:
            logger.info("[Recovery] Attempting d1 restart...")
            try:
                self.d1.release()
                time.sleep(2)
                if self.d1.load_model():
                    self.d1_disabled = False
                    self.d1_consecutive_timeouts = 0
                    logger.info("[Recovery] d1 restarted successfully")
                else:
                    logger.warning("[Recovery] d1 restart failed - staying in OCR-only mode")
            except Exception as e:
                logger.error(f"[Recovery] d1 restart error: {e}")

    def _handle_memory_critical(self):
        """Handle critical memory usage."""
        logger.warning("[Recovery] Critical memory usage - cleaning up")
        # Force garbage collection
        import gc
        gc.collect()

        # Clear frame buffers
        self.prev_frame = None
        self.d1_prev_frame = None

        # NOTE: Screenshot cleanup removed - we want to keep ALL screenshots for training data
        # The memory issue should be addressed by fixing actual memory leaks, not deleting training data

    # ===== d1 Control Methods =====

    def disable_d1(self) -> dict:
        """
        Disable d1 and unload the model from the NPU.

        Returns:
            dict with success status and message
        """
        if not self.d1:
            return {'success': False, 'error': 'd1 not initialized'}

        if self.d1_disabled and not self.d1.is_ready:
            return {'success': True, 'message': 'd1 already disabled'}

        try:
            # Show unloading notification
            if hasattr(self, 'system_notification') and self.system_notification:
                self.system_notification.show_d1_unloading()

            logger.info("[d1] Disabling d1 and unloading model...")
            self.d1_disabled = True

            # Release the model and free NPU resources
            self.d1.release()

            # Show disabled notification
            if hasattr(self, 'system_notification') and self.system_notification:
                self.system_notification.show_d1_disabled()

            logger.info("[d1] d1 disabled and model unloaded")
            return {'success': True, 'message': 'd1 disabled and model unloaded from NPU'}
        except Exception as e:
            logger.error(f"[d1] Error disabling d1: {e}")
            return {'success': False, 'error': str(e)}

    def enable_d1(self) -> dict:
        """
        Enable d1 and reload the model onto the NPU.

        Returns:
            dict with success status and message
        """
        if not self.d1:
            return {'success': False, 'error': 'd1 not initialized'}

        if not self.d1_disabled and self.d1.is_ready:
            return {'success': True, 'message': 'd1 already enabled'}

        try:
            # Show loading notification
            if hasattr(self, 'system_notification') and self.system_notification:
                self.system_notification.show_d1_loading()

            logger.info("[d1] Enabling d1 and loading model...")

            # Load the model
            if self.d1.load_model():
                self.d1_disabled = False
                self.d1_consecutive_timeouts = 0

                # Show ready notification
                if hasattr(self, 'system_notification') and self.system_notification:
                    self.system_notification.show_d1_ready()

                logger.info("[d1] d1 enabled and model loaded")
                return {'success': True, 'message': 'd1 enabled and model loaded to NPU'}
            else:
                # Show failed notification
                if hasattr(self, 'system_notification') and self.system_notification:
                    self.system_notification.show_d1_failed()

                return {'success': False, 'error': 'Failed to load d1 model'}
        except Exception as e:
            logger.error(f"[d1] Error enabling d1: {e}")
            if hasattr(self, 'system_notification') and self.system_notification:
                self.system_notification.show_d1_failed()
            return {'success': False, 'error': str(e)}

    def get_d1_status(self) -> dict:
        """Get detailed d1 status."""
        return {
            'initialized': self.d1 is not None,
            'disabled': self.d1_disabled,
            'model_loaded': self.d1.is_ready if self.d1 else False,
            'consecutive_timeouts': self.d1_consecutive_timeouts,
            'frame_count': self.d1_frame_count,
        }

    # ===== Device Setup Methods =====

    def _start_device_setup_delayed(self, delay_seconds: float = 15.0,
                                    known_only: bool = False):
        """Start device setup after a delay (to let display stabilize first).

        This is device-aware - checks the configured device type and starts
        the appropriate setup flow:
        - Fire TV / Google TV: Start FireTVSetupManager with ADB flow
        - Roku: Auto-connect using saved IP (no setup overlay needed)
        - Other: Skip setup entirely

        known_only: connect only to a device that has already been set up
        (saved IP, setup_complete). Used when Minus starts with no picture on
        the input. First-time pairing is left for later because it needs the
        screen -- the Fire TV "Allow ADB" dialog is found by OCR -- but
        reconnecting to a known device does not, and it is the only way to
        reach a streaming stick that has put itself to sleep.

        Runs at most once per process; a second call is a no-op.
        """
        if getattr(self, '_device_setup_started', False):
            return
        if known_only:
            try:
                from src.device_config import get_device_config_manager
                cfg = get_device_config_manager().get_config()
                if not (cfg.get('setup_complete') and cfg.get('device_ip')
                        and cfg.get('device_type') in ('fire_tv', 'google_tv', 'roku')):
                    logger.info("[DeviceSetup] No paired device yet - "
                                "waiting for a picture before setup")
                    return
            except Exception as e:
                logger.warning(f"[DeviceSetup] Could not read device config: {e}")
                return
        self._device_setup_started = True

        def delayed_start():
            logger.info(f"[DeviceSetup] Waiting {delay_seconds}s before starting device setup...")
            time.sleep(delay_seconds)

            if not self.running:
                return

            # Check configured device type
            try:
                from src.device_config import get_device_config_manager
                device_manager = get_device_config_manager()
                config = device_manager.get_config()
                device_type = config.get('device_type', 'none')
                device_ip = config.get('device_ip', '')
                setup_complete = config.get('setup_complete', False)

                logger.info(f"[DeviceSetup] Configured device: {device_type}, IP: {device_ip}, setup_complete: {setup_complete}")
            except Exception as e:
                logger.warning(f"[DeviceSetup] Could not load device config: {e}")
                device_type = 'none'
                device_ip = ''
                setup_complete = False

            # Handle based on device type
            if device_type in ('fire_tv', 'google_tv'):
                self._start_fire_tv_setup(device_ip if setup_complete else None, device_type=device_type)
            elif device_type == 'roku':
                self._start_roku_connection(device_ip if setup_complete else None)
            else:
                logger.info(f"[DeviceSetup] No remote setup needed for device type: {device_type}")

        self._fire_tv_setup_thread = threading.Thread(
            target=delayed_start,
            daemon=True,
            name="DeviceSetupDelay"
        )
        self._fire_tv_setup_thread.start()

    def _start_fire_tv_setup(self, saved_ip: str = None, device_type: str = 'fire_tv'):
        """Start Fire TV / Google TV setup flow."""
        if not HAS_FIRE_TV:
            logger.info("[FireTV] Fire TV module not available")
            return

        device_name = "Google TV" if device_type == 'google_tv' else "Fire TV"
        logger.info(f"[{device_name}] Initializing setup manager...")
        self.fire_tv_setup = FireTVSetupManager(
            ad_blocker=self.ad_blocker,
            ocr_worker=self.ocr,
            ustreamer_port=self.config.ustreamer_port,
            device_type=device_type
        )

        # Set callbacks
        self.fire_tv_setup.set_callbacks(
            on_state_change=self._on_fire_tv_state_change,
            on_connected=self._on_fire_tv_connected
        )

        # If we have a saved IP, try to connect directly first
        if saved_ip:
            logger.info(f"[FireTV] Attempting direct connection to saved IP: {saved_ip}")
            # The setup manager will try this IP first before scanning
            self.fire_tv_setup.set_preferred_ip(saved_ip)

        # Start the setup flow
        self.fire_tv_setup.start_setup()

    def _start_roku_connection(self, saved_ip: str = None):
        """Start Roku connection with appropriate overlay notifications.

        Connection flow:
        1. Try saved IP if available
        2. If that fails or no saved IP, scan for Roku devices
        3. Connect to first discovered Roku
        4. Update config with working IP for next restart
        """
        try:
            from src.roku import RokuController
            from src.overlay import RokuNotification
            from src.device_config import get_device_config_manager

            # Initialize notification overlay
            roku_notification = RokuNotification(ustreamer_port=self.config.ustreamer_port)
            self.roku_controller = RokuController()

            # Persist the Roku's IP whenever auto-reconnect follows it to a
            # new DHCP address, so the next service restart connects directly.
            self.roku_controller.set_ip_change_callback(self._persist_roku_ip)

            # Wire autonomous mode immediately (not only on success):
            # every autonomous action gates on is_connected(), so if the
            # initial connect fails and the background reconnect succeeds
            # later, autonomous mode starts working without user help.
            if self.autonomous_mode:
                self.autonomous_mode.set_device_controller(self.roku_controller, 'roku')
                logger.info("[AutonomousMode] Roku controller wired")

            connected = False
            connected_ip = None

            # Step 1: Try saved IP first
            if saved_ip:
                roku_notification.show_connecting(saved_ip)
                logger.info(f"[Roku] Connecting to saved Roku at {saved_ip}...")

                if self.roku_controller.connect(saved_ip):
                    connected = True
                    connected_ip = saved_ip
                    logger.info(f"[Roku] Connected to saved IP {saved_ip}")
                else:
                    logger.warning(f"[Roku] Failed to connect to saved IP {saved_ip}, will scan...")

            # Step 2: If saved IP failed or not available, scan for Roku devices
            if not connected:
                roku_notification.show_scanning()
                logger.info("[Roku] Scanning for Roku devices...")

                devices = RokuController.discover_devices(timeout=8)
                if devices:
                    # Try to connect to each discovered device
                    for device in devices:
                        device_ip = device.get('ip')
                        if device_ip:
                            logger.info(f"[Roku] Found Roku at {device_ip}, attempting connection...")
                            if self.roku_controller.connect(device_ip):
                                connected = True
                                connected_ip = device_ip
                                logger.info(f"[Roku] Connected via discovery to {device_ip}")
                                break
                            else:
                                logger.warning(f"[Roku] Failed to connect to discovered Roku at {device_ip}")

            # Step 3: Handle connection result
            if connected and connected_ip:
                device_info = self.roku_controller.get_device_info()
                device_name = device_info.get('name', 'Roku') if device_info else 'Roku'
                model = device_info.get('model', '') if device_info else ''
                full_name = f"{device_name} {model}".strip()

                logger.info(f"[Roku] Connected to {full_name} at {connected_ip}")

                # Update saved config with working IP
                try:
                    manager = get_device_config_manager()
                    if manager.config.device_ip != connected_ip:
                        manager.set_device_ip(connected_ip)
                        manager.set_setup_complete(True)
                        logger.info(f"[Roku] Updated saved IP to {connected_ip}")
                except Exception as e:
                    logger.warning(f"[Roku] Could not update config: {e}")

                # Check if Roku is in limited mode
                control_mode = self.roku_controller.check_control_mode()
                if control_mode == 'limited':
                    logger.warning("[Roku] Roku is in Limited mode - commands won't work!")
                    # Show brief connected message, then setup instructions
                    roku_notification.show_connected(full_name)
                    time.sleep(3)
                    roku_notification.show_limited_mode()

                    # Start background thread to auto-hide when mode changes
                    def monitor_control_mode():
                        """Poll for control mode change and hide overlay."""
                        check_interval = 10  # Check every 10 seconds
                        max_checks = 30  # Max 5 minutes (30 x 10s)
                        for _ in range(max_checks):
                            time.sleep(check_interval)
                            if not self.roku_controller or not self.roku_controller.is_connected():
                                break
                            mode = self.roku_controller.check_control_mode()
                            if mode == 'full':
                                logger.info("[Roku] Control mode changed to FULL - hiding setup overlay")
                                roku_notification.hide()
                                roku_notification.show_connected(f"{full_name} - Ready!")
                                break

                    threading.Thread(target=monitor_control_mode, daemon=True, name="Roku-ModeMonitor").start()
                else:
                    roku_notification.show_connected(full_name)
            else:
                logger.warning("[Roku] Could not connect to any Roku device")
                roku_notification.show_failed("No Roku found")
                # Keep trying in the background: the Roku may be powered
                # off or mid-reboot at service start. The reconnect loop
                # retries the saved IP every 10s and periodically rescans
                # the network; a user disconnect via the web UI stops it.
                self.roku_controller.start_monitoring(saved_ip)
                logger.info("[Roku] Background reconnect armed" +
                            (f" (saved IP {saved_ip})" if saved_ip else " (will rescan network)"))

        except Exception as e:
            logger.error(f"[Roku] Error starting Roku connection: {e}")

    def _persist_roku_ip(self, new_ip: str):
        """Persist the Roku's IP after auto-reconnect followed it to a new address."""
        try:
            from src.device_config import get_device_config_manager
            manager = get_device_config_manager()
            if manager.config.device_ip != new_ip:
                manager.set_device_ip(new_ip)
                manager.set_setup_complete(True)
                logger.info(f"[Roku] Saved new Roku IP {new_ip}")
        except Exception as e:
            logger.warning(f"[Roku] Could not persist new IP {new_ip}: {e}")

    def _on_fire_tv_state_change(self, new_state: str):
        """Handle Fire TV setup state changes."""
        logger.info(f"[FireTV] State changed to: {new_state}")

        # If we're waiting for auth, hook into OCR to detect the dialog
        if new_state == FireTVSetupManager.STATE_WAITING_AUTH:
            logger.info("[FireTV] Waiting for ADB authorization - OCR will detect dialog")

    def _on_fire_tv_connected(self, device_info: dict):
        """Handle successful Fire TV connection."""
        self.fire_tv_controller = self.fire_tv_setup.get_controller()

        manufacturer = device_info.get('manufacturer', 'Fire TV')
        model = device_info.get('model', '')
        ip = device_info.get('ip', '')

        logger.info(f"[FireTV] Connected to {manufacturer} {model} at {ip}")
        logger.info("[FireTV] Ad skipping enabled - will send skip commands during ads")

        # Add to detection history
        self.add_detection('FireTV', [f"Connected to {manufacturer} {model}"])

        # Connect autonomous mode to Fire TV controller
        if self.autonomous_mode:
            self.autonomous_mode.set_device_controller(self.fire_tv_controller, 'fire_tv')
            logger.info("[AutonomousMode] Fire TV controller connected")

    def _check_ocr_for_fire_tv_dialog(self, ocr_results: list) -> bool:
        """
        Check OCR results for Fire TV ADB auth dialog.

        This is called from the OCR worker when Fire TV is waiting for authorization.
        If we detect the auth dialog, we can provide better guidance.

        Returns:
            True if auth dialog detected
        """
        if not self.fire_tv_setup:
            return False

        if self.fire_tv_setup.state != FireTVSetupManager.STATE_WAITING_AUTH:
            return False

        return self.fire_tv_setup.check_for_auth_dialog(ocr_results)

    # ===== Display Recovery Methods =====

    def _start_display_retry_loop(self):
        """Start a background thread that retries display connection.

        This only retries the display pipeline (kmssink), not ustreamer.
        ustreamer is kept running for web preview and ML detection.
        """
        if self._display_retry_thread and self._display_retry_thread.is_alive():
            logger.debug("Display retry loop already running")
            return

        def retry_loop():
            logger.info(f"[Display] Starting retry loop (interval: {self._display_retry_interval}s)")
            self._display_retry_started = time.time()
            self._display_retry_last_notice = 0.0

            while self.running and not self.display_connected:
                time.sleep(self._display_retry_interval)

                if not self.running:
                    break

                if self.display_connected:
                    logger.info("[Display] Display connected by another thread, stopping retry loop")
                    break

                # Cheap sysfs pre-check before the expensive probe. While the
                # TV is off this loop used to fork `modetest` every 7s
                # forever and log two INFO/WARN lines per attempt — measured
                # 513 lines/hour (~12,300/day), the large majority of all
                # journal volume, plus a subprocess fork every 7s on a
                # thermally-constrained SoC. Reading
                # /sys/class/drm/card0-HDMI-A-*/status is free, so we keep
                # the 7s cadence (reconnect stays as responsive as before)
                # and only pay for modetest once something is actually
                # plugged in.
                if not self._any_hdmi_output_connected():
                    self.display_error = ("Display output not available. "
                                          "Check HDMI-TX connection to TV/monitor.")
                    now = time.time()
                    if now - self._display_retry_last_notice >= self._DISPLAY_RETRY_NOTICE_INTERVAL:
                        self._display_retry_last_notice = now
                        waited = int(now - self._display_retry_started)
                        logger.info(f"[Display] Still waiting for HDMI-TX "
                                    f"({waited // 60}m elapsed) — polling every "
                                    f"{self._display_retry_interval}s")
                    else:
                        logger.debug("[Display] HDMI-TX still disconnected (sysfs)")
                    continue

                logger.info("[Display] Attempting to reconnect display pipeline...")

                try:
                    # Re-probe DRM to detect if display was connected since startup
                    drm_info = probe_drm_output()
                    if drm_info['connector_id'] is not None:
                        # Check if DRM settings changed (display connected after startup)
                        if (drm_info['connector_id'] != self.config.drm_connector_id or
                            drm_info['plane_id'] != self.config.drm_plane_id):
                            logger.info(f"[Display] DRM output changed: connector {self.config.drm_connector_id} -> {drm_info['connector_id']}, "
                                       f"plane {self.config.drm_plane_id} -> {drm_info['plane_id']}")
                            # Update config
                            self.config.drm_connector_id = drm_info['connector_id']
                            self.config.drm_plane_id = drm_info['plane_id']
                            self.config.output_width = drm_info['width']
                            self.config.output_height = drm_info['height']
                            self.config.audio_playback_device = drm_info['audio_device']

                            # Update ad_blocker with new DRM settings
                            if self.ad_blocker:
                                self.ad_blocker.connector_id = drm_info['connector_id']
                                self.ad_blocker.plane_id = drm_info['plane_id']
                                self.ad_blocker.output_width = drm_info['width']
                                self.ad_blocker.output_height = drm_info['height']
                                # Reinitialize pipeline with new settings
                                self.ad_blocker._init_pipeline()
                                logger.info("[Display] Pipeline reinitialized with new DRM settings")

                            # Update audio playback device to match new HDMI output
                            if self.audio and drm_info['audio_device'] != self.audio.playback_device:
                                logger.info(f"[Display] Audio device changed: {self.audio.playback_device} -> {drm_info['audio_device']}")
                                self.audio.stop()
                                self.audio.playback_device = drm_info['audio_device']
                    else:
                        logger.debug("[Display] No HDMI output detected yet")
                        self.display_error = "Display output not available. Check HDMI-TX connection to TV/monitor."
                        continue

                    # Check if ustreamer needs to be restarted
                    if not self._is_ustreamer_running():
                        logger.warning("[Display] ustreamer not running, restarting...")
                        if not self.start_ustreamer():
                            logger.error("[Display] Failed to restart ustreamer")
                            continue

                    # Only retry the display pipeline (not ustreamer)
                    if self.start_display_pipeline():
                        self.display_connected = True
                        self.display_error = None
                        logger.info("[Display] Display pipeline reconnected successfully!")

                        # Show system ready notification if overlay available
                        if self.system_notification:
                            self.system_notification.show_system_ready()
                        break
                    else:
                        logger.warning("[Display] Display pipeline reconnect failed, will retry...")
                        self.display_error = "Display output not available. Check HDMI-TX connection to TV/monitor."
                except Exception as e:
                    logger.error(f"[Display] Reconnect attempt failed with exception: {e}")
                    self.display_error = f"Display error: {e}"

            logger.info("[Display] Retry loop ended")

        self._display_retry_thread = threading.Thread(
            target=retry_loop,
            daemon=True,
            name="DisplayRetryLoop"
        )
        self._display_retry_thread.start()

    def _stop_display_retry_loop(self):
        """Stop the display retry loop if running."""
        # The loop checks self.running and self.display_connected,
        # so setting display_connected = True will stop it
        if self._display_retry_thread and self._display_retry_thread.is_alive():
            logger.info("[Display] Stopping retry loop...")
            # Thread will exit on next iteration

    def _update_home_screen(self, combined_text, matched_keywords, now=None):
        """Set home_screen_detected from one frame's OCR text.

        Two or more home-screen words make a home screen; it stays set for 5 s
        after the last such frame. A frame with the ad player's own controls
        ("Skip in", "Send to phone") is never a home screen, and clears the
        flag at once.
        """
        now = time.time() if now is None else now
        if any(kw in self.AD_PLAYER_UI_KEYWORD_NAMES for kw, _ in (matched_keywords or [])):
            self.home_screen_detected = False
            return
        home_keywords_found = [kw for kw in self.home_screen_keywords if kw in combined_text]
        if len(home_keywords_found) >= 2:  # Require 2+ keywords to confirm home screen
            self.home_screen_detected = True
            self.home_screen_detect_time = now
        elif now - self.home_screen_detect_time > 5.0:  # Clear after 5s
            self.home_screen_detected = False

    SKIP_PAUSED_QUIET_S = 3.0
    SKIP_PAUSED_FRESH_READ_S = 2.0

    def _resume_if_skip_paused(self, pressed_at):
        """Undo a skip press that paused the ad instead of skipping it.

        The press is OK/select. When it lands just as one ad hands over to
        the next, the new ad shows "Skip in N" with no button to press, and
        select toggles playback: the ad freezes and goes silent. 'No Blocking
        Without Sound' then ended the block and left the frozen ad on screen
        (minus 2026-12-17, 3x in one night; only autonomous mode's own
        play/pause un-froze it).

        The sign is that the ad is still on screen and the sound stopped
        after the press. A silent ad that was silent before the press is not
        touched. Once per block.
        """
        if self._skip_resume_sent:
            return False
        # Only while the block is still on and OCR has just read the ad. A
        # press that worked can look like a miss: in the dark gap before the
        # next ad, OCR stops reading and its last texts are the old ad's,
        # while the gap is silent. Seen 2026-12-18 07:39: the block had
        # already ended and the last read was 4 s old; play/pause there
        # would have paused the next ad.
        if not self.ad_detected:
            return False
        if time.time() - getattr(self, 'last_ocr_texts_time', 0.0) > self.SKIP_PAUSED_FRESH_READ_S:
            return False
        quiet = self._input_quiet_seconds()
        since_press = time.time() - pressed_at
        if quiet is None or not (self.SKIP_PAUSED_QUIET_S <= quiet <= since_press):
            return False
        self._skip_resume_sent = True
        logger.info(f"[SKIP] Ad still on screen and silent for {quiet:.0f}s since the press: "
                    "it paused the next ad - sending play/pause")
        return self._send_device_command('play_pause')

    def _send_device_command(self, command):
        """Send one remote command to whichever streaming device is set up."""
        device_type = self._get_configured_device_type()
        if device_type in ('fire_tv', 'google_tv'):
            ctrl = self.fire_tv_controller
        elif device_type == 'roku':
            ctrl = self.roku_controller
        else:
            return False
        try:
            return bool(ctrl and ctrl.is_connected() and ctrl.send_command(command))
        except Exception as e:
            logger.warning(f"[{device_type.upper()}] {command} failed: {e}")
            return False

    def try_skip_ad(self):
        """Attempt to skip ad on the connected streaming device.

        Works with Fire TV, Roku, and Google TV — uses whichever is connected.
        For Fire TV/Google TV: uses skip_ad() (ADB select command).
        For Roku: sends 'select' via ECP (same effect as pressing OK on remote).
        """
        device_type = self._get_configured_device_type()

        # Try Fire TV / Google TV (has dedicated skip_ad method)
        if device_type in ('fire_tv', 'google_tv'):
            if self.fire_tv_controller and self.fire_tv_controller.is_connected():
                try:
                    result = self.fire_tv_controller.skip_ad()
                    if result:
                        logger.info(f"[{device_type.upper()}] Sent skip command")
                    return result
                except Exception as e:
                    logger.warning(f"[{device_type.upper()}] Skip command failed: {e}")
            return False

        # Try Roku (send 'select' which presses the skip button)
        if device_type == 'roku':
            if self.roku_controller and self.roku_controller.is_connected():
                try:
                    result = self.roku_controller.send_command('select')
                    if result:
                        logger.info("[ROKU] Sent skip command (select)")
                    return result
                except Exception as e:
                    logger.warning(f"[ROKU] Skip command failed: {e}")
            return False

        # No device connected
        logger.debug("[SKIP] No streaming device connected for skip")
        return False

    # ===== Web UI Methods =====

    # ------------------------------------------------------------------
    # Anonymous ad-snapshot contribution (opt-in) — src/contribute.py
    # ------------------------------------------------------------------
    def _contrib_offer(self, frame, source: str, p_ad=None):
        """Offer a frame to the opt-in contributor — only while a block is
        actually on screen (not paused, not suppressed, not test-disabled).
        No-op when contribution is off. Never raises."""
        c = getattr(self, 'contributor', None)
        if c is None or not c.enabled:
            return
        try:
            on_screen = (
                self.ad_detected and self.blocking_source
                and not self.is_blocking_paused()
                and not self.static_blocking_suppressed
                and not self.config.no_blocking
            )
            if not on_screen:
                return
            c.offer(frame, block_id=self.blocking_start_time, source=source, p_ad=p_ad)
        except Exception as e:
            logger.debug(f"[Contribute] offer skipped: {e}")

    def _contrib_retract_on_pause(self):
        """User paused: retract the current block's queued snapshots, or the
        block that ended within RETRACT_AFTER_END_S (the pause was about it)."""
        c = getattr(self, 'contributor', None)
        if c is None or not c.enabled:
            return
        try:
            from contribute import RETRACT_AFTER_END_S
            if self.ad_detected:
                c.retract_block(self.blocking_start_time)
            block_id, ended = getattr(self, '_contrib_last_block', (None, 0.0))
            if block_id is not None and time.time() - ended <= RETRACT_AFTER_END_S:
                c.retract_block(block_id)
        except Exception as e:
            logger.debug(f"[Contribute] retract skipped: {e}")

    @property
    def contribute_snapshots_enabled(self) -> bool:
        """Whether the user has opted in to anonymous ad-snapshot contribution."""
        return bool(self._system_settings.get('contribute_snapshots', False))

    def set_contribute_snapshots(self, enabled: bool) -> dict:
        """Opt in or out of anonymous ad-snapshot contribution and persist it.
        Opting out deletes the local queue immediately."""
        enabled = bool(enabled)
        self._system_settings['contribute_snapshots'] = enabled
        self._save_system_settings()
        if self.contributor is not None:
            self.contributor.set_enabled(enabled)
            return {'success': True, **self.contributor.status()}
        return {'success': enabled is False, 'enabled': False,
                'error': None if not enabled else 'contribution module unavailable'}

    def pause_blocking(self, duration_seconds: int = 120):
        """Pause ad blocking for specified duration.

        Special case — user paused during a d1-only block: routes to
        `_handle_d1_false_positive_feedback` which (a) saves the
        d1-triggering frame (not the current frame) as non_ad training
        data and (b) sets a 5-min d1-specific cooldown. See the
        D1_FALSE_POSITIVE_COOLDOWN block in __init__.
        """
        # Snapshot whether this is a d1-only block BEFORE clearing state.
        # Use the active blocking_source — if OCR is also confirming
        # ("both"), the block isn't a d1-alone misclassification, so the
        # standard pause-and-save-current-frame behaviour applies.
        was_d1_only_block = (
            self.ad_detected and self.blocking_source == "d1"
        )
        # A pause means the block was unwanted: delete any anonymous snapshots
        # queued from it before they can upload (opt-in contribution only).
        self._contrib_retract_on_pause()

        with self._state_lock:
            self.blocking_paused_until = time.time() + duration_seconds
            logger.info(f"[WebUI] Blocking paused for {duration_seconds}s")

        if was_d1_only_block:
            # d1-misclassification path: save the trigger frame + start
            # 5-min d1 cooldown.
            self._handle_d1_false_positive_feedback()
        elif self.frame_capture:
            # Default path: save the current frame as non_ad training data
            # (this is what the user is looking at and signalling "not an ad").
            frame = self.frame_capture.capture()
            self.screenshot_manager.save_non_ad_screenshot(frame)

        # Immediately hide blocking overlay and unmute
        if self.ad_blocker:
            self.ad_blocker.hide()
        if self.audio:
            self.audio.unmute()

        # ad_blocker.hide() will have set state=idle; override with paused
        # so the LED visually distinguishes "user-paused" from "running clean".
        self._set_led_state('paused')

    def _handle_d1_false_positive_feedback(self):
        """User paused during a d1-only block — treat as explicit
        misclassification feedback.

        Two actions:
          1. Save the frame that most-recently caused d1 to verdict AD
             (cached in `last_d1_ad_frame` by d1 dispatch loop) to
             screenshots/non_ads/. This becomes training data showing
             content that should NOT be classified as an ad.
          2. Set `d1_paused_until = now + D1_FALSE_POSITIVE_COOLDOWN`
             (5 min). d1 dispatch loop skips inference entirely while
             paused, so the same misclassified content can't immediately
             re-trigger if the user resumes blocking before the cooldown
             expires. OCR keeps running normally.

        Falls back to the current frame if no d1-AD frame was cached
        (vanishingly rare — would mean the block fired without any
        is_ad=True d1 verdict, which shouldn't happen).
        """
        now = time.time()
        cooldown_seconds = self.D1_FALSE_POSITIVE_COOLDOWN

        with self._state_lock:
            self.d1_paused_until = now + cooldown_seconds
            # Clear d1 state so a fresh evaluation happens after cooldown
            self.d1_ad_detected = False
            self.d1_decision_history.clear()
            self.d1_no_ad_count = 0
            # Snapshot the frame we'll save (under the lock so the
            # dispatch loop can't overwrite it mid-read).
            frame_to_save = self.last_d1_ad_frame
            # frame_age is only meaningful if we actually have a timestamp.
            # Tests can seed `last_d1_ad_frame` without setting the time,
            # which would produce a bogus 56-year "age" in the log line.
            frame_age = (
                now - self.last_d1_ad_frame_time
                if frame_to_save is not None and self.last_d1_ad_frame_time > 0
                else None
            )

        logger.warning(
            f"[Feedback] User paused during d1-only block — treating "
            f"as misclassification. d1 blocking paused for "
            f"{cooldown_seconds:.0f}s ({cooldown_seconds/60:.0f} min)."
        )

        if frame_to_save is not None:
            self.screenshot_manager.save_non_ad_screenshot(frame_to_save)
            age_str = f"{frame_age:.1f}s" if frame_age is not None else "unknown age"
            logger.info(
                f"[Feedback] Saved d1-triggering frame as non_ad "
                f"(frame was {age_str} at pause time)"
            )
        elif self.frame_capture:
            # Fallback: no cached frame, use current. Shouldn't normally
            # happen — log it so we notice if it does.
            logger.warning(
                "[Feedback] No cached d1-trigger frame — falling back "
                "to current frame for non_ad training capture"
            )
            frame = self.frame_capture.capture()
            if frame is not None:
                self.screenshot_manager.save_non_ad_screenshot(frame)

    def is_d1_user_paused(self) -> bool:
        """True if d1 inference is on a user-feedback cooldown."""
        return time.time() < self.d1_paused_until

    def get_d1_pause_remaining(self) -> int:
        """Seconds remaining in d1 user-feedback cooldown."""
        remaining = self.d1_paused_until - time.time()
        return max(0, int(remaining))

    def _display_source(self):
        """Source string for the overlay header: the base blocking_source
        plus an '+asr' suffix when ASR confirmed the active block →
        ocr / ocr+asr / d1 / d1+asr / both / both+asr. blocking_source
        itself stays the base (ocr/d1/both) so all stop-logic equality
        checks are unaffected."""
        src = self.blocking_source
        if src and self.blocking_asr_confirmed and src in ('ocr', 'd1', 'both', 'cadence'):
            return src + '+asr'
        return src

    _SOURCE_LABELS = {
        'ocr': 'OCR', 'd1': 'd1', 'both': 'OCR+d1',
        'ocr+asr': 'OCR+ASR', 'd1+asr': 'd1+ASR', 'both+asr': 'OCR+d1+ASR',
        'cadence': 'Cadence', 'cadence+asr': 'Cadence+ASR',
    }

    def _cadence_break(self) -> bool:
        """A film-rate break in live content is on (src/cadence.py)."""
        cad = getattr(self, 'cadence', None)
        try:
            return bool(cad is not None and cad.break_active)
        except Exception:
            return False

    def _cadence_graphics_gone(self):
        """True / False / None (unknown): the channel's own graphics left the
        screen with the shift to film rate (cadence.ChannelGraphics)."""
        try:
            return self.cadence.graphics_gone
        except Exception:
            return None

    def _cadence_holds(self) -> bool:
        """A break is on and the channel's graphics are not back on screen."""
        return self._cadence_break() and self._cadence_graphics_gone() is not False

    def _on_cadence_change(self, change: str, snap: dict):
        """Log the cadence monitor's transitions (called from its thread)."""
        if change == 'start':
            logger.info(f"[Cadence] Film-rate break in live content: "
                        f"{snap.get('src_fps')} new pictures/s after "
                        f"{snap.get('live_s')}s of live-rate video")
        else:
            logger.info(f"[Cadence] Break over ({snap.get('class')}, "
                        f"{snap.get('src_fps')} new pictures/s)")

    def _note_autonomous(self, what: str):
        """Count an ad ('detected' / 'skipped') in the autonomous session's stats.

        Only while a session is active; never lets a stats error reach the
        detection loop.
        """
        mode = getattr(self, 'autonomous_mode', None)
        try:
            if mode is not None and mode.session_active:
                getattr(mode, f'record_ad_{what}')()
        except Exception as e:
            logger.debug(f"[AutonomousMode] stats update failed: {e}")

    def _display_source_label(self) -> str:
        """Human-readable label for logs / UI, e.g. 'OCR+d1+ASR'."""
        src = self._display_source() or ''
        return self._SOURCE_LABELS.get(src, src.upper())

    def _ocr_log_blocking_tag(self) -> str:
        """Tag for the per-frame `OCR #N` log line: every signal behind the
        active block right now, e.g. ' [BLOCKING OCR+d1+ASR]'. ASR is named once
        it has confirmed the block (it usually does a few seconds in), the same
        rule as the overlay label; it used to be left out of this tag entirely."""
        if not self.ad_detected:
            return ""
        if self.static_blocking_suppressed:
            return " [AD DETECTED - STATIC SUPPRESSED]"
        parts = [name for name, on in (("OCR", self.ocr_ad_detected),
                                       ("d1", self.d1_ad_detected),
                                       ("Cadence", self._cadence_break()),
                                       ("ASR", self.blocking_asr_confirmed)) if on]
        return f" [BLOCKING {'+'.join(parts)}]" if parts else ""

    def _audio_quiet_seconds(self):
        """Seconds the HDMI input has been silent, or None (unknown/disabled).

        Setting `block_requires_audio` (default on) turns the audio gate on.
        """
        if not (getattr(self, '_system_settings', None) or {}).get('block_requires_audio', True):
            return None
        return self._input_quiet_seconds()

    def _sound_gate_quiet_seconds(self):
        """Like _audio_quiet_seconds, for setting `block_only_with_sound`
        (default on): the gate for EVERY detection, OCR included.

        Web pages in the streaming stick's browser carry ads OCR can read
        ("Sponsored", "Ad"), and blocking the whole screen there made the
        browser impossible to use. A silent screen isn't an ad playing, so
        with this on nothing blocks without sound. The trade-off: silent ad
        cards (frozen end cards, static image ads) aren't blocked either --
        the reason block_requires_audio was narrowed to d1-alone on 10-19.
        """
        if not (getattr(self, '_system_settings', None) or {}).get('block_only_with_sound', True):
            return None
        return self._input_quiet_seconds()

    def _input_quiet_seconds(self):
        """Seconds the HDMI input has been silent, or None when unknown."""
        audio = getattr(self, 'audio', None)
        if audio is None or not hasattr(audio, 'seconds_since_audible'):
            return None
        try:
            quiet = audio.seconds_since_audible()
        except Exception:
            return None
        return float(quiet) if isinstance(quiet, (int, float)) else None

    def _asr_verdict(self, window_s: float = None) -> str:
        """Return ASR's current verdict on whether audio sounds like an ad.

        Returns one of:
          'confirm' — marketing language was heard in the rolling 8s window
          'veto'    — clear show dialog with no markers; suppress d1-alone
          'unknown' — no ASR signal yet (cold start, music only, ASR disabled)

        Always returns 'unknown' when ASR is unavailable so blocking
        decisions degrade gracefully on installs without faster-whisper.
        """
        if self.asr is None:
            return 'unknown'
        try:
            return self.asr.verdict(window_s) if window_s else self.asr.verdict()
        except Exception as e:
            logger.debug(f"ASR verdict error: {e}")
            return 'unknown'

    def resume_blocking(self):
        """Resume ad blocking immediately."""
        with self._state_lock:
            self.blocking_paused_until = 0
            logger.info("[WebUI] Blocking resumed")

        # Re-evaluate current state
        self._update_blocking_state()
        # Don't override an active block — only return to baseline if we
        # weren't blocking when the user clicked resume.
        if not self.blocking_active:
            self._set_led_state(self._baseline_led_state())

    def is_blocking_paused(self) -> bool:
        """Check if blocking is currently paused."""
        return time.time() < self.blocking_paused_until

    def get_pause_remaining(self) -> int:
        """Get seconds remaining in pause, or 0 if not paused."""
        remaining = self.blocking_paused_until - time.time()
        return max(0, int(remaining))

    def park_display_for_tv_off(self) -> bool:
        """The TV has been off for a while: stop decoding video for it.

        Called by the health monitor (DISPLAY_PARK_AFTER_S). Tears down the
        display pipeline and arms the display retry loop, which polls sysfs
        (free) and brings the pipeline back up -- DPMS reinit and audio
        re-prepare included -- when a TV is connected. Ad blocking, OCR, d1,
        ASR and audio keep running; they don't use this pipeline.
        """
        ab = getattr(self, 'ad_blocker', None)
        if ab is None or not hasattr(ab, 'park') or not self.display_connected:
            return False
        if self._any_hdmi_output_connected():
            return False          # the TV came back meanwhile
        if not ab.park():
            return False
        self.display_connected = False
        self.display_error = "TV off - display pipeline paused until a TV is connected"
        self._start_display_retry_loop()
        return True

    def notify_hdmi_reconnect(self):
        """Called by the health monitor when the TV output reconnects."""
        self.hdmi_reconnect_time = time.time()
        # A display just arrived: match the audio delay to it now rather than
        # at the next 5-minute calibration (it may be a different display,
        # with its own EDID latency and learned offset).
        if getattr(self, 'audio', None) is not None and hasattr(self.audio, 'request_calibration'):
            self.audio.request_calibration(3.0)
        logger.info(
            f"[Minus] HDMI reconnect recorded; ad blocking suppressed for "
            f"{self.HDMI_RECONNECT_GRACE_SECONDS:.0f}s"
        )
        if hasattr(self, '_wake_source_after_tv_on'):
            threading.Thread(target=self._wake_source_after_tv_on,
                             name='tv-on-wake', daemon=True).start()

    # The TV may wake the source itself over CEC; give it this long first.
    TV_ON_WAKE_DELAY_S = 6.0

    def _wake_source_after_tv_on(self, delay_s=None):
        """The TV just came on: wake a sleeping Fire TV / Google TV.

        Turning the TV on doesn't wake a Fire TV that has gone to sleep, so
        the viewer got NO SIGNAL until they found its remote (2 min 16 s on
        2026-12-19 and 12-20). Autonomous mode already wakes it with Home
        (_wake_sleeping_source); do the same here. Only with no HDMI signal
        after a short wait, and not if the device says it is awake (a Google
        TV switching modes drops the signal while awake). Returns True if
        Home was sent.
        """
        time.sleep(self.TV_ON_WAKE_DELAY_S if delay_s is None else delay_s)
        if not getattr(self, '_hdmi_signal_lost', False):
            return False
        try:
            if self._get_configured_device_type() not in ('fire_tv', 'google_tv'):
                return False
            ctrl = getattr(self, 'fire_tv_controller', None)
            if not ctrl or not ctrl.is_connected():
                return False
            is_awake = getattr(ctrl, 'is_awake', None)
            if callable(is_awake) and is_awake() is True:
                logger.info("[Minus] TV on with no signal, but the source says it is awake "
                            "- not sending Home")
                return False
            logger.info("[Minus] TV on and the source is asleep - sending Home to wake it")
            return bool(ctrl.send_command('home'))
        except Exception as e:
            logger.warning(f"[Minus] Could not wake the source: {e}")
            return False

    def is_in_hdmi_reconnect_grace(self) -> bool:
        """True if we're within the post-reconnect grace window."""
        if not self.hdmi_reconnect_grace_enabled:
            return False
        if self.hdmi_reconnect_time <= 0:
            return False
        return (time.time() - self.hdmi_reconnect_time) < self.HDMI_RECONNECT_GRACE_SECONDS

    def get_hdmi_reconnect_grace_remaining(self) -> int:
        """Seconds left in the HDMI reconnect grace window (0 if inactive)."""
        if not self.is_in_hdmi_reconnect_grace():
            return 0
        remaining = self.HDMI_RECONNECT_GRACE_SECONDS - (time.time() - self.hdmi_reconnect_time)
        return max(0, int(remaining))

    def add_detection(self, source: str, texts: list, matched_keywords: list = None):
        """Add a detection to history for web UI display."""
        from datetime import datetime
        self.detection_history.append({
            'time': datetime.now().strftime('%H:%M:%S'),
            'timestamp': time.time(),
            'source': source,
            'texts': texts[:5] if texts else [],  # Limit to first 5 texts
            'keywords': [kw for kw, _ in matched_keywords] if matched_keywords else [],
        })

    def ad_clock_snapshot(self) -> dict:
        """Ad-countdown state for /api/status, so the signal is observable.

        Counters plus the live tracker view, so a monitor can tell whether
        the clock is parsing anything, holding blocks, or being overridden by
        a pause -- rather than inferring it from block timings.
        """
        out = dict(getattr(self, 'ad_clock_stats', {}) or {})
        out['enabled'] = getattr(self, 'AD_COUNTDOWN_ENABLED', False)
        try:
            if getattr(self, 'ad_countdown', None) is not None:
                out.update(self.ad_countdown.status())
        except Exception:
            pass
        return out

    def get_status_dict(self) -> dict:
        """Get current status as dictionary for web API."""
        # Get health status if available
        health_status = None
        if self.health_monitor:
            try:
                health_status = self.health_monitor.get_status()
            except Exception:
                pass

        # Get FPS from ad_blocker (display pipeline) if available
        fps_display = 0
        if self.ad_blocker:
            try:
                fps_display = self.ad_blocker.get_fps() or 0
            except Exception:
                pass

        # From ustreamer: capture = the HDMI input rate (set by the source,
        # e.g. 60), stream = what Minus puts out (the source rate, or 30 while
        # the thermal governor caps capture).
        fps_capture = 0
        fps_stream = 0
        try:
            import urllib.request
            import json
            url = "http://localhost:9090/state"
            with urllib.request.urlopen(url, timeout=1.0) as response:
                result = json.loads(response.read().decode('utf-8')).get('result', {})
            source = result.get('source', {})
            fps_capture = source.get('captured_fps', 0)
            clients = (result.get('stream', {}) or {}).get('clients_stat', {}) or {}
            if clients:
                fps_stream = max(c.get('fps', 0) for c in clients.values())
            else:
                # Nobody is streaming: report the rate the stream would run at.
                # The cap is the thermal one (_capture_fps_cap, 0 = source
                # rate).
                cap = getattr(self, '_capture_fps_cap', 0) or 0
                fps_stream = min(fps_capture, cap) if cap else fps_capture
        except Exception:
            pass

        # fps = display fps if a TV is attached, else the stream output rate
        fps = fps_display if fps_display > 0 else fps_stream
        fps_source = 'display' if fps_display > 0 else 'stream'

        uptime = int(time.time() - self.start_time)

        # Check if blocking is active (either via detection or test mode)
        is_blocking = (self.ad_detected and not self.is_blocking_paused() and not self.static_blocking_suppressed)
        # Also check if ad_blocker is directly visible (test mode)
        if self.ad_blocker and self.ad_blocker.is_visible:
            is_blocking = True

        return {
            # Blocking state
            'blocking': is_blocking,
            'blocking_source': self.blocking_source,
            'blocking_source_display': self._display_source(),
            'paused': self.is_blocking_paused(),
            'pause_remaining': self.get_pause_remaining(),
            'd1_user_paused': self.is_d1_user_paused(),
            'd1_user_pause_remaining': self.get_d1_pause_remaining(),
            'asr_verdict': self._asr_verdict(),
            # Seconds the HDMI input has been silent (None = unknown or the
            # audio gate is off) -- what block_requires_audio acts on.
            'audio_quiet_s': (None if self._audio_quiet_seconds() is None
                              else round(self._audio_quiet_seconds(), 1)),
            'asr': (self.asr.get_status() if self.asr is not None else
                    {'available': False, 'enabled': False, 'running': False}),
            'cadence': (self.cadence.snapshot() if getattr(self, 'cadence', None) is not None
                        else {'available': False}),
            'hdmi_reconnect_grace': self.is_in_hdmi_reconnect_grace(),
            'hdmi_reconnect_grace_remaining': self.get_hdmi_reconnect_grace_remaining(),
            'thermal_degraded': self.thermal_degraded,
            'encode_scale': getattr(self, '_encode_scale_running', 'passthrough'),
            'capture_fps_cap': getattr(self, '_capture_fps_cap', 0) or None,   # None = source rate
            'ad_clock': self.ad_clock_snapshot(),
            'thermal': (self.thermal_monitor.get_status() if self.thermal_monitor
                        else {'degraded': False, 'temp_c': None,
                              'throttled': False, 'forced': None}),
            'static_suppressed': self.static_blocking_suppressed,

            # Detection counts
            'ocr_detected': self.ocr_ad_detected,
            'd1_detected': self.d1_ad_detected,
            'ocr_frame_count': self.frame_count,
            'd1_frame_count': self.d1_frame_count,
            'total_detections': self.screenshot_manager.ads_count if self.screenshot_manager else 0,

            # System status
            'fps': fps,
            'fps_capture': fps_capture,
            'fps_stream': fps_stream,
            'fps_display': fps_display,
            'fps_source': fps_source,  # 'display' or 'capture' (for backwards compat)
            'uptime': uptime,
            'uptime_str': f"{uptime // 3600}h {(uptime % 3600) // 60}m",
            'hdmi_signal': health_status.hdmi_signal if health_status else True,
            'd1_ready': not self.d1_disabled and (self.d1 is not None and self.d1.is_ready if self.d1 else False),
            'debug': self.debug_overlay_enabled,
            # Old name, still read by the updater on boxes not yet updated:
            # it waits for vlm_ready after the restart and rolls back without it.
            'vlm_ready': not self.d1_disabled and (self.d1 is not None and self.d1.is_ready if self.d1 else False),
            'd1_disabled': self.d1_disabled,
            # False when no decider was created (no d1 model files, --no-d1): the
            # webui shows "d1: Off" instead of "Loading" forever.
            'd1_available': self.d1 is not None,
            'ocr_ready': self.ocr is not None and self.ocr.is_ready,
            'ocr_disabled': getattr(self, 'ocr_disabled', False),
            # Live OCR block for the webui OCR-Live panel (mirrors 'asr').
            # last_ocr_texts is refreshed every OCR frame, so this is the
            # live on-screen text; matched_keywords lists any ad-keyword
            # hits on the current frame (empty on non-ad content).
            'ocr': {
                'ready': self.ocr is not None and self.ocr.is_ready,
                'disabled': getattr(self, 'ocr_disabled', False),
                'detected': self.ocr_ad_detected,
                'frame_count': self.frame_count,
                'last_text': ' | '.join(self.last_ocr_texts or [])[:300],
                'matched_keywords': [kw for kw, _ in (self.last_matched_keywords or [])],
            },
            'display_connected': self.display_connected,
            'display_error': self.display_error,

            # Bandwidth/color format status
            **self._get_bandwidth_status(),

            # Memory/health
            'memory_percent': health_status.memory_percent if health_status else 0,
            'cpu_percent': health_status.cpu_percent if health_status else 0,
            'disk_free_mb': health_status.disk_free_mb if health_status else 0,
            'disk_used_percent': (health_status.disk_used_percent
                                  if health_status else 0),
            'temperature_c': self._get_soc_temperature(),
            'ustreamer_ok': health_status.ustreamer_responding if health_status else True,
            'video_ok': health_status.video_pipeline_ok if health_status else True,

            # Skip status (Fire TV integration)
            'skip_available': self.skip_available,
            'skip_countdown': self.skip_countdown,
            'skip_text': self.last_skip_text,
            'skip_attempted': self.skip_attempted_this_ad,

            # Fire TV status
            'fire_tv_connected': self.fire_tv_controller is not None and self.fire_tv_controller.is_connected() if self.fire_tv_controller else False,
            'fire_tv_setup_state': self.fire_tv_setup.state if self.fire_tv_setup else None,

            # Roku status
            'roku_connected': self.roku_controller is not None and self.roku_controller.is_connected() if self.roku_controller else False,

            # Device-aware remote status
            'remote_connected': self._is_remote_connected(),
            'remote_device_type': self._get_configured_device_type(),
        }

    def _get_soc_temperature(self):
        """Hottest RK3588 thermal zone in °C (soc/bigcore/littlecore/center/gpu/npu).

        Max across zones: the UI badge answers "how hot is the unit", and the
        throttle trip (~85°C) fires on whichever zone gets there first.
        Returns None if sysfs is unreadable so the UI can show '--'.
        """
        temps = []
        try:
            for zone in glob.glob('/sys/class/thermal/thermal_zone*/temp'):
                try:
                    with open(zone) as f:
                        temps.append(int(f.read().strip()) / 1000.0)
                except (OSError, ValueError):
                    continue
        except Exception:
            return None
        return round(max(temps), 1) if temps else None

    def _get_bandwidth_status(self) -> dict:
        """Get HDMI bandwidth/color format status for API."""
        if self.ad_blocker:
            try:
                return self.ad_blocker.get_bandwidth_status()
            except Exception:
                pass
        return {
            'color_format': None,
            'color_format_value': None,
            'bandwidth_fallback_applied': False,
            'bandwidth_fallback_attempted': False,
        }

    def _is_remote_connected(self) -> bool:
        """Check if the configured remote device is connected."""
        device_type = self._get_configured_device_type()
        if device_type in ('fire_tv', 'google_tv'):
            return self.fire_tv_controller is not None and self.fire_tv_controller.is_connected() if self.fire_tv_controller else False
        elif device_type == 'roku':
            return self.roku_controller is not None and self.roku_controller.is_connected() if self.roku_controller else False
        return False

    def _get_configured_device_type(self) -> str:
        """Get the configured device type."""
        try:
            from src.device_config import get_device_config_manager
            manager = get_device_config_manager()
            return manager.config.device_type
        except:
            return 'none'

    def _compare_frames(self, frame, prev_frame):
        """Compare two frames and return normalized mean difference (0-1)."""
        if frame is None or prev_frame is None:
            return 1.0

        try:
            curr = cv2.resize(frame, (160, 90))
            prev = cv2.resize(prev_frame, (160, 90))
            curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
            prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
            diff = cv2.absdiff(curr_gray, prev_gray)
            return diff.mean() / 255.0
        except Exception:
            return 1.0

    def _idle_backoff_sleep(self, skip_count: int, base_sleep: float) -> float:
        """Inter-capture sleep while the screen is frozen.

        Returns base_sleep for the first IDLE_BACKOFF_AFTER consecutive
        skips (so brief static stretches behave exactly as before), then
        doubles per skip up to IDLE_BACKOFF_MAX_S. The caller resets
        skip_count to 0 on any scene change, so backoff collapses the
        instant anything moves.
        """
        if skip_count <= self.IDLE_BACKOFF_AFTER:
            return base_sleep
        # Clamp the exponent: skip counters are reset by the caller but a
        # long-lived freeze can push them arbitrarily high, and 2**N
        # overflows float conversion well before that matters.
        over = min(skip_count - self.IDLE_BACKOFF_AFTER, 20)
        return min(base_sleep * (2 ** over), self.IDLE_BACKOFF_MAX_S)

    def _static_resume_into_live_ad(self, now=None) -> bool:
        """After a still stretch, is the block on and the ad's own UI (a
        strong keyword: Hulu's "Ad" + timer, "Skip in", ...) just read? Then
        the screen resumed into the next ad, and the block is not stale."""
        now = time.time() if now is None else now
        return bool(self.ad_detected and
                    now - self.last_strong_ad_time < self.STRONG_AD_HOLD_SECONDS)

    def _unchanged_silent_ad(self, counter, changed, prev_had_ad) -> bool:
        """Count unchanged frames of an ad that nothing is blocking while
        the input is silent (a paused ad); True once there have been more
        than UNCHANGED_AD_FRAMES_BEFORE_SKIP of them in a row, meaning the
        caller may skip this frame like any unchanged one."""
        quiet = self._input_quiet_seconds()
        if (changed or self.ad_detected or not prev_had_ad
                or quiet is None or quiet < self.AUDIO_GATE_START_QUIET_S):
            setattr(self, counter, 0)
            return False
        n = getattr(self, counter, 0) + 1
        setattr(self, counter, n)
        return n > self.UNCHANGED_AD_FRAMES_BEFORE_SKIP

    def is_scene_changed(self, frame):
        """Check if scene changed (should run OCR)."""
        if self.prev_frame is None:
            return True
        return self._compare_frames(frame, self.prev_frame) > self.scene_change_threshold

    def is_d1_scene_changed(self, frame):
        """Check if scene changed (should run d1)."""
        if self.d1_prev_frame is None:
            return True
        return self._compare_frames(frame, self.d1_prev_frame) > self.scene_change_threshold

    D1_CORROBORATE_CONFIDENCE = 0.95
    D1_CORROBORATE_MAX_AGE_S = 3.0

    def _d1_recent_confident_ad(self, now: float = None) -> bool:
        """d1's latest verdict is a near-certain AD from the last few seconds.

        Corroboration for an OCR keyword that would otherwise wait a second
        frame (bare 'sponsored', 'order now', ...). d1_ad_detected alone
        didn't count it: the sliding window still held the show's NO-AD votes,
        so a Fanatics ad with d1 at p>=0.99 from its first frame and OCR
        reading 'Sponsored' on alternate frames blocked ~6 s late (minus,
        2026-10-30 19:04). Needs both signals on the same moment, so a 1-frame
        OCR artifact still needs d1 to be wrong too, at >=0.95.
        """
        hist = getattr(self, 'd1_decision_history', None)
        if not hist:
            return False
        ts, is_ad, conf = hist[-1][0], hist[-1][1], (hist[-1][2] if len(hist[-1]) > 2 else 0.0)
        now = time.time() if now is None else now
        return (bool(is_ad) and conf >= self.D1_CORROBORATE_CONFIDENCE
                and now - ts <= self.D1_CORROBORATE_MAX_AGE_S)

    def _add_d1_decision(self, is_ad: bool, confidence: float = 0.75):
        """Add a d1 decision to the sliding window history with confidence."""
        now = time.time()
        self.d1_decision_history.append((now, is_ad, confidence))

        # Prune old decisions outside the window
        cutoff = now - self.d1_history_window
        self.d1_decision_history = [
            entry for entry in self.d1_decision_history
            if entry[0] >= cutoff
        ]

    def _transition_hold_active(self, is_transition: bool) -> bool:
        """Whether to hold a block through a 'transition' frame.

        Only bridges a BRIEF inter-ad gap. `_is_transition_frame` also
        fires on benign uniform content (dark lofi music videos), which
        would otherwise freeze the no-ad counters forever and prevent
        recovery. Cap the continuous hold at TRANSITION_HOLD_MAX_SECONDS;
        past that, treat frames normally so the block can stop.
        Shared by the OCR and d1 loops (a real gap both see resets/extends
        the same window); reset on any non-transition / ad frame.
        """
        if not is_transition:
            self.transition_hold_start = 0.0
            return False
        now = time.time()
        if self.transition_hold_start == 0.0:
            self.transition_hold_start = now
        return (now - self.transition_hold_start) <= self.TRANSITION_HOLD_MAX_SECONDS

    def _is_transition_frame(self, frame, threshold=15, black_threshold=30, uniformity_threshold=0.95) -> tuple:
        """
        Detect if a frame is a transition screen (mostly black or single solid color).

        These frames often appear between ads or between an ad and content.
        When blocking, we should hold through these rather than unblocking.

        Args:
            frame: BGR image (numpy array)
            threshold: Max std dev to consider "uniform" color
            black_threshold: Max brightness to consider "black"
            uniformity_threshold: Min fraction of pixels that must be similar

        Returns:
            (is_transition, reason) - reason is 'black', 'solid_color', or None
        """
        try:
            import numpy as np

            if frame is None or frame.size == 0:
                return False, None

            # Convert to grayscale for analysis
            if len(frame.shape) == 3:
                gray = np.mean(frame, axis=2)
            else:
                gray = frame

            mean_brightness = np.mean(gray)
            std_brightness = np.std(gray)

            # Check if mostly black (common ad transition)
            if mean_brightness < black_threshold and std_brightness < threshold:
                return True, 'black'

            # Check if solid/uniform color (fade transitions)
            if std_brightness < threshold:
                return True, 'solid_color'

            # Check if most pixels are very similar (near-uniform with minor noise)
            median_val = np.median(gray)
            similar_pixels = np.sum(np.abs(gray - median_val) < 20) / gray.size
            if similar_pixels > uniformity_threshold:
                return True, 'uniform'

            return False, None

        except Exception as e:
            logger.debug(f"Transition detection error: {e}")
            return False, None

    def _current_min_blocking_duration(self) -> float:
        """Compute the dynamic minimum blocking duration for the current ad.

        Consecutive ads shorten the floor so we don't hold the block longer than
        the ad itself. Index 0 is the first ad of a sequence, index N is the
        (N+1)th consecutive ad. Floor depends on whether OCR+d1 both agree
        (slightly longer — 1.5s — because d1's cycle is slower and we don't
        want to unblock before it confirms) or OCR alone (1.0s).

        When falloff is disabled via the settings toggle, the base 3.0s is held
        regardless of how many ads fired in a row.
        """
        # d1-only false blocks are the frustrating case — let them clear
        # as soon as d1 says no-ad (D1_STOP_THRESHOLD), not after the
        # 3.0s base. Applied regardless of the falloff toggle.
        if self.blocking_source == "d1":
            return self.MIN_BLOCKING_DURATION_FLOOR_D1
        if not self.block_falloff_enabled:
            return self.MIN_BLOCKING_DURATION_BASE
        floor = (
            self.MIN_BLOCKING_DURATION_FLOOR_BOTH
            if self.blocking_source == "both"
            else self.MIN_BLOCKING_DURATION_FLOOR_OCR
        )
        duration = self.MIN_BLOCKING_DURATION_BASE - self.consecutive_ad_count * self.MIN_BLOCKING_DURATION_STEP
        return max(duration, floor)

    def _d1_ad_mean_confidence(self) -> float:
        """Mean confidence of the AD decisions in the sliding window (0 if none)."""
        try:
            cutoff = time.time() - self.d1_history_window
            confs = [e[2] if len(e) == 3 else 0.75
                     for e in self.d1_decision_history if e[0] >= cutoff and e[1]]
            return sum(confs) / len(confs) if confs else 0.0
        except Exception:
            return 1.0      # unknown: don't let this check hold a block back

    def _get_d1_agreement(self) -> tuple:
        """
        Calculate d1 agreement percentage from sliding window using confidence-weighted votes.

        High-confidence decisions count more than low-confidence ones.

        Returns:
            (ad_ratio, no_ad_ratio, total_decisions)
            - ad_ratio: confidence-weighted fraction of 'ad' decisions (0.0-1.0)
            - no_ad_ratio: confidence-weighted fraction of 'no-ad' decisions (0.0-1.0)
            - total_decisions: number of decisions in window
        """
        if not self.d1_decision_history:
            return 0.0, 0.0, 0

        now = time.time()
        cutoff = now - self.d1_history_window

        # Filter to recent decisions (handle both old and new tuple formats)
        recent = []
        for entry in self.d1_decision_history:
            if entry[0] >= cutoff:
                if len(entry) == 3:
                    recent.append(entry)  # (time, is_ad, confidence)
                else:
                    # Legacy format without confidence - use default 0.75
                    recent.append((entry[0], entry[1], 0.75))

        if not recent:
            return 0.0, 0.0, 0

        total = len(recent)

        # Confidence-weighted voting
        ad_weight = sum(conf for _, is_ad, conf in recent if is_ad)
        no_ad_weight = sum(conf for _, is_ad, conf in recent if not is_ad)
        total_weight = ad_weight + no_ad_weight

        if total_weight == 0:
            return 0.0, 0.0, total

        return ad_weight / total_weight, no_ad_weight / total_weight, total

    def _should_d1_start_blocking(self) -> bool:
        """
        Determine if d1 should trigger blocking based on sliding window agreement.

        Uses hysteresis: if we're NOT currently blocking, we need higher agreement to START.
        """
        ad_ratio, _, total = self._get_d1_agreement()

        if total < self.d1_min_decisions:
            return False  # Not enough data

        # Check cooldown
        now = time.time()
        if self.d1_cooldown_active:
            time_since_change = now - self.d1_last_state_change
            if time_since_change < self.d1_min_state_duration:
                return False  # Still in cooldown

        # Need strong ad agreement to start. Caller only reaches this function
        # when d1 is acting alone — the OCR-corroborated path at ~line 2778
        # takes an immediate shortcut and bypasses the sliding window entirely.
        threshold = self.d1_start_agreement
        if not self.d1_ad_detected:
            # Not currently detecting - need even stronger evidence to start
            threshold += self.d1_hysteresis_boost
        # Cap so hysteresis + raised base can't push us past what real-world
        # noise allows (a few spurious "no" responses would block triggering forever).
        threshold = min(threshold, self.d1_start_threshold_cap)

        return ad_ratio >= threshold

    def _should_d1_stop_blocking(self) -> bool:
        """
        Determine if d1 should stop blocking based on sliding window agreement.

        Uses hysteresis: if we ARE currently blocking, we need higher agreement to STOP.
        """
        _, no_ad_ratio, total = self._get_d1_agreement()

        if total < self.d1_min_decisions:
            return False  # Not enough data - keep current state

        # Check cooldown
        now = time.time()
        if self.d1_cooldown_active:
            time_since_change = now - self.d1_last_state_change
            if time_since_change < self.d1_min_state_duration:
                return False  # Still in cooldown

        # Need strong no-ad agreement to stop
        threshold = self.d1_stop_agreement
        if self.d1_ad_detected:
            # Currently detecting - need even stronger evidence to stop
            threshold += self.d1_hysteresis_boost

        return no_ad_ratio >= threshold

    # =========================================================================
    # System Settings
    # =========================================================================

    def _schedule_block_reapply(self, delay_s: float = 1.5):
        t = threading.Timer(delay_s, self._reapply_block_after_restart)
        t.daemon = True
        t.start()

    def _reapply_block_after_restart(self):
        try:
            if self.ad_blocker and self.ad_blocker.reapply_block_if_lost():
                logger.info("[Recovery] block re-applied on the restarted ustreamer")
        except Exception as e:
            logger.warning(f"[Recovery] could not re-apply the block: {e}")

    def _init_av_sync(self):
        """Hook the audio delay up to the latency measurements + saved state."""
        a = self.audio
        st = self._system_settings
        a.video_latency_fn = self._measure_video_latency
        a.sync_offsets = dict(st.get('av_sync_offsets') or {})
        if not a.sync_offsets and st.get('av_sync_trim_ms') is not None:
            a.legacy_trim_ms = float(st.get('av_sync_trim_ms') or 0)
        last = st.get('av_sync_last_delay_ms')
        if last is not None:
            # Start where it was last right, not at the old 300 ms, so a
            # restart doesn't play out of sync until the first calibration.
            a.SYNC_BASELINE_MS = float(last)
            a.SYNC_MAX_MS = float(last) + a.SYNC_HEADROOM_MS
        a.on_sync_settings = self._save_av_sync_settings

    def _save_av_sync_settings(self, values: dict):
        changed = {k: v for k, v in values.items() if self._system_settings.get(k) != v}
        if not changed:
            return
        self._system_settings.update(changed)
        self._system_settings.pop('av_sync_trim_ms', None)   # migrated
        self._save_system_settings()

    def _measure_video_latency(self):
        """What av_sync needs: box capture->send ms, source fps, and the
        connected display's own latency + identity from its EDID."""
        import av_sync
        port = self.config.ustreamer_port
        ms = av_sync.measure_ustreamer_ms(port)
        if ms is None:
            return None
        fps = 60.0
        try:
            import json, urllib.request
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/state", timeout=2) as r:
                src = json.load(r).get('result', {}).get('source', {})
            fps = float(src.get('captured_fps') or fps)
        except Exception:
            pass
        display = av_sync.connected_display() or {}
        pipeline_ms = None
        ab = getattr(self, 'ad_blocker', None)
        if ab is not None and hasattr(ab, 'get_display_latency_ms'):
            try:
                pipeline_ms = ab.get_display_latency_ms()
            except Exception:
                pipeline_ms = None
        return {
            'ustreamer_ms': ms, 'source_fps': fps, 'display_pipeline_ms': pipeline_ms,
            'display_id': display.get('id'), 'display_name': display.get('name'),
            'display_video_ms': display.get('video_ms'), 'display_audio_ms': display.get('audio_ms'),
        }

    def set_av_sync_trim(self, trim_ms) -> dict:
        """Owner's A/V trim from Settings: + plays the sound later, - earlier."""
        import av_sync
        trim = av_sync.clamp_trim(trim_ms)
        if not getattr(self, 'audio', None):
            return {'success': False, 'error': 'Audio not initialized', 'trim_ms': trim}
        return self.audio.set_sync_trim(trim)

    def _load_system_settings(self) -> dict:
        """Load system settings from disk."""
        defaults = {
            'd1_preload': True,          # Load d1 at startup (vs wait for HDMI)
            'asr_enabled': True,          # Run faster-whisper ASR confirm/veto for d1-alone blocks
            'block_falloff': True,        # Shorten min-block duration on consecutive ads
            'hdmi_reconnect_grace': True, # Disable ad blocking for 90s after HDMI reconnect
            'block_requires_audio': True, # No block while the input is silent (menus, pauses)
            'block_only_with_sound': True, # ...for ANY detection, OCR too (browsing web pages)
            'cadence_detection': False,   # EXPERIMENTAL: film rate inside live content starts/holds a block.
                                          # Off: a channel change from live TV to a film looks the same
                                          # as a break and blocks the film (src/cadence.py)
            'greyscale_preview': True,    # Desaturate the ad preview window in blocking mode
            'debug_overlay': False,       # Debug mode: technical detail on the TV screens and in the web UI
            'ir_enabled': False,          # Show REI HDMI-switch IR remote in autonomous mode
            'leds_require_display': True, # Only drive the WS2812B strip when HDMI-TX is connected
                                          # (so a powered-off TV in a dark room stays dark)
            'unattended_upgrades': True,  # Debian security updates apply themselves (no auto-reboot,
                                          # video-stack packages blacklisted) — src/unattended_upgrades.py
            # Which replacement-mode kinds are allowed during ad blocks. A
            # list rather than a dict so the web UI can just toggle checkboxes.
            # Valid kinds: 'vocab', 'fact', 'photos'.
            'replacement_modes': ['vocab', 'fact'],
            # Anonymous ad-snapshot contribution (src/contribute.py). OPT-IN:
            # off until the user turns it on in Settings -> Help improve Minus.
            'contribute_snapshots': False,
            # Capture rate ustreamer runs at; 0 = source rate with the thermal
            # 30 fps cap (see _wanted_capture_fps).
            'capture_fps': 30,
            # Lip sync (av_sync.py): learned offset per display (EDID id) and
            # the last delay that was right, so a restart starts there.
            'av_sync_offsets': {},
            'av_sync_last_delay_ms': None,
        }
        try:
            if SYSTEM_SETTINGS_FILE.exists():
                with open(SYSTEM_SETTINGS_FILE) as f:
                    saved = json.load(f)
                # Keep EVERY saved key, not just the ones listed above. Only
                # copying known keys silently dropped anything newer: the A/V
                # trim set in Settings vanished on the next restart and the
                # sound went out of sync again (minus, 2026-10-18).
                if isinstance(saved, dict):
                    # Settings saved before the VLM -> d1 rename (2026-12)
                    for key in [k for k in saved if k.startswith('vlm_')]:
                        saved.setdefault('d1_' + key[4:], saved[key])
                        del saved[key]
                    defaults.update(saved)
                    logger.info(
                        f"Loaded system settings: d1_preload={defaults['d1_preload']}, "
                        f"block_falloff={defaults['block_falloff']}, "
                        f"hdmi_reconnect_grace={defaults['hdmi_reconnect_grace']}, "
                        f"greyscale_preview={defaults['greyscale_preview']}"
                    )
        except Exception as e:
            logger.warning(f"Could not load system settings: {e}")
        return defaults

    def _save_system_settings(self):
        """Save system settings to disk."""
        try:
            with open(SYSTEM_SETTINGS_FILE, 'w') as f:
                json.dump(self._system_settings, f, indent=2)
            logger.info(f"Saved system settings to {SYSTEM_SETTINGS_FILE}")
        except Exception as e:
            logger.warning(f"Could not save system settings: {e}")

    def get_system_settings(self) -> dict:
        """Get current system settings."""
        return self._system_settings.copy()

    def set_d1_preload(self, enabled: bool) -> dict:
        """Set d1 preload preference.

        Args:
            enabled: True to load d1 at startup, False to load when HDMI arrives

        Returns:
            dict with success status and current settings
        """
        self._system_settings['d1_preload'] = enabled
        self._save_system_settings()
        return {'success': True, 'd1_preload': enabled}

    @property
    def d1_preload(self) -> bool:
        """Whether to preload d1 at startup."""
        return self._system_settings.get('d1_preload', True)

    # ── Unattended security upgrades ─────────────────────────────────────
    @property
    def unattended_upgrades_enabled(self) -> bool:
        return bool(self._system_settings.get('unattended_upgrades', True))

    def _apply_unattended_upgrades_setting(self) -> dict:
        """Make apt's periodic config match the persisted setting.

        Runs at startup and on every toggle. Only acts as root with the
        package installed; otherwise reports why (the UI shows the manual
        command) without failing startup.
        """
        from unattended_upgrades import is_root, is_installed, is_enabled, set_enabled, status
        want = self.unattended_upgrades_enabled
        if not is_root():
            return {'success': False, 'error': 'not root', **status()}
        if not is_installed():
            if want:
                logger.warning("[Upgrades] setting is ON but unattended-upgrades is not "
                               "installed — run: sudo apt-get install unattended-upgrades")
            return {'success': False, 'error': 'not installed', **status()}
        if is_enabled() != want or (want and not __import__('unattended_upgrades').policy_present()):
            res = set_enabled(want)
            if not res.get('success'):
                logger.warning(f"[Upgrades] could not apply setting: {res.get('error')}")
            return {**res, **status()}
        return {'success': True, **status()}

    def set_unattended_upgrades(self, enabled: bool) -> dict:
        self._system_settings['unattended_upgrades'] = bool(enabled)
        self._save_system_settings()
        return self._apply_unattended_upgrades_setting()

    def get_unattended_upgrades_status(self) -> dict:
        from unattended_upgrades import status
        return {'setting': self.unattended_upgrades_enabled, **status()}

    @property
    def asr_enabled(self) -> bool:
        """Whether ASR (faster-whisper confirm/veto) is enabled."""
        return self._system_settings.get('asr_enabled', True)

    def set_asr_enabled(self, enabled: bool) -> dict:
        """Enable or disable ASR at runtime and persist the choice.

        ASR is a confirm/veto signal for d1-alone blocks (never blocks
        on its own), so toggling it off only relaxes d1-alone handling
        back to pre-ASR behaviour — OCR/d1 blocking is unaffected.

        Disabling stops the worker (frees the ~250MB model + the
        inference thread); enabling (re)starts it. Takes effect
        immediately and survives restarts.
        """
        enabled = bool(enabled)
        self._system_settings['asr_enabled'] = enabled
        self._save_system_settings()
        if self.asr is not None:
            self.asr.enabled = enabled
            try:
                if enabled and not self.asr.is_running:
                    self.asr.start()
                elif not enabled and self.asr.is_running:
                    self.asr.stop()
            except Exception as e:
                logger.warning(f"ASR {'start' if enabled else 'stop'} failed: {e}")
                return {'success': False, 'error': str(e), 'asr_enabled': enabled}
        return {'success': True, 'asr_enabled': enabled}

    @property
    def block_falloff_enabled(self) -> bool:
        """Whether consecutive-ad min-duration falloff is active."""
        return self._system_settings.get('block_falloff', True)

    @property
    def hdmi_reconnect_grace_enabled(self) -> bool:
        """Whether ad blocking is suppressed for 90s after HDMI reconnect."""
        return self._system_settings.get('hdmi_reconnect_grace', True)

    @property
    def greyscale_preview_enabled(self) -> bool:
        """Whether the ad preview window is desaturated in blocking mode."""
        return self._system_settings.get('greyscale_preview', True)

    @property
    def debug_overlay_enabled(self) -> bool:
        """Debug mode (Settings -> Debug). On: the blocking overlay names its
        detectors and shows stats and the OCR snippet, INITIALIZING lists
        every subsystem, model notices appear on the TV and the web UI shows
        its technical panels. Off (default): plain wording for everyone else."""
        return bool(self._system_settings.get('debug_overlay', False))

    def set_debug_overlay_enabled(self, enabled: bool) -> dict:
        """Toggle the unified debug-overlay flag and persist it.

        Controls three on-screen elements together: the [BLOCKING // ...]
        header, the bottom-left stats dashboard, and the top-right OCR
        trigger snippet. Off hides all three.
        """
        enabled = bool(enabled)
        self._system_settings['debug_overlay'] = enabled
        self._save_system_settings()
        if self.ad_blocker:
            self.ad_blocker.set_debug_overlay_enabled(enabled)
        if not enabled and getattr(self, 'system_notification', None):
            self.system_notification._clear_d1_notice()
        return {'success': True, 'debug_overlay': enabled}

    @property
    def ir_enabled(self) -> bool:
        """Whether the REI HDMI-switch IR remote is exposed in the web UI."""
        return self._system_settings.get('ir_enabled', False)

    def set_ir_enabled(self, enabled: bool) -> dict:
        """Toggle IR remote visibility in the UI. When turning off, also
        releases the PWM if it had been initialized."""
        enabled = bool(enabled)
        self._system_settings['ir_enabled'] = enabled
        self._save_system_settings()
        if not enabled and self.ir_transmitter and self.ir_transmitter.initialized:
            try:
                self.ir_transmitter.shutdown()
            except Exception as e:
                logger.warning(f"IR transmitter shutdown failed: {e}")
        return {'success': True, 'ir_enabled': enabled}

    @property
    def leds_require_display(self) -> bool:
        """Whether the status-LED strip should only drive frames when the
        HDMI-TX display is actually connected. Default True — keeps a
        dark room dark when the TV is powered off."""
        return self._system_settings.get('leds_require_display', True)

    def set_leds_require_display(self, enabled: bool) -> dict:
        self._system_settings['leds_require_display'] = bool(enabled)
        self._save_system_settings()
        return {'success': True, 'leds_require_display': bool(enabled)}

    def _hdmi_signal_present(self) -> bool:
        """Is the HDMI INPUT carrying a picture right now?

        This is the source device's output, not the TV. It goes away when the
        streaming stick powers its HDMI down after being idle, which is
        invisible to ADB -- the device still answers, it just is not driving a
        picture. Autonomous mode needs to know, because with no signal there
        are no frames for it to reason about.
        """
        return not getattr(self, '_hdmi_signal_lost', False)

    def _display_in_use(self) -> bool:
        """Is someone actually watching the TV right now?

        Requires BOTH halves, because either alone is misleading:

        - ``display_connected`` says the display pipeline came up, but it stays
          True until a retry loop eventually notices a real disconnect, so on
          its own it can claim a TV that has since been switched off.
        - the live sysfs probe says the TV is electrically there, but a TV can
          be connected while our pipeline is down (mid-recovery, or failed to
          start), and nothing is being shown then.

        Only when the TV is present AND we are driving it is a person watching
        -- which is exactly when autonomous mode must not be stealing the
        remote. Fails CLOSED (returns False) on any error, so a probe failure
        leaves autonomous mode working as it does today.
        """
        try:
            return bool(self.display_connected) and bool(
                self.is_display_connected_live())
        except Exception:
            return False

    def is_display_connected_live(self) -> bool:
        """Live HDMI-TX presence check (sysfs, no caching).

        ``self.display_connected`` reflects the *display pipeline's* state
        — once the pipeline has come up successfully it stays True until
        a long-running retry loop notices a real disconnect. For the
        LED gate we want a fast yes/no based on the kernel's current
        view of /sys/class/drm, so we route through the health monitor's
        sysfs probe.
        """
        if self.health_monitor is not None:
            try:
                return self.health_monitor._check_hdmi_output_connected()
            except Exception:
                pass
        # Fall back to the cached pipeline-side flag so we never
        # accidentally gate to dark on a flaky probe.
        return self.display_connected

    def set_optimization_setting(self, key: str, enabled: bool) -> dict:
        """Update one of the optimization toggles and persist."""
        allowed = {'block_falloff', 'hdmi_reconnect_grace', 'greyscale_preview',
                   'block_requires_audio', 'block_only_with_sound'}
        if key not in allowed:
            return {'success': False, 'error': f'unknown setting {key}'}
        self._system_settings[key] = bool(enabled)
        self._save_system_settings()
        return {'success': True, key: bool(enabled)}

    def get_replacement_modes(self) -> list:
        """Which replacement-mode kinds the overlay may roll into."""
        modes = self._system_settings.get(
            'replacement_modes', ['vocab', 'fact'])
        allowed = {'vocab', 'fact', 'photos'}
        # Strip any legacy 'haiku' entries silently (kind was removed)
        return [m for m in modes if m in allowed]

    def set_replacement_modes(self, modes: list) -> dict:
        """Persist the user's replacement-mode selection.

        Photos-only IS allowed (the roll in
        ad_blocker._roll_replacement_mode falls back to vocab at runtime
        if the photo pool is empty, so there is no risk of a blank
        overlay). Only a completely empty selection forces ``vocab`` back
        on — the overlay must have *something* to roll.
        """
        allowed = {'vocab', 'fact', 'photos'}
        cleaned = [m for m in (modes or []) if m in allowed]
        if not cleaned:
            cleaned.append('vocab')
        self._system_settings['replacement_modes'] = sorted(set(cleaned))
        self._save_system_settings()
        # Apply immediately: a locked-in kind from the current/last ad break
        # that is now disabled must not survive into the next rotation or
        # the next block (the 30s style-cooldown would otherwise keep
        # serving e.g. facts after the user turned facts off).
        _ad_blocker = getattr(self, 'ad_blocker', None)
        if _ad_blocker and hasattr(_ad_blocker, 'invalidate_replacement_lock'):
            try:
                _ad_blocker.invalidate_replacement_lock()
            except Exception as e:
                logger.warning(f"Failed to invalidate replacement lock: {e}")
        return {'success': True, 'replacement_modes': self._system_settings['replacement_modes']}

    def _load_d1_model(self) -> bool:
        """Load d1 model with retry logic.

        Returns:
            True if d1 loaded successfully, False otherwise
        """
        if not self.d1:
            return False

        # Show loading notification
        if self.system_notification:
            self.system_notification.show_d1_loading()

        d1_loaded = False
        for attempt in range(1, 4):
            logger.info(f"Loading the d1 model ({D1_MODEL_LABEL}, {D1_MODEL_DIR})... attempt {attempt}/3")
            try:
                if self.d1.load_model():
                    logger.info("d1 model loaded successfully")
                    d1_loaded = True
                    break
                else:
                    logger.warning(f"d1 load_model returned False (attempt {attempt}/3)")
            except Exception as e:
                logger.warning(f"d1 load_model error (attempt {attempt}/3): {e}")
            if attempt < 3:
                logger.info("Retrying d1 load in 5 seconds...")
                time.sleep(5)

        if d1_loaded:
            # Show success notification (auto-hides after 5s)
            if self.system_notification:
                self.system_notification.show_d1_ready()
        else:
            logger.error("d1 failed after 3 attempts - continuing without d1")
            self.d1 = None
            # Show failure notification (auto-hides after 8s)
            if self.system_notification:
                self.system_notification.show_d1_failed()

        return d1_loaded

    def _first_match_for_overlay(self):
        """Return ``(keyword, snippet)`` for the most recent OCR match, or ''.

        Picked up by the blocking overlay's top-right "(Ad) 0:30 left" hint.
        Returns '' for d1-only blocks or if OCR hasn't matched yet — the
        ad_blocker preserves any prior snippet across empty values.
        """
        if not self.last_matched_keywords:
            return ''
        try:
            kw, snippet = self.last_matched_keywords[0]
            return (kw, snippet)
        except (TypeError, ValueError):
            return ''

    def _hdmi_audio_present(self) -> bool:
        """Check if HDMI-IN is currently receiving audio from the source device.

        Uses v4l2-ctl on the capture device, which reports the HDMI audio island
        state independently of our playback pipeline — so it works even when the
        display is disconnected and our alsasink can't open.

        Cached for 2s because the subprocess call adds latency.

        Returns True if audio is present on the HDMI input, False otherwise.
        Defaults to True on error (fail-open: don't suppress real ads).
        """
        now = time.time()
        if (self._hdmi_audio_present_cache is not None and
                now - self._hdmi_audio_present_cache_time < 2.0):
            return self._hdmi_audio_present_cache
        try:
            result = subprocess.run(
                ['v4l2-ctl', '-d', self.device, '--get-ctrl', 'audio_present'],
                capture_output=True, text=True, timeout=0.5
            )
            present = 'audio_present: 1' in result.stdout
        except Exception:
            present = True
        self._hdmi_audio_present_cache = present
        self._hdmi_audio_present_cache_time = now
        return present

    def check_hdmi_signal(self):
        """Check HDMI signal and return resolution."""
        try:
            result = subprocess.run(
                ['v4l2-ctl', '-d', self.device, '--query-dv-timings'],
                capture_output=True, text=True
            )

            if result.returncode != 0:
                return None

            width = height = fps = 0
            for line in result.stdout.split('\n'):
                if 'Active width:' in line:
                    width = int(line.split(':')[1].strip())
                elif 'Active height:' in line:
                    height = int(line.split(':')[1].strip())
                elif 'frames per second' in line:
                    match = re.search(r'\((\d+\.?\d*) frames', line)
                    if match:
                        fps = float(match.group(1))

            if width and height:
                self._last_signal_info = (width, height, fps)
                return (width, height, fps)
        except Exception as e:
            logger.error(f"Signal check error: {e}")

        return None

    def _boot_status_lines(self):
        """(state, name, detail) lines for the INITIALIZING screen
        (src/boot_screen.py InitializingScreen): what is up while Minus
        brings up the picture. state: ok / wait / off / fail / pending.
        Debug off: three plain lines (picture, sound, ad blocker), no model
        or device names."""
        if not self.debug_overlay_enabled:
            return self._boot_status_lines_simple()
        lines = []
        sig = getattr(self, '_last_signal_info', None)
        if sig:
            w, h, fps = sig
            fmt = getattr(self, '_detected_format', '') or ''
            lines.append(('ok', 'HDMI input', f"{w}x{h} @ {round(fps)}  {fmt}".strip()))
        else:
            lines.append(('wait', 'HDMI input', 'waiting for a picture'))

        us = getattr(self, 'ustreamer_process', None)
        if us is not None and us.poll() is None:
            lines.append(('ok', 'ustreamer', 'MJPEG / MPP encoder'))
        else:
            lines.append(('wait', 'ustreamer', 'starting'))

        audio = getattr(self, 'audio', None)
        if audio is None:
            lines.append(('off', 'audio', 'not available'))
        elif getattr(audio, 'is_running', False):
            lines.append(('ok', 'audio', f"{getattr(audio, 'capture_device', '?')} -> "
                                         f"{getattr(audio, 'playback_device', '?')}"))
        else:
            lines.append(('pending', 'audio', 'waiting'))

        ocr = getattr(self, 'ocr', None)
        ocr_ver = os.environ.get('MINUS_OCR_MODEL_VERSION', 'v6').lower()
        if ocr is None:
            lines.append(('off', 'OCR', 'not available'))
        elif getattr(ocr, 'is_ready', False):
            lines.append(('ok', 'OCR', f"PP-OCR{ocr_ver}  NPU"))
        else:
            lines.append(('wait', 'OCR', 'loading'))

        d1 = getattr(self, 'd1', None)
        if d1 is None:
            lines.append(('off', 'd1', 'no model files' if not d1_model_present() else 'off'))
        elif getattr(self, 'd1_disabled', False):
            lines.append(('off', 'd1', 'disabled'))
        elif getattr(d1, 'is_ready', False):
            lines.append(('ok', 'd1', f"{D1_MODEL_LABEL}  NPU"))
        else:
            lines.append(('wait', 'd1', f"loading {D1_MODEL_LABEL}"))

        asr = getattr(self, 'asr', None)
        if asr is None:
            lines.append(('off', 'ASR', 'not available'))
        elif not getattr(asr, 'is_running', False):
            lines.append(('pending', 'ASR', 'waiting for audio'))
        elif asr._worker_alive():
            lines.append(('ok', 'ASR', str(getattr(asr, 'model_label', 'ready'))[:34]))
        else:
            lines.append(('wait', 'ASR', 'loading'))
        return lines

    def _boot_status_lines_simple(self):
        lines = []
        if getattr(self, '_last_signal_info', None):
            lines.append(('ok', 'Picture', 'connected'))
        else:
            lines.append(('wait', 'Picture', 'waiting for your device'))

        audio = getattr(self, 'audio', None)
        if audio is not None and getattr(audio, 'is_running', False):
            lines.append(('ok', 'Sound', 'on'))
        elif audio is not None:
            lines.append(('pending', 'Sound', 'starting'))

        # The ad blocker is ready once what is going to load has loaded
        ocr = getattr(self, 'ocr', None)
        d1 = getattr(self, 'd1', None)
        loading = ((ocr is not None and not getattr(ocr, 'is_ready', False))
                   or (d1 is not None and not getattr(self, 'd1_disabled', False)
                       and not getattr(d1, 'is_ready', False)))
        if ocr is None and d1 is None:
            lines.append(('off', 'Ad blocker', 'not available'))
        elif loading:
            lines.append(('wait', 'Ad blocker', 'getting ready'))
        else:
            lines.append(('ok', 'Ad blocker', 'ready'))
        return lines

    def _init_v4l2_device(self):
        """Initialize V4L2 device with proper DV timings before starting ustreamer.

        The RK3588 HDMI-RX driver requires DV timings to be set before format
        configuration. Without this, some HDMI sources fail with format mismatch errors.
        """
        try:
            # Step 1: Query current DV timings from the source
            logger.info(f"Querying DV timings from {self.device}...")
            result = subprocess.run(
                ['v4l2-ctl', '-d', self.device, '--query-dv-timings'],
                capture_output=True, text=True, timeout=5
            )

            if result.returncode != 0:
                logger.warning(f"Failed to query DV timings: {result.stderr}")
                return False

            # Parse resolution from output for logging
            width = height = 0
            for line in result.stdout.split('\n'):
                if 'Active width:' in line:
                    width = int(line.split(':')[1].strip())
                elif 'Active height:' in line:
                    height = int(line.split(':')[1].strip())

            logger.info(f"Detected input: {width}x{height}")

            # Step 2: Set the DV timings from query (this is the critical step)
            logger.info("Setting DV timings on device...")
            result = subprocess.run(
                ['v4l2-ctl', '-d', self.device, '--set-dv-bt-timings', 'query'],
                capture_output=True, text=True, timeout=5
            )

            if result.returncode != 0:
                logger.warning(f"Failed to set DV timings: {result.stderr}")
                return False

            # Give the driver time to stabilize after timing change
            time.sleep(0.3)

            # Step 3: Set pixel format to NV12 for MPP encoder compatibility
            # The RK3588 MPP hardware JPEG encoder only supports NV12 format.
            # Different HDMI sources may output different formats (NV24, NV16, etc.)
            # but we need to request NV12 specifically for the MPP encoder to work.
            logger.info("Setting pixel format to NV12 (required for MPP encoder)...")
            result = subprocess.run(
                ['v4l2-ctl', '-d', self.device, '--set-fmt-video', 'pixelformat=NV12'],
                capture_output=True, text=True, timeout=5
            )

            if result.returncode != 0:
                # Not fatal - but encoding will likely fail
                logger.warning(f"Failed to set pixel format to NV12: {result.stderr}")
            else:
                logger.info("Pixel format set to NV12 successfully")

            time.sleep(0.2)

            logger.info("V4L2 device initialized successfully")
            return True

        except subprocess.TimeoutExpired:
            logger.warning("Timeout during V4L2 device initialization")
            return False
        except Exception as e:
            logger.warning(f"V4L2 device initialization error: {e}")
            return False

    def start_ustreamer(self):
        """Start ustreamer process for video capture/streaming.

        This keeps the web preview and ML detection working even if
        the display output (HDMI-TX) is disconnected.
        """
        # Kill any existing ustreamer (by path and port: see ustreamer_proc)
        kill_ustreamer(self.config.ustreamer_port)

        port = self.config.ustreamer_port

        # Initialize V4L2 device with proper DV timings
        # This is critical for adapting to different HDMI sources (FireTV, Roku, AppleTV, etc.)
        self._init_v4l2_device()

        # Probe the device to get current format and resolution
        device_info = probe_v4l2_device(self.device)
        detected_format = device_info.get('ustreamer_format') or 'NV12'
        width = device_info.get('width') or 3840
        height = device_info.get('height') or 2160

        # Use the native format from the source device
        # The patched ustreamer handles NV24→NV12 conversion internally
        # for formats that MPP hardware encoder doesn't support natively
        video_format = detected_format

        # Store for later reference (health monitor, recovery)
        self._detected_format = video_format
        self._detected_resolution = f"{width}x{height}"

        logger.info(f"Source outputs {detected_format} at {width}x{height}")

        # Start ustreamer with detected format and MPP hardware encoder
        # The patched ustreamer will convert NV24→NV12 internally if needed
        ustreamer_cmd = [
            USTREAMER_PATH,
            f'--device={self.device}',
            f'--format={video_format}',
            f'--resolution={width}x{height}',
            '--persistent',
            f'--port={port}',
            '--host=0.0.0.0',          # Bind to all interfaces for remote access
            '--encoder=mpp-jpeg',       # Use RK3588 VPU hardware encoding
            *self._ustreamer_encode_args(),  # source resolution; 2K while hot
            '--quality=80',
            '--workers=4',              # 4 parallel MPP encoders
            '--buffers=5',
            '--tcp-nodelay',           # Disable Nagle's algorithm for smoother streaming
        ] + self._ustreamer_fps_args()

        logger.info(f"Starting ustreamer: {' '.join(ustreamer_cmd)}")

        # Clean up any stale resources from previous runs
        subprocess.run(['fuser', '-k', f'{port}/tcp'],
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # Remove stale frame files that might be owned by root (use glob for PID-based names)
        stale_patterns = ['minus_frame*.jpg', 'minus_d1_frame*.jpg', 'minus_vlm_frame*.jpg']
        for pattern in stale_patterns:
            for f in Path('/dev/shm').glob(pattern):
                try:
                    f.unlink(missing_ok=True)
                except PermissionError:
                    # File owned by root, use sudo fallback
                    subprocess.run(['sudo', 'rm', '-f', str(f)], capture_output=True)
        time.sleep(0.5)

        self.ustreamer_process = ustreamer_proc.spawn(ustreamer_cmd)

        time.sleep(2)

        if self.ustreamer_process.poll() is not None:
            logger.error("ustreamer failed to start: "
                         + ustreamer_proc.exit_report(self.ustreamer_process))
            return False

        logger.info(f"ustreamer started on port {port}")
        if getattr(self, 'audio', None):
            self.audio.request_calibration()   # its latency may have changed
        if getattr(self, 'ad_blocker', None):
            # A new ustreamer starts with blocking off; an ad that was being
            # blocked would play on screen until the next ad.
            self._schedule_block_reapply()

        # Initialize frame capture
        self.frame_capture = UstreamerCapture(port=port)

        return True

    def _is_ustreamer_running(self):
        """Check if ustreamer process is running."""
        return self.ustreamer_process is not None and self.ustreamer_process.poll() is None

    def start_display_pipeline(self):
        """Start the display pipeline (GStreamer kmssink).

        Requires ustreamer to already be running. Returns True on success,
        False if the display output (HDMI-TX) is not available.
        """
        if not self.ad_blocker:
            logger.error("No ad_blocker available")
            return False

        # Wait if pipeline is currently being restarted (avoid race condition)
        if hasattr(self.ad_blocker, '_pipeline_restarting') and self.ad_blocker._pipeline_restarting:
            logger.info("Pipeline restart in progress, waiting...")
            for _ in range(10):  # Wait up to 10 seconds
                time.sleep(1)
                if not self.ad_blocker._pipeline_restarting:
                    break
            if self.ad_blocker._pipeline_restarting:
                logger.warning("Pipeline still restarting after 10s")
                return False

        logger.info("Starting display pipeline...")
        display_ok = self.ad_blocker.start()
        if display_ok:
            logger.info("Display pipeline started - 30 FPS with instant ad blocking")
        elif not self._any_hdmi_output_connected():
            # No TV attached: expected, and the retry loop starts the
            # pipeline when one is connected. Not an error.
            logger.warning("Display pipeline not started - no display attached")
        else:
            logger.error("Display pipeline failed to start")

        # Start audio passthrough + ASR REGARDLESS of display state. The audio
        # path is HDMI-RX(capture) -> HDMI-TX(playback); decoupling it from the
        # display (video) pipeline means ASR runs off HDMI-RX even when the TV
        # is off — the audio pipeline falls back to fakesink for playback
        # (see AudioPassthrough._init_pipeline) so capture + the ASR tap stay
        # live. When the TV is present we re-point the sink at the live HDMI
        # output first; if the TV just returned while audio was on fakesink,
        # rebuild with the real alsasink so TV audio resumes.
        if self.audio:
            need_start = not self.audio.is_running
            if display_ok and self.audio.is_running and getattr(self.audio, '_playback_fakesink', False):
                logger.info("HDMI-TX now present — rebuilding audio with alsasink (was fakesink)")
                self.audio.stop()
                need_start = True
            if need_start:
                if display_ok:
                    drm_info = probe_drm_output()
                    if (drm_info['audio_device'] and
                            drm_info['audio_device'] != self.audio.playback_device):
                        logger.info(
                            f"Audio device changed: {self.audio.playback_device} "
                            f"-> {drm_info['audio_device']}"
                        )
                        self.audio.playback_device = drm_info['audio_device']
                        self.config.audio_playback_device = drm_info['audio_device']
                if self.audio.start():
                    logger.info("Audio passthrough started"
                                + (" (fakesink — TV off)" if getattr(self.audio, '_playback_fakesink', False) else ""))
                    # Kick off ASR inference loop now that the audio
                    # pipeline (and tap) is producing buffers. Safe to
                    # call even if asr is None. Skip when disabled via the
                    # persisted toggle (worker not spawned, no model load).
                    if self.asr is not None and self.asr.enabled:
                        try:
                            self.asr.start()
                        except Exception as e:
                            logger.warning(f"ASR start failed: {e}")
                else:
                    logger.warning("Audio passthrough failed to start")

        # Re-prepare HDMI-TX audio after the modeset settles. The display
        # pipeline start above just performed a modeset; if the audio PCM
        # was opened before/while the TX link was training, its audio lane
        # is dead even though buffers flow (see _schedule_audio_reprepare).
        if display_ok:
            self._schedule_audio_reprepare(reason="display pipeline started")

        return display_ok

    def _schedule_audio_reprepare(self, delay=4.0, reason="post-modeset"):
        """One-shot delayed audio pipeline restart after a display modeset.

        Root cause (Aug 2026 "no audio after boot/recovery"): the rockchip
        HDMI-TX driver programs its audio lane (audio infoframe + audio
        clock regen) only at PCM prepare time. When the audio pipeline
        opens the PCM while the TX link is still training — the video
        modeset happens within the same second at signal recovery — the
        stream plays into a dead audio lane and never self-heals. Nothing
        above ALSA can see it: buffers flow, hw_ptr advances, the ALSA
        state is RUNNING, so the buffer-flow watchdog stays green. The
        only reliable recovery is closing and reopening the PCM after the
        link has settled, so we always do a one-shot audio restart a few
        seconds after the display pipeline comes up. Costs ~1-2s of audio
        during an event (boot / HDMI recovery) where audio was down anyway.
        """
        if not self.audio:
            return

        def _reprepare():
            time.sleep(delay)
            try:
                if not (self.audio and self.audio.is_running):
                    return
                on_fakesink = getattr(self.audio, '_playback_fakesink', False)
                tx_up = self.audio._hdmi_tx_connected()
                # Being on fakesink used to skip this entirely, which had it
                # exactly backwards: fakesink plus a TV that is now present is
                # the one state that MUST be rebuilt, because the pipeline has
                # no alsasink in it at all and no amount of re-preparing a PCM
                # will conjure one. Skip only when the TV really is still away.
                if on_fakesink and not tx_up:
                    return
                logger.info(f"[Audio] Re-preparing HDMI-TX audio ({reason})"
                            + (" — moving off fakesink" if on_fakesink else ""))
                self.audio.restart(reason=f"re-prepare: {reason}")
            except Exception as e:
                logger.warning(f"[Audio] Re-prepare failed: {e}")

        threading.Thread(target=_reprepare, daemon=True,
                         name="audio-reprepare").start()

    def start_display(self):
        """Start ustreamer and display pipeline."""
        # Kill any existing GStreamer processes (ustreamer handled in start_ustreamer)
        subprocess.run(['pkill', '-9', 'gst-launch'], capture_output=True)

        # Start ustreamer first (for web preview and ML detection)
        if not self.start_ustreamer():
            return False

        # Wait for ustreamer to actually be capturing frames (not just responding)
        # This minimizes the black screen gap when transitioning from loading to live
        port = self.config.ustreamer_port
        for attempt in range(20):  # Up to 6 seconds (20 * 0.3s)
            try:
                import urllib.request
                import json
                with urllib.request.urlopen(f'http://localhost:{port}/state', timeout=1) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode())
                        captured_fps = data.get('result', {}).get('source', {}).get('captured_fps', 0)
                        if captured_fps > 0:
                            logger.info(f"ustreamer capturing {captured_fps} fps after {attempt + 1} checks")
                            break
            except Exception:
                pass
            time.sleep(0.3)

        # Then start display pipeline (may fail if HDMI-TX disconnected)
        return self.start_display_pipeline()

    def _effective_ocr_stop_threshold(self) -> int:
        """OCR no-ad frames required to stop, after anti-flap escalation.

        Base while nothing is flapping, rising by one per observed flap up to
        OCR_STOP_THRESHOLD_MAX. Never below the base, never above the cap.
        """
        return min(self.OCR_STOP_THRESHOLD + self.flap_escalation,
                   max(self.OCR_STOP_THRESHOLD, self.OCR_STOP_THRESHOLD_MAX))

    def _ad_clock_says_playing(self, now=None) -> bool:
        """True when the ad's own countdown says it is still running.

        Vetoes a stop, so it is deliberately hard to satisfy:

          * the countdown must be corroborated by consecutive readings that
            decrement in real time, so one misread digit cannot pin a block;
          * it must be recent, so a stale number cannot outlive its ad;
          * it must not be frozen. A frozen clock is the signature of a
            PAUSE -- the viewer pressed pause mid-ad and the timer stopped --
            and holding the overlay through a pause is exactly the behaviour
            the user asked us to avoid. Audio corroborates: a paused stream
            goes silent, so silence turns a frozen clock into a hard veto.
        """
        if not self.AD_COUNTDOWN_ENABLED:
            return False
        now = now if now is not None else time.time()
        try:
            if not self.ad_countdown.should_hold(now):
                return False
            # Frozen clock is already handled inside should_hold; this is the
            # second, independent check for a pause that the clock has not
            # caught up with yet (audio drops the instant playback stops).
            if self._playback_looks_paused():
                self.ad_clock_stats['pause_override'] += 1
                # Rate-limited like the hold message: this is asked on every
                # tick, and logged 6x in one second on minus (2026-10-30).
                if now - getattr(self, '_ad_clock_pause_log_last', 0.0) >= 5.0:
                    self._ad_clock_pause_log_last = now
                    logger.info("[AdClock] playback looks paused — releasing the hold")
                return False
            self.ad_clock_stats['holds'] += 1
            # Rate-limited: this fires on every OCR cycle of a held block.
            if now - self._ad_clock_log_last >= 5.0:
                self._ad_clock_log_last = now
                logger.info(f"[AdClock] holding block — {self.ad_countdown.remaining(now):.0f}s "
                            f"left on the ad's own countdown")
            return True
        except Exception as e:
            logger.debug(f"ad clock check failed: {e}")
            return False

    def _playback_looks_paused(self) -> bool:
        """Cheap audio-based pause check, used to override the ad clock.

        Only consulted while the clock wants to hold a block. Audio is the
        authoritative playback signal on this device (the same invariant the
        autonomous-mode action guards use); if the source has gone silent the
        stream is not advancing, whatever the frozen timer on screen says.
        Fails OPEN -- an unreadable audio path must never pin the overlay.
        """
        try:
            if self.audio is None:
                return False
            st = self.audio.get_status() or {}
            if st.get('state') != 'playing':
                return False
            level = st.get('recent_level')
            if level is None:
                return False
            return float(level) < 0.005
        except Exception:
            return False

    def _effective_ocr_stop_seconds(self) -> float:
        """Wall-clock floor for stopping.

        This escalated with observed flaps for one cycle and the experiment
        failed, so it is flat again. Measured across checks 5-7: flapping went
        33% -> 44% -> 69% while recovery degraded from p50 5.0s to 7.0s and
        block durations stretched from 5.0-5.7s to 5.0-7.3s. It was paying
        recovery on every flappy ad and buying nothing, because this content
        loses its ad text for 7-9s at a stretch -- longer than the 9s ceiling
        could cover anyway, so the floor could never win that race.

        Kept as a single accessor so the OCR stop path and d1 deferral
        cannot drift apart, and so a future attempt has one place to change.
        """
        return self.OCR_STOP_MIN_SECONDS

    def _ocr_says_stop(self) -> bool:
        """Whether OCR has seen enough no-ad evidence to end a block.

        Two conditions, deliberately in different units:
          * enough consecutive no-ad FRAMES (flap resistance, escalating)
          * enough WALL-CLOCK time since the keyword was last seen

        The time floor is the one that matters. An ad's keyword drops out of
        the OCR text for a couple of seconds at a time -- a countdown digit
        redrawing, a frame the recogniser misses -- and that gap is measured
        in seconds, not frames. Counting only frames meant the threshold's
        real tolerance moved whenever cadence moved.
        """
        now = time.time()

        # The ad's own clock overrides both counters while it is still
        # running. A missed keyword at 0:12-remaining is a misread, not the
        # end of the ad, and this is the evidence the consecutive-miss
        # counters never had. Advisory only: it needs corroborated readings,
        # it expires, and a frozen clock (a pause) never holds -- see
        # _ad_clock_says_playing.
        if self._ad_clock_says_playing(now):
            return False

        if self.ocr_no_ad_count < self._effective_ocr_stop_threshold():
            return False
        if self.last_ocr_ad_time <= 0:
            return True

        # Once the clock has run out the ad is over, so release on the frame
        # count alone rather than waiting out the full wall-clock floor. That
        # floor exists to ride out mid-ad dropouts, and there is no mid-ad
        # left to ride out.
        if self.AD_COUNTDOWN_ENABLED and self.ad_countdown.expired(now):
            self.ad_clock_stats['early_release'] += 1
            logger.info("[AdClock] countdown expired — releasing without the wall-clock floor")
            return True

        return (now - self.last_ocr_ad_time) >= self._effective_ocr_stop_seconds()

    # Reads that are only an ad when something else agrees: a lone "Ad", an
    # ad word inside ordinary text or noise, an unspaced "AD7" (see
    # PaddleOCR.check_ad_keywords).
    BARE_AD_KEYWORD_NAMES = frozenset({'ad', 'ads', 'ad word in text',
                                       'ad countdown (unspaced)'})

    def _bare_ad_uncorroborated(self, keywords_found, strong_ad_recent):
        """A lone 'ad'/'ads' token that nothing else agrees with.

        OCR reads a stray "ad" out of noisy frames (scene changes, a video
        page loading: '4 | C | ad | fb-haus | ...'). Since 2026-10-18 that
        alone started 17 blocks; ~9 had no d1 ad vote and no other ad
        keyword in their whole life (3-18 s false blocks). Real ads that
        show only "Ad" have d1 (or ASR, or a recent strong keyword like
        'skip in') agreeing, so require that.

        ASR has to sound clearly like an ad (ASR.confirms_strongly), not just
        hit one marker: a sung "don't wait" / "brand new" or a spoken "iPad"
        confirmed misread "ad"s into four false blocks on 2026-12-21.
        """
        if not keywords_found or not set(keywords_found) <= self.BARE_AD_KEYWORD_NAMES:
            return False
        if strong_ad_recent or self.d1_ad_detected or self.d1_last_state == 'ad':
            return False
        if self._asr_confirms_strongly():
            return False
        return True

    def _asr_confirms_strongly(self) -> bool:
        """ASR heard clear ad speech in its window (False when unknown)."""
        asr = getattr(self, 'asr', None)
        if asr is None or not hasattr(asr, 'confirms_strongly'):
            return False
        try:
            return bool(asr.confirms_strongly())
        except Exception as e:
            logger.debug(f"ASR strong-confirm error: {e}")
            return False

    @staticmethod
    def _ad_still_showing_after_skip(texts) -> bool:
        """After a skip press: does the screen still show an ad's own UI?
        "Skip in" is a countdown (the press could not have worked);
        "Sponsored" is the ad label, still there if the ad, or the next ad in
        the pod, is playing."""
        combined = ' '.join(str(t) for t in (texts or [])).lower()
        return 'skip in' in combined or 'sponsored' in combined

    def _update_blocking_state(self):
        """Update combined blocking state using weighted OCR/d1 model."""
        with self._state_lock:
            now = time.time()
            ocr_recent = (now - self.last_ocr_ad_time) < self.OCR_TRUST_WINDOW

            # Starting blocking
            if not self.ad_detected:
                should_start = False
                source = None
                asr_confirmed = False  # decorates the display label only

                if self.ocr_ad_detected:
                    # OCR is primary - always trust it immediately
                    should_start = True
                    source = "both" if self.d1_ad_detected else "ocr"
                    # Label decoration: if ASR is also hearing marketing copy,
                    # show it (ocr+asr / both+asr). ASR has no say in WHETHER
                    # the OCR block fires — only in the label.
                    asr_confirmed = (self._asr_verdict() == 'confirm')
                elif self.d1_ad_detected:
                    # d1 alone - d1_ad_detected is now managed by sliding window
                    # which already requires sustained agreement before setting True
                    # BUT suppress if OCR recently detected home screen or video interface keywords
                    # ALSO suppress if screen is static (prevents blocking on paused video interfaces)
                    if self.home_screen_detected:
                        ad_ratio, _, total = self._get_d1_agreement()
                        logger.info(f"d1 suppressed - home screen detected (OCR cross-validation). Agreement was {ad_ratio*100:.0f}% of {total}")
                    elif self.video_interface_detected:
                        ad_ratio, _, total = self._get_d1_agreement()
                        logger.info(f"d1 suppressed - video interface detected (prevents false positive on player UI). Agreement was {ad_ratio*100:.0f}% of {total}")
                    elif self.static_blocking_suppressed:
                        ad_ratio, _, total = self._get_d1_agreement()
                        logger.info(f"d1 suppressed - static screen detected (prevents false positive on paused content). Agreement was {ad_ratio*100:.0f}% of {total}")
                    else:
                        # ASR confirmation/veto gate. ASR is a SECOND
                        # opinion on the audio channel:
                        #   'confirm' — marketing language heard recently;
                        #               block as "d1+asr" (highest conf)
                        #   'veto'    — clear show dialog, no markers; do NOT
                        #               start blocking (product-placement case)
                        #   'unknown' — no useful signal yet (cold start, music
                        #               only, ASR disabled); fall through to
                        #               the existing d1-alone behavior
                        # OCR-driven paths above are untouched: OCR text on
                        # screen is authoritative regardless of audio.
                        # ASR is a CONFIRM-ONLY signal at start now: it can
                        # upgrade a d1-alone block to "d1+asr" (higher
                        # confidence label) but NEVER suppresses it. The old
                        # start-veto wrongly killed real ads d1 was sure
                        # about (observed: a Hotels.com ad at 80%, an
                        # insurance ad "What's important to you?" at 100% — ASR
                        # vetoed only because the spoken copy lacked explicit
                        # marketing markers). The visual detector is trusted
                        # at start; a genuine product-placement false positive
                        # is caught by the GATED mid-block ASR rescue below,
                        # which only force-stops once d1 ITSELF has weakened.
                        asr_verdict = self._asr_verdict()
                        # The veto judges only the last few seconds of audio:
                        # d1 needs several agreeing decisions to get here, so
                        # those seconds are the ad's, not the video's before it.
                        veto_now = (self._asr_verdict(self.ASR_VETO_WINDOW_S) == 'veto')
                        source = "d1"  # base stays "d1" for stop-logic;
                        asr_confirmed = (asr_verdict == 'confirm')  # label only
                        ad_ratio, _, total = self._get_d1_agreement()
                        # The ASR veto counts again, but only against a d1
                        # that isn't sure. The old unconditional veto (tiny
                        # Whisper on the CPU) killed real ads whose copy had
                        # no marketing words; those cases were at 80% and
                        # 100% agreement. Now a veto (clear show dialog, no
                        # markers) holds back a d1-alone start below
                        # ASR_VETO_MAX_D1_RATIO, and a d1 that sure blocks
                        # whatever the audio says.
                        if ad_ratio < self.D1_ALONE_START_MIN_RATIO:
                            # d1_ad_detected is sticky (it clears only on
                            # d1's stop hysteresis) while other gates -- home
                            # screen, static screen, grace, audio, the ASR veto
                            # -- hold the start back. When the last of them
                            # cleared, blocks started on that stale flag with
                            # d1's own recent decisions mostly NO-AD: 17%,
                            # 31%, 46-50% seen on minus 2026-10-19, typically
                            # a 2-3 s block that flickered off again. d1 alone
                            # must still be calling it an ad NOW.
                            should_start = False
                            if now - getattr(self, '_d1_stale_logged_at', 0.0) >= 5.0:
                                self._d1_stale_logged_at = now
                                logger.info(f"d1 suppressed - stale (agreement now "
                                            f"{ad_ratio*100:.0f}% of {total} < "
                                            f"{self.D1_ALONE_START_MIN_RATIO*100:.0f}%)")
                        elif (asr_verdict == 'veto' and veto_now
                                and (ad_ratio < self.ASR_VETO_MAX_D1_RATIO
                                     or self._d1_ad_mean_confidence() < self.ASR_VETO_MIN_D1_CONF)):
                            # Overruling the ear takes a d1 that is both
                            # unanimous AND confident. Unanimity alone is cheap:
                            # the 8 s window holds ~5 decisions, and on minus
                            # 2026-10-19 12:45 a music video with a "Shazam for
                            # more" overlay read 100% from five weak AD calls
                            # (0.91, 0.50, 0.91, 0.65, 0.95; mean 0.78) after two
                            # NO calls aged out, overruled ASR hearing lyrics, and
                            # blocked 4.5 s -- a false positive.
                            should_start = False
                            logger.info(f"d1 suppressed - ASR hears show dialog, no ad "
                                        f"language (d1 agreement {ad_ratio*100:.0f}% "
                                        f"of {total}, mean AD confidence "
                                        f"{self._d1_ad_mean_confidence():.2f}; needs "
                                        f">= {self.ASR_VETO_MAX_D1_RATIO*100:.0f}% and "
                                        f">= {self.ASR_VETO_MIN_D1_CONF:.2f})")
                        else:
                            should_start = True
                            if asr_verdict == 'confirm' and self.asr:
                                asr_note = f" + ASR confirmed ({self.asr.last_marker_hits} markers)"
                            elif asr_verdict == 'veto' and veto_now:
                                asr_note = (f" (ASR veto overruled: d1 at "
                                            f"{ad_ratio*100:.0f}%)")
                            elif asr_verdict == 'veto':
                                asr_note = " (ASR heard show dialog earlier, not in the last seconds)"
                            else:
                                asr_note = ''
                            logger.info(f"d1 triggered alone (agreement: "
                                        f"{ad_ratio*100:.0f}% of {total} "
                                        f"decisions){asr_note}")

                # Frame cadence: film rate after a stretch of live-rate video
                # is a commercial break (src/cadence.py). Live ads carry no
                # player UI for OCR and d1 often calls them content: on a
                # live Prime Video game (minus 2026-12-21) d1 scored two
                # whole breaks no-ad and Minus blocked 18 of 71 ad samples;
                # the cadence caught all 71. News also airs film-rate footage,
                # so the channel's graphics (score bug, logo, lower third) must
                # have left the screen too. Starts only when nothing else
                # did, and passes the same gates as a d1-alone start below
                # (sound, reconnect grace, post-skip grace, static screen).
                if (not should_start and not self.ocr_ad_detected
                        and self._cadence_break()
                        and self._cadence_graphics_gone() is True):
                    if self.home_screen_detected or self.video_interface_detected:
                        if now - getattr(self, '_cadence_supp_logged_at', 0.0) >= 10.0:
                            self._cadence_supp_logged_at = now
                            logger.info("Cadence suppressed - home screen / player "
                                        "UI on screen (OCR cross-validation)")
                    else:
                        should_start = True
                        source = 'cadence'
                        asr_confirmed = (self._asr_verdict() == 'confirm')
                        snap = self.cadence.snapshot()
                        logger.info(f"Cadence triggered alone ({snap.get('src_fps')} "
                                    f"new pictures/s after {snap.get('live_s')}s of "
                                    f"live-rate video)")

                # No sound means no ad playing: a menu, a home-screen banner, a
                # "Sponsored" tile or a paused screen can look exactly like an
                # ad, but ads always play audio. Seen on minus 2026-10-18: a
                # Fire TV home banner ("amazon kids+ 1-month free") blocked
                # for 26 s with the room silent. Fails open: when the audio
                # level is unknown (no audio pipeline, no samples) this never
                # holds a block back.
                # Only d1-alone starts: OCR reading the ad's own UI on screen
                # ("Sponsored", "Skip in", "Send to phone") is authoritative
                # whether or not it makes a sound. Gating OCR too left silent
                # ad cards (frozen end cards, stalled ads, static image ads)
                # on screen: 1101 of the 1301 visible ad frames on minus
                # 10-19 10:45-15:00 UTC, ~32% of all ad frames.
                if should_start and source in ('d1', 'cadence'):
                    quiet = self._audio_quiet_seconds()
                    if quiet is not None and quiet >= self.AUDIO_GATE_START_QUIET_S:
                        if now - getattr(self, '_audio_gate_logged_at', 0.0) >= 10.0:
                            self._audio_gate_logged_at = now
                            logger.info(
                                f"Blocking suppressed - no audio for {quiet:.0f}s "
                                f"({source} saw an ad; a silent screen is a menu or "
                                f"a pause, not an ad)")
                        should_start = False

                # 'No Blocking Without Sound' (block_only_with_sound): the same
                # gate for every source, OCR included -- browsing web pages on
                # the stick, whose ads OCR reads, must not black out the screen.
                # Except when OCR is reading the video-ad player's own controls
                # ("Skip in", "Send to phone", "Visit advertiser"): no web page
                # draws those, and a silent ad is still an ad -- a paused one
                # after a skip press, or a muted Philips spot that stayed on
                # screen for 11 s (minus 2026-12-20 12:58, 12-21 13:57).
                player_ui_on_screen = (
                    source in ('ocr', 'both')
                    and now - getattr(self, 'last_ad_player_ui_time', 0.0)
                    < self.AD_PLAYER_UI_HOLD_S)
                if should_start and not player_ui_on_screen:
                    quiet = self._sound_gate_quiet_seconds()
                    if quiet is not None and quiet >= self.AUDIO_GATE_START_QUIET_S:
                        if now - getattr(self, '_sound_gate_logged_at', 0.0) >= 10.0:
                            self._sound_gate_logged_at = now
                            logger.info(
                                f"Blocking suppressed - no audio for {quiet:.0f}s "
                                f"({source} saw an ad; 'No Blocking Without Sound' is on)")
                        should_start = False

                if should_start and self.is_in_hdmi_reconnect_grace():
                    remaining = self.get_hdmi_reconnect_grace_remaining()
                    logger.info(
                        f"Blocking suppressed - HDMI reconnect grace period "
                        f"({remaining}s remaining)"
                    )
                    should_start = False

                # Don't re-arm on the dying skipped ad's end-card — BUT a
                # d1 sliding-window-confirmed detection (self.d1_ad_detected:
                # 3+ decisions ≥80% agreement) right after a skip is a real
                # NEW ad in a pod, NOT the end-card (a transitioning end-card
                # cannot sustain that). Suppressing it delayed pod ad #2 by
                # 2-3s. The OCR-accounting-site grace still neutralises the
                # lingering end-card text, so only block an *uncertain*
                # (non-d1-confirmed) re-arm here.
                if (should_start and not self.d1_ad_detected
                        and self.last_skip_success_time > 0):
                    since_skip = time.time() - self.last_skip_success_time
                    if since_skip < self.SKIP_UNBLOCK_GRACE_SECONDS:
                        logger.info(
                            f"Blocking suppressed - post-skip grace "
                            f"({since_skip:.1f}s of "
                            f"{self.SKIP_UNBLOCK_GRACE_SECONDS:.0f}s)")
                        should_start = False

                # Upstream stream is frozen on an ad frame (MAX safeguard
                # already fired once on it). Don't churn 150s→150s on a
                # stuck source — wait for the stream to actually resume
                # (scene change clears this in the OCR loop).
                if should_start and self._safeguard_freeze_active:
                    logger.info(
                        "Blocking suppressed - post-safeguard freeze "
                        "(stream frozen on ad frame; awaiting scene change)")
                    should_start = False

                # Never start a block while static suppression is on. The
                # overlay would be hidden anyway, but ad_detected would latch
                # on the paused ad's evidence and the block would surface on
                # the real content once the screen resumed. Observed live: a
                # block started the instant the frozen-stream guard cleared,
                # on the first frame of the show, and held it for 6s. A strong
                # keyword lifts suppression in the OCR loop before we get
                # here, so real low-motion video ads still block.
                if should_start and self.static_blocking_suppressed:
                    should_start = False

                if should_start:
                    self.ad_detected = True
                    self.blocking_start_time = now
                    self.blocking_source = source
                    self.blocking_asr_confirmed = asr_confirmed
                    # Falloff counter: if the last block ended recently (within the
                    # reset gap), this is a consecutive ad — bump the counter. If
                    # it's been a while, this is a fresh ad sequence — reset.
                    if self.blocking_end_time > 0 and (now - self.blocking_end_time) <= self.MIN_DURATION_RESET_GAP:
                        self.consecutive_ad_count += 1
                    else:
                        self.consecutive_ad_count = 0
                    # Anti-flap: re-blocking within a few seconds of a stop means
                    # the ad never actually ended and the stop was premature.
                    # Demand more evidence before the next stop in this episode.
                    if (self.blocking_end_time > 0
                            and (now - self.blocking_end_time) <= self.FLAP_REBLOCK_WINDOW_S):
                        if self._effective_ocr_stop_threshold() < self.OCR_STOP_THRESHOLD_MAX:
                            self.flap_escalation += 1
                            logger.info(
                                f"Flap detected (re-block {now - self.blocking_end_time:.1f}s "
                                f"after stop) — OCR stop threshold now "
                                f"{self._effective_ocr_stop_threshold()}")
                    else:
                        self.flap_escalation = 0
                    # A new block must be judged on evidence gathered while it
                    # is running. Without this the no-ad counters carry over
                    # from before it started, so a re-block inherits a tally
                    # that already meets the stop threshold. Observed live:
                    #
                    #   05:19:05 AD BLOCKING STARTED (OCR)
                    #   05:19:05 OCR: ad no longer detected (after 4 no-ads)
                    #   05:19:08 AD BLOCKING ENDED after 2.6s
                    #
                    # declared over in the same second it began, and ended
                    # well inside the wall-clock floor. That instant re-stop
                    # feeds straight back into a re-block, which is a large
                    # part of the flapping the floors were meant to prevent.
                    self.ocr_no_ad_count = 0
                    self.d1_no_ad_count = 0

                    # Reset skip and pause detection for new ad
                    self.accidental_pause_detected = False
                    self.skip_attempted_this_ad = False
                    self.last_skip_countdown = None
                    logger.warning(f"AD BLOCKING STARTED ({self._display_source_label()})")
                    self._note_autonomous('detected')
                    self._skip_release = False   # never carry a stale skip release into a new block

                    # NOTE: Ad skipping is handled separately based on skip button detection
                    # We only skip when "Skip" appears without countdown (handled in OCR worker)

            # While blocking
            elif self.ad_detected:
                if self.ocr_ad_detected and self.d1_ad_detected and self.blocking_source != "both":
                    self.blocking_source = "both"
                # ASR confirms mid-block → upgrade the display label (ocr→ocr+asr,
                # both→both+asr, d1→d1+asr). ASR usually confirms a few seconds
                # after an instant OCR block, so this is the common path for the
                # "+ASR" label to actually appear. Logic/stop behaviour unchanged.
                # Only an active block can be upgraded (an ad that is detected but
                # statically suppressed has no blocking_source: logged an empty label).
                if (self.blocking_source and not self.blocking_asr_confirmed
                        and self._asr_verdict() == 'confirm'):
                    self.blocking_asr_confirmed = True
                    logger.info(f"ASR confirmed active block → {self._display_source_label()}")

                blocking_elapsed = now - self.blocking_start_time
                should_stop = False

                min_duration = self._current_min_blocking_duration()

                # Screen resumed after a static period: this block's evidence
                # came from the paused frame, not what is on screen now. End
                # it outright; if the ad really is still playing, fresh
                # detection starts a new block within a frame or two.
                release_stale = getattr(self, '_static_resume_release', False)
                self._static_resume_release = False
                if release_stale:
                    logger.info(
                        f"[Static] Screen resumed — ending {self.blocking_source} "
                        f"block held from the static period (stale evidence)")
                    should_stop = True
                # The ad was skipped: end the block now, whatever the detectors'
                # windows or the ad's own countdown still say about it.
                skip_release = getattr(self, '_skip_release', False)
                self._skip_release = False
                if skip_release:
                    release_stale = should_stop = True

                # The ad's own countdown outranks every detector, not just
                # OCR. Observed live: an ad flapped through 6 blocks in 27s
                # and every one ended "stopped by BOTH" -- d1 was ending
                # them, so a veto living only inside _ocr_says_stop never got
                # a vote. If the clock says the ad is still running, nothing
                # should end the block. Same guards as before: corroborated
                # readings only, expires, and a frozen clock (a pause) never
                # holds.
                if not release_stale and self._ad_clock_says_playing(now):
                    return

                # The audio went quiet and stayed quiet: whatever is on screen
                # isn't an ad playing (an ad ended into a menu, or was paused).
                # Only after the minimum block time, and never while the ad's
                # own countdown says it is still running (checked above).
                audio_stop = False
                if not release_stale and blocking_elapsed >= min_duration:
                    quiet = None
                    if self.blocking_source == 'd1' and not self.ocr_ad_detected:
                        quiet = self._audio_quiet_seconds()
                    sound_gate = self._sound_gate_quiet_seconds()
                    # Not while the ad player's controls are on screen (see
                    # the start gate): a paused or muted ad is still an ad.
                    player_ui_on_screen = (
                        now - getattr(self, 'last_ad_player_ui_time', 0.0)
                        < self.AD_PLAYER_UI_HOLD_S)
                    if sound_gate is not None and not player_ui_on_screen:
                        quiet = sound_gate        # any source, OCR included
                    if quiet is not None and quiet >= self.AUDIO_GATE_STOP_QUIET_S:
                        logger.info(f"[Audio] Ending {self.blocking_source} block: "
                                    f"no audio for {quiet:.0f}s")
                        audio_stop = should_stop = True

                if release_stale or audio_stop:
                    pass
                elif blocking_elapsed >= min_duration:
                    ocr_says_stop = self._ocr_says_stop()
                    # For d1 stopping, use consecutive no-ad count (not sliding window)
                    # This ensures responsive stopping after ad ends
                    d1_says_stop = (self.d1_no_ad_count >= self.D1_STOP_THRESHOLD)

                    if self.blocking_source == "d1":
                        # d1 triggered alone - d1 must also agree to stop
                        # (OCR never detected the ad, so OCR's opinion is unreliable here)
                        # Use simple consecutive count, not sliding window (for responsiveness)
                        should_stop = d1_says_stop

                        # ASR force-stop: the "product placement rescue".
                        # a d1-alone block (source=="d1") where ASR reports
                        # clear show dialog with zero marketing markers for
                        # ≥4s. GATED on d1 HAVING WEAKENED (ad_ratio < 0.5):
                        # we trust the visual detector, so ASR may only end a
                        # block once d1 itself is no longer confidently
                        # calling it an ad. This keeps real ads — where d1
                        # stays firmly "ad" — blocked even when their spoken
                        # copy has no markers (the Hotels.com / insurance-ad
                        # case). A genuine brand-in-a-show FP shows d1 voting
                        # no-ad as the scene continues, so its ad_ratio drops
                        # and the rescue fires. OCR/both/d1+asr unaffected.
                        if (not should_stop and blocking_elapsed >= 4.0 and
                                self.asr is not None and
                                self.asr.verdict() == 'veto'):
                            _d1_ad_ratio, _, _d1_total = self._get_d1_agreement()
                            if _d1_total >= 3 and _d1_ad_ratio < 0.5:
                                transcript = self.asr.last_transcript[:60]
                                logger.warning(
                                    f"[d1] Force-stopping d1-only blocking "
                                    f"({blocking_elapsed:.1f}s): d1 weakened "
                                    f"(ad {_d1_ad_ratio*100:.0f}% of {_d1_total}) "
                                    f"+ ASR show-audio veto. Transcript: '{transcript}'")
                                should_stop = True

                        # SAFEGUARD: Auto-stop d1-only blocking after 90 seconds
                        # This prevents extended false positives on video interfaces
                        # Real ads rarely last more than 60-90 seconds
                        if blocking_elapsed >= 90.0 and not should_stop:
                            logger.warning(f"[d1] Auto-stopping d1-only blocking after {blocking_elapsed:.0f}s (safeguard)")
                            should_stop = True
                    elif self.blocking_source == 'cadence':
                        # Started on the cadence alone: it ends when the break
                        # does (live-rate video again, a still screen, the film
                        # stretch outlasting any break) or when the channel's
                        # graphics are back, unless OCR or d1
                        # has meanwhile picked the ad up.
                        should_stop = (not self._cadence_holds()
                                       and not self.ocr_ad_detected
                                       and not self.d1_ad_detected)
                    elif self.blocking_source == "both":
                        # BOTH OCR and d1 detected this ad. Either one
                        # clearing (2 consecutive no-ad) is a strong, correct
                        # "ad ended" signal — stop on whichever fires first.
                        # This decouples recovery from slow OCR snapshot
                        # capture (observed ~2.5s/frame when the HDMI-OUT
                        # display is disconnected): d1 clears in ~0.8s + 2
                        # cadence ticks while OCR's 2 no-ad frames can lag
                        # ~3s+. Measured: this cut a real ad→content recovery
                        # from ~3s to ~1.5s. The decider's sharp per-frame
                        # separation (p_ad≈0.99 ad / ≈0.01 content) makes a
                        # spurious 2-in-a-row d1 no-ad mid-ad ~0.3% — and
                        # OCR would still be holding then anyway.
                        should_stop = ocr_says_stop or d1_says_stop
                    else:
                        # OCR triggered alone (d1 dissented / never saw it).
                        # OCR is authoritative; d1's opinion is unreliable
                        # here so it must NOT be allowed to stop early.
                        should_stop = ocr_says_stop

                        # ...unless OCR has stopped reporting altogether.
                        # Timeouts no longer count as no-ad votes (see the OCR
                        # loop), which is what keeps a block alive through a
                        # text-dense ad frame. The flip side is that a worker
                        # wedged for good would leave an OCR-source block with
                        # no way to end short of MAX_BLOCKING_DURATION. When
                        # OCR has produced nothing for OCR_DEGRADED_STREAK
                        # cycles in a row, it has no opinion to be
                        # authoritative with, so d1's consecutive no-ad count
                        # is allowed to end the block instead.
                        if (not should_stop
                                and self.ocr_failure_streak >= self.OCR_DEGRADED_STREAK
                                and d1_says_stop):
                            logger.warning(
                                f"OCR degraded ({self.ocr_failure_streak} "
                                f"consecutive no-result cycles) — deferring to "
                                f"d1 to end this OCR-source block")
                            should_stop = True

                    # A film-rate break in live content is still on: the
                    # detectors that started this block lost the ad (d1 called
                    # the next spot content, OCR's brand text left the
                    # screen), the break didn't end. Seen on minus
                    # 2026-12-21: OCR+d1 blocked 3 s of a 2-minute live break.
                    # Bounded by the cadence's own MAX_BREAK_S and the
                    # universal MAX_BLOCKING_DURATION cap below.
                    if (should_stop and self.blocking_source != 'cadence'
                            and self._cadence_holds()):
                        should_stop = False
                        if now - getattr(self, '_cadence_hold_logged_at', 0.0) >= 10.0:
                            self._cadence_hold_logged_at = now
                            logger.info(f"[Cadence] Holding {self.blocking_source} "
                                        f"block: film-rate break still on")

                # TRIANGULATION VETO: OCR-source block can be force-stopped
                # when BOTH d1 and ASR firmly disagree. The motivating
                # failure case: OCR picks up an ad-keyword word from a
                # TV-show artifact — a billboard with "SKIP" in a movie
                # scene, a news ticker passing through "BUY", a movie
                # title containing "Sponsored". OCR's start-side
                # transience guard catches the 1-frame version of this,
                # but a multi-frame artifact (e.g. a sign held by an
                # actor for 2-3 seconds) can survive. If during the
                # resulting block d1 clearly sees show content AND ASR
                # clearly hears show dialog, the block is almost
                # certainly an OCR FP and should release.
                #
                # Gated on:
                #   - source in {ocr, both}: d1 agreeing at start
                #     ("both") doesn't preclude later disagreement —
                #     a transient ad-text overlay can match BOTH OCR
                #     and d1 briefly. Keeping both eligible.
                #   - blocking_elapsed >= MIN_BLOCK_S: give d1/ASR
                #     time to gather sliding-window evidence after the
                #     block starts. Without this, we'd veto a real ad
                #     within the first OCR/d1 cycle before signals settle.
                #   - d1 agreement >= 80% no-ad over ≥ d1_min_decisions:
                #     a strong, sustained "I don't see an ad" signal.
                #   - ASR verdict == 'veto': clear show dialog, no
                #     marketing markers in the 8s rolling window.
                #   - OCR has NOT been sustained: if OCR has been
                #     matching consecutively for ≥OCR_TRUSTED_DWELL_FRAMES
                #     cycles, OCR has "earned" its authority and the
                #     veto is DISABLED. A persistent on-screen ad UI
                #     (Skip in 15, Ad 2 of 3) cannot be overridden by
                #     transient d1/ASR noise. The artifact case the
                #     veto targets is by definition NOT sustained —
                #     a sign passes through the scene then leaves.
                #
                # OCR-only "skip in" countdown tail-end: as the ad ends
                # the player hides the countdown but the still-visible
                # "Sponsored" text can keep OCR firing for a few cycles
                # while d1 has already flipped. The existing "both"
                # branch handles that (d1_says_stop OR ocr_says_stop).
                # This veto adds the "OCR-only but in a TV show"
                # recovery path that the standard logic never reached.
                _ocr_strongly_trusted = (
                    self.ocr_ad_detection_count >= self.OCR_TRUSTED_DWELL_FRAMES
                )
                if (not should_stop
                        and not _ocr_strongly_trusted
                        and self.blocking_source in ('ocr', 'both')
                        and blocking_elapsed >= self.OCR_TRIANGULATION_MIN_BLOCK_S):
                    _ad_ratio, _no_ad_ratio, _total = self._get_d1_agreement()
                    _d1_says_clean = (_total >= self.d1_min_decisions
                                       and _no_ad_ratio
                                       >= self.OCR_TRIANGULATION_D1_NOAD_RATIO)
                    _asr_says_clean = (self._asr_verdict() == 'veto')
                    if _d1_says_clean and _asr_says_clean:
                        _transcript = (self.asr.last_transcript[:60]
                                       if self.asr is not None else '')
                        logger.warning(
                            f"[Triangulation] Force-stopping "
                            f"{self.blocking_source} block "
                            f"({blocking_elapsed:.1f}s): d1 "
                            f"no_ad={_no_ad_ratio*100:.0f}% of {_total}, "
                            f"ASR=veto, OCR dwell="
                            f"{self.ocr_ad_detection_count}. Suspect OCR "
                            f"FP on TV-show artifact. "
                            f"Transcript: '{_transcript}'")
                        should_stop = True

                # UNIVERSAL SAFEGUARD: no single continuous block should ever
                # exceed MAX_BLOCKING_DURATION regardless of source. Observed
                # in production: a static "Sponsored · Peel to collect" promo
                # tile (bare 'sponsored', audio present) held an OCR+d1 block
                # for 591s because OCR kept matching the weak keyword so
                # ocr_no_ad_count never reached threshold and there was no cap
                # on the ocr/both path (only d1-only had one). Real ad breaks
                # — even 2-3-ad streaming pods — are well under this. On cap
                # we clear ALL detection state so a genuinely-ongoing ad
                # re-detects fresh within ~1-2 cycles (brief, rare) rather
                # than the screen staying frozen for minutes (catastrophic).
                _hit_max = blocking_elapsed >= self.MAX_BLOCKING_DURATION
                # Frozen-early needs BOTH timers: the text frozen ≥30s AND
                # the block itself active ≥30s. The original implementation
                # only checked the (global) frozen-text timer, which
                # accumulates while NOT blocking — observed live: a real
                # Netflix static sponsored card ("Sponsored | Skip | 90+",
                # text legitimately static) pre-accumulated 36s of frozen
                # time, so the block it finally triggered was force-stopped
                # 0.5s in and then freeze-suppressed while the ad played on.
                _hit_frozen = (self._ocr_text_frozen_for
                               >= self.FROZEN_EARLY_SECONDS
                               and blocking_elapsed >= self.FROZEN_EARLY_SECONDS)
                if _hit_frozen:
                    # Audio veto: a live static ad card carries real audio
                    # (music/voiceover); a genuinely stuck upstream stream is
                    # silent. With audio content present, trust that this is
                    # a real ad and let the MAX cap bound the worst case.
                    try:
                        if (self.audio and self.audio.get_status()
                                .get('recent_level', 0.0) >= 0.01):
                            _hit_frozen = False
                            logger.debug(
                                "[SAFEGUARD] Frozen-early veto: audio content "
                                "present — treating static ad frame as live ad")
                    except Exception:
                        pass
                if (self.ad_detected and not should_stop
                        and (_hit_max or _hit_frozen)):
                    if _hit_frozen and not _hit_max:
                        logger.warning(
                            f"[SAFEGUARD] Force-stopping {self.blocking_source}"
                            f" block after {blocking_elapsed:.0f}s — OCR text "
                            f"frozen {self._ocr_text_frozen_for:.0f}s "
                            f"(>{self.FROZEN_EARLY_SECONDS:.0f}s); stuck "
                            f"upstream stream, not a live ad; clearing state"
                        )
                    else:
                        logger.warning(
                            f"[SAFEGUARD] Force-stopping {self.blocking_source} "
                            f"block after {blocking_elapsed:.0f}s "
                            f"(>{self.MAX_BLOCKING_DURATION:.0f}s cap) — likely a "
                            f"static weak-keyword false positive; clearing state"
                        )
                    should_stop = True
                    self.ocr_ad_detected = False
                    self.ocr_no_ad_count = 0
                    self.ocr_ad_detection_count = 0
                    self.d1_no_ad_count = 0
                    # If the safeguard fired because the upstream video
                    # FROZE on an ad frame (observed: stream stuck on
                    # "Sponsored…31 Skip in", countdown frozen, OCR text
                    # byte-identical for 150s), do NOT immediately re-block
                    # the same frozen frame — that produced a 150s→150s
                    # churn. Snapshot the frozen OCR text; the freeze is
                    # cleared in the OCR loop only when the text MEANINGFULLY
                    # changes (stream actually resumed). NOTE: pixel
                    # is_scene_changed() is NOT a reliable "resumed" signal
                    # here — a frozen stream still pixel-jitters (buffering
                    # spinner / compression noise) and tripped it ~1s after
                    # the cap, defeating the guard. A real ad/content shows
                    # different OCR text, so text-change clears it within a
                    # cycle; a stuck source keeps identical text → stays
                    # suppressed (and autonomous mode can recover it).
                    self._safeguard_freeze_active = True
                    self._safeguard_freeze_text = _norm_alnum(
                        ' '.join(self.last_ocr_texts or []))

                if should_stop:
                    self.ad_detected = False
                    source_was = self.blocking_source
                    self._contrib_last_block = (self.blocking_start_time, time.time())
                    self.blocking_source = None
                    self.blocking_asr_confirmed = False
                    # Clear the OCR snippet so the next block starts fresh
                    # (otherwise the prior ad's "(Ad) 0:30" would render briefly
                    # on the next OCR trigger before fresh OCR data arrives).
                    self.last_matched_keywords = []
                    # Also clear d1 state so it doesn't immediately re-trigger
                    self.d1_ad_detected = False
                    # ...and OCR's. A "both" block usually ends on d1's
                    # no-ad votes while OCR is still counting toward its own
                    # stop, so ocr_ad_detected was left True and the next tick
                    # started a new "(OCR)" block with no new ad read (seen
                    # 4x in 20 min, 2.6-3.6 s each, each one also raising the
                    # flap threshold). An ad that is really still on screen
                    # is read again by OCR within a frame or two.
                    self.ocr_ad_detected = False
                    self.ocr_ad_detection_count = 0
                    self.d1_decision_history.clear()
                    # Clear cached d1-trigger frame: a pause AFTER the block
                    # ends is not "during a d1 ad block" — don't act on a
                    # stale frame from a block that already cleared cleanly.
                    self.last_d1_ad_frame = None
                    self.last_d1_ad_frame_time = 0.0
                    # Track when blocking ended (for accidental pause detection)
                    self.blocking_end_time = time.time()
                    if self.AD_COUNTDOWN_ENABLED:
                        self.ad_countdown.reset()
                    # Reset skip state for next ad
                    self.skip_available = False
                    self.skip_attempted_this_ad = False
                    self._skip_retry_used = False
                    self._skip_resume_sent = False
                    self.last_skip_countdown = None
                    self.skip_countdown = None
                    stopper = 'SKIP' if skip_release else (source_was.upper() if source_was else 'unknown')
                    logger.warning(f"AD BLOCKING ENDED after {blocking_elapsed:.1f}s (stopped by {stopper})")

            # Update overlay (respect pause state and static screen suppression)
            # Static screen suppression: don't block still ads (paused video, landing pages)
            # so user can interact with UI
            should_show_blocking = (
                self.ad_detected and
                self.blocking_source and
                not self.is_blocking_paused() and
                not self.static_blocking_suppressed and
                not self.config.no_blocking  # Allow disabling for testing
            )

            if self.ad_blocker:
                if should_show_blocking:
                    self.ad_blocker.show(
                        self._display_source(),
                        ocr_trigger_text=self._first_match_for_overlay(),
                    )
                else:
                    self.ad_blocker.hide()

            # Also control audio based on blocking state (same logic)
            # But respect ad_blocker test mode - don't unmute during tests
            if self.audio:
                if should_show_blocking:
                    self.audio.mute()
                elif not (self.ad_blocker and self.ad_blocker.is_test_mode_active()):
                    self.audio.unmute()

    def ml_worker(self):
        """OCR processing thread."""
        # Lower priority so video passthrough takes precedence
        try:
            os.nice(10)  # Higher nice = lower priority
        except OSError:
            pass  # May fail without permissions
        logger.info("OCR worker thread started")
        time.sleep(2)

        if self.frame_capture is None:
            logger.error("Frame capture not initialized")
            return

        logger.info(f"Using HTTP snapshot at {self.frame_capture.snapshot_url}")

        # OCRProcess handles timeout internally - no ThreadPoolExecutor needed

        while self.running:
            try:
                # Pause when HDMI signal is lost to prevent memory leak from repeated timeouts
                if self._hdmi_signal_lost:
                    time.sleep(1.0)
                    continue

                start_time = time.time()
                frame = self.frame_capture.capture()
                capture_time = (time.time() - start_time) * 1000

                if frame is None:
                    time.sleep(0.5)
                    continue

                self.frame_count += 1

                # Scene change detection (with max skip cap to catch missed ads)
                scene_changed = self.is_scene_changed(frame)
                now = time.time()

                # Clear the post-safeguard freeze ONLY when the OCR text
                # meaningfully changes — i.e. the stream actually resumed.
                # A frozen stream pixel-jitters (so is_scene_changed is
                # unreliable) but its OCR text stays ~identical; a real
                # ad/content shows clearly different text. difflib ratio
                # tolerates OCR's frame-to-frame char jitter on the SAME
                # frozen frame (stays >0.9) while a genuine change is <0.7.
                if self._safeguard_freeze_active:
                    _cur_txt = _norm_alnum(' '.join(self.last_ocr_texts or []))
                    if _cur_txt and self._safeguard_freeze_text:
                        _sim = difflib.SequenceMatcher(
                            None, _cur_txt,
                            self._safeguard_freeze_text).ratio()
                    else:
                        _sim = 1.0  # no text yet → treat as still frozen
                    if _sim < 0.7:
                        logger.info(
                            f"[SAFEGUARD] Stream resumed (OCR text changed, "
                            f"sim={_sim:.2f}) — clearing freeze suppression")
                        self._safeguard_freeze_active = False

                # Track static screen state for suppression of still-ad blocking
                if scene_changed:
                    # Screen became dynamic - reset static tracking
                    if self.static_blocking_suppressed and self.screen_became_dynamic_time == 0:
                        # First scene change after suppression - start cooldown
                        self.screen_became_dynamic_time = now
                        logger.info(f"[Static] Screen became dynamic - cooldown {self.DYNAMIC_COOLDOWN}s before allowing blocking")
                    self.static_since_time = 0
                    self.static_ocr_count = 0
                else:
                    # Screen is static - track duration
                    self.static_ocr_count += 1
                    if self.static_since_time == 0:
                        self.static_since_time = now

                # Check if we should suppress blocking due to static screen
                static_time = (now - self.static_since_time) if self.static_since_time > 0 else 0
                # Strong-ad-signal override: if OCR has matched a video-ad-only
                # keyword (Skip in / Skip Ad / Ad N of M / Ad countdown / Ad with
                # timestamp / Visit advertiser) within the last STRONG_AD_HOLD_SECONDS,
                # the screen is definitely showing an active video ad and we
                # should NOT suppress — even if pixels are static (low-motion
                # graphic ads exist). Also force-clears suppression if it's
                # already on, so a strong signal arriving mid-suppression
                # immediately revives blocking instead of waiting for the
                # next scene change + cooldown.
                strong_ad_recent = (now - self.last_strong_ad_time) < self.STRONG_AD_HOLD_SECONDS

                if self.static_blocking_suppressed and strong_ad_recent:
                    # Strong video-ad signal arrived while suppression was on — clear it
                    # immediately. Don't wait for scene change + cooldown; a low-motion
                    # ad might never trigger a scene change in time.
                    logger.info("[Static] Strong ad signal detected — lifting suppression")
                    self.static_blocking_suppressed = False
                    self.screen_became_dynamic_time = 0
                elif (static_time >= self.STATIC_TIME_THRESHOLD or self.static_ocr_count >= self.STATIC_OCR_THRESHOLD) and not strong_ad_recent:
                    if not self.static_blocking_suppressed:
                        logger.info(f"[Static] Screen static for {static_time:.1f}s / {self.static_ocr_count} OCR cycles - suppressing blocking")
                        self.static_blocking_suppressed = True
                        self.screen_became_dynamic_time = 0  # Reset cooldown timer

                        # Accidental pause detection: if screen went static right after we skipped,
                        # we may have accidentally paused the video. Send PLAY to resume.
                        time_since_blocking_end = now - self.blocking_end_time if self.blocking_end_time > 0 else float('inf')
                        time_since_skip_success = now - self.last_skip_success_time if self.last_skip_success_time > 0 else float('inf')

                        if (time_since_blocking_end < self.PAUSE_DETECT_WINDOW and
                            time_since_skip_success < self.PAUSE_DETECT_WINDOW and
                            not self.accidental_pause_detected):
                            logger.warning(f"[PAUSE] Detected potential accidental pause! Screen static {time_since_blocking_end:.1f}s after blocking ended, {time_since_skip_success:.1f}s after skip. Sending PLAY...")
                            self.accidental_pause_detected = True  # Only try once per ad
                            if self.fire_tv_controller and self.fire_tv_controller.is_connected():
                                if self.fire_tv_controller.send_command("play"):
                                    logger.info("[PAUSE] PLAY command sent - video should resume")
                                else:
                                    logger.warning("[PAUSE] Failed to send PLAY command")

                        # Save screenshot as non-ad training data (still ads shouldn't be blocked)
                        if self.ad_detected:
                            self.screenshot_manager.save_static_ad_screenshot(frame)
                        # If currently blocking, hide the overlay
                        if self.ad_detected:
                            self._update_blocking_state()
                elif self.screen_became_dynamic_time > 0:
                    # In cooldown period after screen became dynamic
                    cooldown_elapsed = now - self.screen_became_dynamic_time
                    if cooldown_elapsed >= self.DYNAMIC_COOLDOWN:
                        logger.info(f"[Static] Cooldown complete - blocking re-enabled")
                        self.static_blocking_suppressed = False
                        self.screen_became_dynamic_time = 0

                        # Clear detection state from static + cooldown periods.
                        # OCR/d1 frames during the static window were on the
                        # paused content and during the cooldown were on the
                        # transitioning frames — neither is fresh evidence for
                        # the post-static screen. We must reset the trigger
                        # COUNTER too, not just the detected flag — otherwise
                        # the very next OCR match (which only needs count >= 1)
                        # immediately re-triggers blocking and the cooldown
                        # had no effect.
                        had_state = (
                            self.ocr_ad_detected or self.d1_ad_detected or
                            self.ocr_ad_detection_count > 0 or self.ad_detected
                        )
                        # Not stale if the ad's own UI was read in the last
                        # few seconds: the screen resumed into the next ad of
                        # the pod (Hulu's still card between ads, then "0:15
                        # | Ad"). Ending the block there showed the next ad
                        # for 1-2 s before it re-blocked (minus 2026-12-21,
                        # 4x in one evening).
                        if had_state and self._static_resume_into_live_ad():
                            logger.info("[Static] Screen resumed into a live ad "
                                        "(strong ad keyword just read) - keeping the block")
                            had_state = False
                        if had_state:
                            logger.info(
                                f"[Static] Clearing stale detection state "
                                f"(OCR={self.ocr_ad_detected}, d1={self.d1_ad_detected}, "
                                f"ocr_count={self.ocr_ad_detection_count})"
                            )
                            self.ocr_ad_detected = False
                            self.ocr_no_ad_count = 0
                            self.ocr_ad_detection_count = 0
                            self.d1_ad_detected = False
                            self.d1_no_ad_count = 0
                            self.d1_decision_history.clear()  # Clear d1 sliding window
                            # A block still active here was held over from the
                            # static period; end it rather than show it on
                            # the resumed content.
                            if self.ad_detected:
                                self._static_resume_release = True
                            self._update_blocking_state()  # Update combined state
                elif not self.static_blocking_suppressed:
                    # Normal state - not suppressed and not in cooldown
                    pass

                # Skip OCR processing if scene unchanged (unless forced or was blocking)
                settled_ad = self._unchanged_silent_ad('unchanged_ad_frames',
                                                       scene_changed, self.prev_frame_had_ad)
                if not self.ad_detected and not scene_changed and (
                        not self.prev_frame_had_ad or settled_ad):
                    self.scene_skip_count += 1
                    # Cap consecutive skips to catch ads that appear without scene change
                    if self.scene_skip_count < self.max_scene_skip:
                        if self.scene_skip_count % 10 == 1:
                            logger.info(f"OCR #{self.frame_count}: SKIPPED - scene unchanged (skipped {self.scene_skip_count} total)")
                        time.sleep(self._idle_backoff_sleep(self.scene_skip_count, 0.1))
                        continue
                    else:
                        logger.debug(f"OCR #{self.frame_count}: Force run after {self.scene_skip_count} skips")

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Run OCR. OCRProcess returns None when it could NOT run
                # (hard timeout + worker kill, or worker error) and a list —
                # possibly empty — when it did.
                ocr_results = self.ocr.ocr(frame_rgb)
                ocr_time = (time.time() - start_time) * 1000 - capture_time

                if ocr_results is None:
                    # ABSENCE OF EVIDENCE. OCR never saw this frame, so it has
                    # no opinion about it. Previously this incremented the
                    # no-ad counter, which made the block drop *because the
                    # picture got harder to read*: recognition latency scales
                    # with the number of text regions, so a text-dense ad
                    # frame (pharma fine print, terms-and-conditions wall,
                    # a legal disclaimer card) is exactly what pushes
                    # inference past the hard timeout. Three of those in a row
                    # unblocked a live ad; once the wall of text passed, OCR
                    # got fast again, re-read the same ad and re-blocked it.
                    # The user sees the ad flash through mid-break.
                    # Now the counters are left untouched: the block holds on
                    # the evidence it already had. This cannot hold forever —
                    # d1 keeps voting independently, the OCR-degraded
                    # fallback below lets d1 stop an OCR-source block, and
                    # MAX_BLOCKING_DURATION still caps everything.
                    self.ocr_failure_streak += 1
                    if self.ocr_failure_streak == 1 or self.ocr_failure_streak % 10 == 0:
                        logger.warning(
                            f"OCR #{self.frame_count}: no result "
                            f"(streak {self.ocr_failure_streak}) — holding "
                            f"detection state, counters unchanged"
                            + (" [blocking]" if self.ad_detected else ""))
                    # A degraded OCR may need d1 to end an OCR-source block.
                    if self.ad_detected:
                        self._update_blocking_state()
                    continue

                self.ocr_failure_streak = 0

                # Empty list = OCR ran and genuinely saw no text. That IS
                # no-ad evidence (blank frame, black transition, plain video).
                if not ocr_results:
                    self.ocr_no_ad_count += 1
                    self.ocr_ad_detection_count = 0
                    if self.ocr_ad_detected and self._ocr_says_stop():
                        self.ocr_ad_detected = False
                        logger.info(f"OCR: ad no longer detected (after {self._effective_ocr_stop_threshold()} no-results)")
                        self._update_blocking_state()
                    continue

                # Check for Fire TV ADB authorization dialog (if waiting for auth)
                if self.fire_tv_setup and ocr_results:
                    # Convert OCR results to format expected by Fire TV checker
                    ocr_text_list = ocr_results if ocr_results else []
                    if self._check_ocr_for_fire_tv_dialog(ocr_text_list):
                        logger.info("[FireTV] ADB authorization dialog detected on screen!")

                ad_detected, matched_keywords, all_texts, is_terminal = self.ocr.check_ad_keywords(ocr_results)

                # Store OCR texts and check for home screen / video interface keywords
                self.last_ocr_texts = all_texts
                self.last_ocr_texts_time = time.time()
                if getattr(self, 'cadence', None) is not None:
                    self.cadence.graphics.note(all_texts)

                # Feed every frame's text to autonomous mode's music-drift
                # detector. It watches for an H:MM:SS runtime, which is on
                # screen in ~0.2% of frames, so sampling it at the drift
                # check's own ~34s cadence never accumulated enough evidence
                # to fire. This loop sees every frame.
                if self.autonomous_mode is not None:
                    try:
                        self.autonomous_mode.observe_ocr_text(all_texts)
                    except Exception as e:
                        logger.debug(f"observe_ocr_text failed: {e}")

                # Periodic non-ad screenshot sampler. Captures the current
                # frame as training data when content is unambiguously not
                # an ad: no ad keywords matched this frame, ad blocker not
                # currently showing, no static-screen suppression active,
                # and the per-sample cooldown has elapsed. Dedup +
                # blank-rejection in ScreenshotManager prevents flooding.
                # Tuned conservatively (90s default) to avoid pressuring
                # the OCR loop / disk IO.
                try:
                    _nonad_now = time.time()
                    if (_nonad_now - self._last_nonad_sample_time
                            >= self.NONAD_SAMPLE_INTERVAL
                            and not matched_keywords
                            and frame is not None
                            and self.ad_blocker is not None
                            and not getattr(self.ad_blocker, 'is_visible',
                                            False)
                            and not getattr(self, 'static_blocking_suppressed',
                                            False)
                            and self.screenshot_manager is not None):
                        self.screenshot_manager.save_non_ad_screenshot(frame)
                        self._last_nonad_sample_time = _nonad_now
                except Exception as _e:
                    logger.debug(
                        f"[NonAdSampler] skipped: {_e}")

                # Track OCR-text stability for EARLY frozen-stream
                # detection. Non-empty text only (empty OCR = content /
                # transition, not a frozen ad frame). difflib ratio
                # tolerates OCR's per-frame char jitter on the SAME frame
                # (>0.93) while a real change (incl. a decrementing
                # countdown) drops it well below.
                _now_fs = time.time()
                _cur_norm = _norm_alnum(' '.join(all_texts or []))
                if not _cur_norm:
                    self._ocr_text_stable_since = 0.0
                    self._ocr_text_stable_norm = ''
                    self._ocr_text_frozen_for = 0.0
                else:
                    if (not self._ocr_text_stable_norm or difflib.SequenceMatcher(
                            None, _cur_norm, self._ocr_text_stable_norm
                            ).ratio() < 0.93):
                        self._ocr_text_stable_norm = _cur_norm
                        self._ocr_text_stable_since = _now_fs
                        self._ocr_text_frozen_for = 0.0
                    else:
                        self._ocr_text_frozen_for = (
                            _now_fs - self._ocr_text_stable_since)
                if matched_keywords:
                    self.last_matched_keywords = matched_keywords
                    # Feed the ad clock. Prefer the ad's own remaining-time
                    # readout; fall back to "skip in N", which only bounds the
                    # start of the skip window and so can hold a block but must
                    # never end one.
                    if self.AD_COUNTDOWN_ENABLED:
                        try:
                            from ad_countdown import (parse_ad_remaining,
                                                      parse_skip_in_candidates,
                                                      has_skip_countdown_label,
                                                      SKIP_LABEL_ASSUMED_S)
                            secs = parse_ad_remaining(all_texts)
                            if secs is not None:
                                self.ad_countdown.observe(secs, is_skip_bound=False)
                                self.ad_clock_stats['parsed'] += 1
                                self.ad_clock_stats['last_value'] = secs
                            else:
                                # Several numbers per frame can look like the
                                # countdown; the tracker picks the one that fits
                                # the clock it is already running.
                                cands = parse_skip_in_candidates(all_texts)
                                skip_s = self.ad_countdown.observe_candidates(
                                    cands, is_skip_bound=True) if cands else None
                                if skip_s is not None:
                                    self.ad_clock_stats['parsed'] += 1
                                    self.ad_clock_stats['real_digit'] += 1
                                    self.ad_clock_stats['last_value'] = f"skip:{skip_s}"
                                elif has_skip_countdown_label(all_texts):
                                    # "Skip in" with the digit unreadable.
                                    # Measured live: 0 of 36 in-block frames on
                                    # a Disney+ pre-roll yielded a number while
                                    # the label was plainly on screen. The label
                                    # alone still states a fact -- the skip gate
                                    # has not opened, so the ad is definitely
                                    # still running. Assume the usual ~5s gate;
                                    # it refreshes while the label keeps being
                                    # read and lapses once it goes. Marked
                                    # skip-bound so it can hold a block but can
                                    # never declare the ad over.
                                    self.ad_countdown.observe(SKIP_LABEL_ASSUMED_S,
                                                              is_skip_bound=True,
                                                              synthetic=True)
                                    self.ad_clock_stats['parsed'] += 1
                                    self.ad_clock_stats['assumed'] += 1
                                    self.ad_clock_stats['last_value'] = 'skip-label'
                        except Exception as e:
                            logger.debug(f"ad countdown parse failed: {e}")
                    # Record timestamp if any "strong" keyword (Skip in / Skip Ad /
                    # Ad with timestamp / etc.) was matched — used by the static
                    # suppressor to keep its hands off active video ads. See
                    # STRONG_AD_KEYWORD_NAMES in __init__.
                    if any(kw in self.STRONG_AD_KEYWORD_NAMES for kw, _ in matched_keywords):
                        self.last_strong_ad_time = time.time()
                    if any(kw in self.AD_PLAYER_UI_KEYWORD_NAMES for kw, _ in matched_keywords):
                        self.last_ad_player_ui_time = time.time()
                if all_texts:
                    combined_text = ' '.join(all_texts).lower()

                    # Home screen detection
                    self._update_home_screen(combined_text, matched_keywords)

                    # Video player interface detection (suppresses d1 false positives)
                    video_keywords_found = [kw for kw in self.video_interface_keywords if kw in combined_text]
                    if len(video_keywords_found) >= 2:  # Require 2+ keywords to confirm video interface
                        self.video_interface_detected = True
                        self.video_interface_detect_time = time.time()
                    elif time.time() - self.video_interface_detect_time > 5.0:  # Clear after 5s
                        self.video_interface_detected = False

                # Check for skip opportunity (for Fire TV ad skipping)
                # CONSERVATIVE APPROACH: Only try to skip ONCE per ad to avoid accidental pauses
                is_skippable, skip_text, countdown = check_skip_opportunity(all_texts)

                # Extract the ad's *own* countdown (Ad 0:30 etc.) — distinct
                # from the skip-button countdown above. Feeds a progress bar
                # in the blocking overlay so the user sees how long is left.
                ad_seconds_left = extract_ad_seconds_remaining(all_texts)
                if ad_seconds_left is not None:
                    self.ad_seconds_remaining = ad_seconds_left
                    self.ad_seconds_remaining_at = time.time()
                    if self.ad_blocker and hasattr(self.ad_blocker, 'set_ad_seconds_remaining'):
                        self.ad_blocker.set_ad_seconds_remaining(ad_seconds_left)

                # Calculate time since ad blocking started
                time_since_blocking = 0
                if self.ad_detected and self.blocking_start_time > 0:
                    time_since_blocking = time.time() - self.blocking_start_time

                # Track countdown transitions (for pre-emptive skip at 1->0)
                countdown_just_hit_zero = (
                    self.last_skip_countdown is not None and
                    self.last_skip_countdown == 1 and
                    (countdown == 0 or is_skippable)
                )

                # Update countdown tracking
                if countdown is not None:
                    self.last_skip_countdown = countdown
                    self.skip_countdown = countdown
                    self.last_skip_text = skip_text
                    if self.ad_blocker:
                        # 99 = special value meaning "OCR detected 'Skip in' but missed the digit"
                        if countdown == 99:
                            self.ad_blocker.set_skip_status(False, "Skip pending...")
                        else:
                            self.ad_blocker.set_skip_status(False, f"Skip in {countdown}s")
                elif is_skippable:
                    self.skip_countdown = 0
                    self.last_skip_countdown = 0

                # Only allow skip after delay period
                skip_delay_passed = time_since_blocking >= self.SKIP_DELAY_SECONDS

                # Check cooldown since last attempt
                time_since_attempt = time.time() - self.last_skip_attempt_time
                in_cooldown = time_since_attempt < self.SKIP_ATTEMPT_COOLDOWN

                # Determine if we should try to skip
                # Conditions: skippable, delay passed, haven't tried this ad, not in cooldown
                should_skip = (
                    is_skippable and
                    skip_delay_passed and
                    not self.skip_attempted_this_ad and
                    not in_cooldown
                )

                # Also skip on countdown 1->0 transition (pre-emptive)
                if countdown_just_hit_zero and not self.skip_attempted_this_ad and not in_cooldown:
                    should_skip = True
                    logger.info("[SKIP] Countdown hit zero - attempting skip")

                if should_skip:
                    self.skip_available = True
                    self.last_skip_text = skip_text

                    # Check if auto-skip is enabled
                    if not self.auto_skip_enabled:
                        logger.info(f"[SKIP] Skip available but auto-skip DISABLED. Text: '{skip_text}'")
                        if self.ad_blocker:
                            self.ad_blocker.set_skip_status(True, "Manual skip")
                    else:
                        self.skip_attempted_this_ad = True  # Mark as attempted - NO RETRIES
                        self.last_skip_attempt_time = time.time()

                        logger.warning(f"[SKIP] >>> Attempting skip (ONE attempt only). Text: '{skip_text}'")
                        if self.ad_blocker:
                            self.ad_blocker.set_skip_status(True, "Skipping...")

                        if self.try_skip_ad():
                            logger.info(f"[SKIP] Skip command sent! Unblocking after brief delay...")
                            # last_skip_success_time (the post-skip grace) is
                            # set by _unblock_after_skip once the ad is gone,
                            # not here: a press that misses often pauses the
                            # ad, and the grace counted that frozen ad's frames
                            # as no-ad and ended the block over it (minus
                            # 2026-12-20 06:31 and 09:08).
                            self._note_autonomous('skipped')
                            if self.ad_blocker:
                                self.ad_blocker.add_time_saved(30.0)

                            # After successful skip, immediately stop blocking
                            # Wait briefly for skip animation, then force unblock
                            pressed_at = time.time()

                            def _unblock_after_skip():
                                # Unblock only once the ad is gone. A press can
                                # miss (countdown not finished, focus elsewhere):
                                # unblocking blind at +1.5 s played the ad's
                                # sound until OCR re-blocked it (minus 04:49).
                                # But the first reads after a press lag the
                                # screen (transition frames still carry the ad's
                                # text), so judging the first one kept a
                                # successful skip blocked over the video for
                                # 30 s (05:47). Release on the first read from
                                # >= 1 s after the press that shows no ad; call
                                # it a miss only if every read for 6 s does.
                                settle, window = pressed_at + 1.0, pressed_at + 6.0
                                seen_t = 0.0
                                gone = False
                                time.sleep(1.0)
                                while time.time() < window:
                                    t = getattr(self, 'last_ocr_texts_time', 0.0)
                                    if t > max(seen_t, settle):
                                        seen_t = t
                                        if not self._ad_still_showing_after_skip(self.last_ocr_texts):
                                            gone = True
                                            break
                                    time.sleep(0.2)
                                if not gone and seen_t > settle:
                                    retry = not getattr(self, "_skip_retry_used", False)
                                    self._skip_retry_used = True
                                    if retry:
                                        self.skip_attempted_this_ad = False
                                    logger.info(
                                        "[SKIP] Ad still on screen 6 s after the skip press "
                                        f"({' | '.join(map(str, self.last_ocr_texts))[:80]!r}) — "
                                        f"keeping the block{'; one retry' if retry else ''}")
                                    if self.ad_blocker:
                                        self.ad_blocker.set_skip_status(False, "Skip missed")
                                    self._resume_if_skip_paused(pressed_at)
                                    return
                                if gone:
                                    # The skip worked: start the end-card
                                    # grace, dated from the press as before,
                                    # so the next ad in a pod is not held off
                                    # any longer.
                                    self.last_skip_success_time = pressed_at
                                if not self.ad_detected:
                                    return   # the block already ended on its own
                                logger.info("[SKIP] Forcing unblock after skip")
                                self.ocr_ad_detected = False
                                self.d1_ad_detected = False
                                self.ocr_no_ad_count = self._effective_ocr_stop_threshold()
                                # Hand the end of the block to the decision tick
                                # (blocking_source stays set): ending it here left
                                # d1 vote history full of the ad's "yes"
                                # votes, so the next decision logged "d1 detected
                                # ad" and could re-arm, and the end was logged
                                # "stopped by unknown" (3x in 25 min on minus).
                                self._skip_release = True
                                # And drop the ad's votes now, so d1 thread
                                # can't re-flag it before that tick runs.
                                self.d1_decision_history.clear()
                                if self.ad_blocker:
                                    self.ad_blocker.hide()
                                if self.audio:
                                    self.audio.unmute()
                            threading.Thread(target=_unblock_after_skip, daemon=True).start()
                        else:
                            logger.warning(f"[SKIP] Skip command failed (device not connected?)")

                elif is_skippable and not skip_delay_passed:
                    wait_remaining = int(self.SKIP_DELAY_SECONDS - time_since_blocking)
                    if wait_remaining > 0 and self.ad_blocker:
                        self.ad_blocker.set_skip_status(False, f"Wait {wait_remaining}s")

                elif is_skippable and self.skip_attempted_this_ad:
                    # Already tried - don't retry (this prevents pause spam)
                    pass

                elif is_skippable and in_cooldown:
                    remaining = int(self.SKIP_ATTEMPT_COOLDOWN - time_since_attempt)
                    logger.debug(f"[SKIP] In cooldown, {remaining}s remaining")

                elif not is_skippable and countdown is None:
                    # No skip button detected
                    if self.skip_available:
                        logger.info("[SKIP] Skip button no longer visible")
                    self.skip_available = False
                    self.skip_countdown = None
                    if self.ad_blocker:
                        self.ad_blocker.set_skip_status(False, None)

                # Bare "Sponsored" with no STRONG video-ad keyword (skip in /
                # visit advertiser / countdown / Ad N of M) seen within
                # STRONG_AD_HOLD_SECONDS is a home/promo tile, not a video ad
                # ("Sponsored · Peel to collect", "Sponsored · Date prisa").
                # The old discriminator was _hdmi_audio_present(), but home
                # and promo screens DO carry audio (autoplay previews, music),
                # so it let a static sponsored tile hold a block for ~10 min
                # in production. strong-ad-recent is the reliable signal:
                # real video ads show skip/countdown alongside "Sponsored"
                # within a few seconds (d1 independently covers any genuine
                # sponsored-only video ad, so OCR can safely stay strict).
                strong_ad_recent = ((time.time() - self.last_strong_ad_time)
                                    < self.STRONG_AD_HOLD_SECONDS)
                weak_only = (len(matched_keywords) > 0 and
                             all(kw in self.WEAK_AD_KEYWORD_NAMES
                                 for kw, _ in matched_keywords))

                since_skip = time.time() - self.last_skip_success_time
                in_skip_grace = (self.last_skip_success_time > 0
                                 and since_skip < self.SKIP_UNBLOCK_GRACE_SECONDS)

                suppress_reason = None
                if ad_detected and is_terminal:
                    # Never drop a keyword hit without a trace.
                    suppress_reason = (
                        f"looks like terminal/code content "
                        f"(would have been {[kw for kw, _ in matched_keywords]})")
                if ad_detected and not is_terminal:
                    keywords_found = [kw for kw, txt in matched_keywords]
                    if in_skip_grace:
                        # Just skipped — this is the dying ad's end-card /
                        # transition. Route to no-ad so the block decays and
                        # cannot re-arm (don't let stale 'skip in' on the
                        # end-card keep it alive).
                        suppress_reason = (
                            f"post-skip grace ({since_skip:.1f}s of "
                            f"{self.SKIP_UNBLOCK_GRACE_SECONDS:.0f}s)")
                    elif self.home_screen_detected:
                        suppress_reason = (f"home screen detected "
                                           f"(would have been {keywords_found})")
                    elif self._bare_ad_uncorroborated(keywords_found,
                                                      strong_ad_recent):
                        suppress_reason = (
                            f"bare {keywords_found} with nothing agreeing "
                            f"(texts {all_texts[:3]})")
                    elif weak_only and not strong_ad_recent:
                        suppress_reason = (
                            f"weak-only {keywords_found}, no strong ad "
                            f"keyword in {self.STRONG_AD_HOLD_SECONDS:.0f}s "
                            f"(texts {all_texts[:3]})")

                real_ad_frame = (ad_detected and not is_terminal
                                 and suppress_reason is None)

                if real_ad_frame:
                    self.transition_hold_start = 0.0  # ad present → reset gap timer
                    self.ocr_ad_detection_count += 1
                    self.ocr_no_ad_count = 0
                    self.last_ocr_ad_time = time.time()

                    # Transience guard: require ≥OCR_TRANSIENCE_MIN_FRAMES
                    # consecutive OCR-matched frames before firing the
                    # FIRST block. Rejects single-frame OCR misreads
                    # (movie billboard with "SKIP", a sign in a scene
                    # reading "Sponsored", caption text that contains an
                    # ad-keyword word). Real ad UIs keep the keyword
                    # visible continuously so they clear the threshold
                    # within 1-2 OCR cycles (~500-1000ms penalty).
                    #
                    # Fast-fire on 1 frame (skip the dwell) when ANY of:
                    #   - a DEFINITIVE ad-UI keyword matched (skip in / skip
                    #     ad / ad countdown / ad N of M / ad with timestamp /
                    #     visit advertiser / video will play after ad) — these
                    #     never occur as a 1-frame show-content artifact, so
                    #     the transience guard buys nothing but latency here.
                    #   - d1 is also asserting ad, OR ASR confirms marketing
                    #     language — corroboration makes the artifact case
                    #     vanishingly rare.
                    # The 2-frame dwell still protects ambiguous matches
                    # (bare 'sponsored', weak keywords) that CAN be artifacts.
                    definitive_ocr = any(
                        kw in self.DEFINITIVE_AD_KEYWORD_NAMES
                        for kw in keywords_found)
                    fast_fire = (definitive_ocr
                                 or self.d1_ad_detected
                                 or self._d1_recent_confident_ad()
                                 or self._asr_verdict() == 'confirm')
                    required_frames = (1 if fast_fire
                                       else self.OCR_TRANSIENCE_MIN_FRAMES)

                    if (self.ocr_ad_detection_count >= required_frames
                            and not self.ocr_ad_detected):
                        self.ocr_ad_detected = True
                        if required_frames > 1:
                            logger.info(
                                f"OCR ad-detection confirmed after "
                                f"{self.ocr_ad_detection_count}-frame "
                                f"dwell (transience guard)")
                    elif (self.ocr_ad_detection_count < required_frames
                            and not self.ocr_ad_detected):
                        # Logged at INFO so the user can see why blocking
                        # didn't fire — a single-frame OCR hit awaiting
                        # confirmation from the next cycle.
                        logger.info(
                            f"OCR ad-detection pending dwell "
                            f"({self.ocr_ad_detection_count}/"
                            f"{required_frames} frames, keywords="
                            f"{keywords_found})")
                    logger.info(f"OCR detected ad keywords: {keywords_found}")
                    self.screenshot_manager.save_ad_screenshot(frame, matched_keywords, all_texts)
                    self._contrib_offer(frame, 'ocr')
                    self.add_detection('OCR', all_texts, matched_keywords)
                else:
                    # Suppressed (home/weak-sponsored) OR no ad keyword at all.
                    # CRITICAL: route this into the no-ad accounting so an
                    # active block actually DECAYS. The old code only logged
                    # on suppression and fell through without touching
                    # ocr_no_ad_count, so a static suppressed 'sponsored'
                    # screen froze the counters and the block never stopped.
                    if suppress_reason is not None:
                        logger.info(f"OCR suppressed - {suppress_reason}")

                    # Transition frame (black/solid) between ads: hold block.
                    is_transition, transition_type = self._is_transition_frame(frame)
                    if self.ad_detected and self._transition_hold_active(is_transition):
                        logger.info(f"OCR #{self.frame_count}: Transition frame ({transition_type}) - holding block")
                    else:
                        self.ocr_no_ad_count += 1
                        self.ocr_ad_detection_count = 0

                        if self.ocr_ad_detected and self._ocr_says_stop():
                            self.ocr_ad_detected = False
                            logger.info(f"OCR: ad no longer detected (after {self._effective_ocr_stop_threshold()} no-ads)")

                self._update_blocking_state()

                # Log
                total_time = (time.time() - start_time) * 1000
                blocking_info = self._ocr_log_blocking_tag()

                if all_texts:
                    text_preview = ' | '.join(all_texts)[:120]
                    logger.info(f"OCR #{self.frame_count}: cap={capture_time:.0f}ms ocr={ocr_time:.0f}ms{blocking_info} - {text_preview}")
                elif self.frame_count % 10 == 0:
                    logger.info(f"OCR #{self.frame_count}: cap={capture_time:.0f}ms ocr={ocr_time:.0f}ms, no text{blocking_info}")

                self.prev_frame = frame.copy()
                self.prev_frame_had_ad = ad_detected and not is_terminal
                self.scene_skip_count = 0  # Reset skip counter after processing

                # Periodic garbage collection to prevent memory leak
                if self.frame_count % 100 == 0:
                    gc.collect()

            except Exception as e:
                logger.exception(f"OCR worker error: {e}")

            time.sleep(0.1)

        logger.info("OCR worker thread stopped")

    def d1_worker(self):
        """d1 processing thread."""
        # Lower priority so video passthrough takes precedence
        try:
            os.nice(10)  # Higher nice = lower priority
        except OSError:
            pass  # May fail without permissions
        logger.info("d1 worker thread started")
        time.sleep(3)

        if self.frame_capture is None:
            logger.error("Frame capture not initialized for d1")
            return

        if not self.d1 or not self.d1.is_ready:
            logger.error("d1 not ready")
            return

        d1_image_path = f'/dev/shm/minus_d1_frame_{os.getpid()}.jpg'

        # DeciderProcess handles the hard timeout internally - no ThreadPoolExecutor needed

        while self.running:
            try:
                # Pause when HDMI signal is lost to prevent memory leak from repeated timeouts
                if self._hdmi_signal_lost:
                    time.sleep(1.0)
                    continue

                # d1 false-positive cooldown: user paused during a
                # d1-only block recently → don't run d1 inference at
                # all for 5 min. Stops repeat-trigger on the same misclassified
                # content even if it stays on screen. OCR keeps running.
                if self.is_d1_user_paused():
                    # d1_frame_count doesn't increment in this branch, so
                    # gate the log on wall-clock time instead.
                    now = time.time()
                    if (now - getattr(self, '_d1_pause_last_log', 0)) >= 30:
                        self._d1_pause_last_log = now
                        logger.info(
                            f"d1: skipping inference — user-feedback "
                            f"cooldown ({self.d1_paused_until - now:.0f}s "
                            f"remaining)")
                    time.sleep(1.0)
                    continue

                start_time = time.time()
                frame = self.frame_capture.capture()

                if frame is None:
                    time.sleep(0.5)
                    continue

                self.d1_frame_count += 1

                # Scene change detection (with max skip cap)
                d1_changed = self.is_d1_scene_changed(frame)
                d1_settled_ad = self._unchanged_silent_ad('d1_unchanged_ad_frames',
                                                          d1_changed, self.d1_prev_frame_had_ad)
                if not self.ad_detected and not d1_changed and (
                        not self.d1_prev_frame_had_ad or d1_settled_ad):
                    self.d1_scene_skip_count += 1
                    # Cap consecutive skips to catch ads
                    if self.d1_scene_skip_count < self.d1_max_scene_skip:
                        if self.d1_scene_skip_count % 10 == 1:
                            logger.info(f"d1 #{self.d1_frame_count}: SKIPPED - scene unchanged (skipped {self.d1_scene_skip_count} total)")
                        time.sleep(self._idle_backoff_sleep(self.d1_scene_skip_count, 0.5))
                        continue
                    else:
                        logger.debug(f"d1 #{self.d1_frame_count}: Force run after {self.d1_scene_skip_count} skips")

                cv2.imwrite(d1_image_path, frame)

                # Run d1 - DeciderProcess has a hard timeout with process kill
                is_ad, response, elapsed, confidence = self.d1.detect_ad(d1_image_path)

                # Check if d1 was killed (response will be "KILLED")
                if response == "KILLED":
                    logger.warning(f"d1 #{self.d1_frame_count}: KILLED after {elapsed:.1f}s - worker restarted")
                    self.d1_prev_frame = frame.copy()
                    self.d1_scene_skip_count = 0
                    continue

                # Discard slow d1 responses - scene likely changed during inference
                D1_MAX_RELEVANT_TIME = 2.0
                if elapsed > D1_MAX_RELEVANT_TIME:
                    ad_status = "AD" if is_ad else "NO-AD"
                    response_preview = response[:30] if response else "no response"
                    logger.warning(f"d1 #{self.d1_frame_count}: {elapsed:.1f}s [{ad_status}] DISCARDED (took >{D1_MAX_RELEVANT_TIME}s) \"{response_preview}\"")
                    self.d1_prev_frame = frame.copy()
                    self.d1_scene_skip_count = 0
                    time.sleep(0.5)
                    continue

                # Add decision to sliding window history with confidence
                now = time.time()
                self._add_d1_decision(is_ad, confidence)

                # Cache the most-recent d1-AD-verdict frame for user
                # feedback (see D1_FALSE_POSITIVE_COOLDOWN block in
                # __init__). If the user later pauses during a d1-only
                # block, this is the frame we save to non_ads/ as the
                # misclassification example.
                if is_ad:
                    with self._state_lock:
                        self.last_d1_ad_frame = frame.copy()
                        self.last_d1_ad_frame_time = now
                    self._contrib_offer(frame, 'd1', confidence)

                # Track state changes for waffle detection and logging
                current_state = 'ad' if is_ad else 'no-ad'
                if self.d1_last_state is not None and current_state != self.d1_last_state:
                    time_since_last_change = now - self.d1_state_change_time
                    if time_since_last_change < 15.0:  # Quick flip-flop
                        self.d1_waffle_count = min(self.d1_waffle_count + 1, 10)
                    self.d1_state_change_time = now
                self.d1_last_state = current_state

                # Update legacy counters (for logging and spastic detection)
                if is_ad:
                    self.transition_hold_start = 0.0  # ad present → reset gap timer
                    self.d1_consecutive_ad_count += 1
                    self.d1_no_ad_count = 0
                else:
                    # Check for transition frame - don't count as "no ad" if blocking
                    is_transition, transition_type = self._is_transition_frame(frame)
                    if self.ad_detected and self._transition_hold_active(is_transition):
                        logger.info(f"d1 #{self.d1_frame_count}: Transition frame ({transition_type}) - holding block")
                    else:
                        self.d1_no_ad_count += 1
                        # d1 "spastic" detection: save screenshot for training
                        if 2 <= self.d1_consecutive_ad_count <= 5:
                            self.screenshot_manager.save_d1_spastic_screenshot(frame, self.d1_consecutive_ad_count)
                        self.d1_consecutive_ad_count = 0

                # Get current agreement stats for logging
                ad_ratio, no_ad_ratio, total_decisions = self._get_d1_agreement()

                # Use sliding window approach for state changes
                prev_d1_ad_detected = self.d1_ad_detected

                if not self.d1_ad_detected:
                    # Not currently detecting - check if we should START
                    # If OCR already triggered blocking, d1 can confirm immediately
                    # Otherwise, d1 needs sliding window agreement to trigger alone
                    if self.ad_detected and self.blocking_source == "ocr" and is_ad:
                        # d1 confirming OCR detection - upgrade to "both" immediately
                        self.d1_ad_detected = True
                        logger.info(f"d1 confirming OCR detection: \"{response[:50] if response else ''}\"")
                    elif self._should_d1_start_blocking():
                        self.d1_ad_detected = True
                        self.d1_last_state_change = now
                        self.d1_cooldown_active = True
                        logger.warning(f"d1 detected ad (agreement: {ad_ratio*100:.0f}% of {total_decisions} decisions): \"{response[:50]}\"")
                        self.add_detection('d1', [response[:100]] if response else [])
                else:
                    # Currently detecting - check if we should STOP
                    if self._should_d1_stop_blocking():
                        self.d1_ad_detected = False
                        self.d1_last_state_change = now
                        self.d1_cooldown_active = True
                        self.d1_waffle_count = max(0, self.d1_waffle_count - 1)  # Decay on stable stop
                        logger.warning(f"d1: ad no longer detected (agreement: {no_ad_ratio*100:.0f}% no-ad of {total_decisions} decisions)")

                # Clear cooldown after minimum state duration
                if self.d1_cooldown_active and (now - self.d1_last_state_change) >= self.d1_min_state_duration:
                    self.d1_cooldown_active = False

                self._update_blocking_state()

                ad_status = "AD" if is_ad else "NO-AD"
                response_preview = response[:40] if response else "no response"
                logger.info(f"d1 #{self.d1_frame_count}: {elapsed:.1f}s [{ad_status}] conf={confidence:.0%} \"{response_preview}\"")

                # Add d1 detection to history whenever d1 detects an ad
                # (not just when d1 triggers blocking alone - also when confirming OCR)
                if is_ad:
                    self.add_detection('d1', [f"[AD] {response[:80]}" if response else "[AD]"])

                self.d1_prev_frame = frame.copy()
                self.d1_prev_frame_had_ad = is_ad
                self.d1_scene_skip_count = 0  # Reset skip counter after processing

                # Periodic garbage collection to prevent memory leak
                if self.d1_frame_count % 50 == 0:
                    gc.collect()

            except Exception as e:
                logger.exception(f"d1 worker error: {e}")

            time.sleep(0.5)

        # Clean up d1 frame file
        try:
            Path(d1_image_path).unlink(missing_ok=True)
        except Exception:
            pass

        logger.info("d1 worker thread stopped")

    def run(self):
        """Start the stream processing."""
        logger.info("Starting Minus...")

        # Status LEDs: if the user persisted the toggle as enabled, start the
        # animation thread now and show the "initializing" white pulse until
        # the rest of the boot sequence settles into idle / blocking / etc.
        if self.status_leds and self.status_leds.enabled:
            try:
                self.status_leds.start()
                self.status_leds.set_state("initializing")
            except Exception as e:
                logger.warning(f"Status LEDs start failed: {e}")

        # Start web UI early so it's accessible even when waiting for HDMI signal
        if HAS_WEBUI:
            try:
                self.webui = WebUI(
                    minus_instance=self,
                    port=self.config.webui_port,
                    ustreamer_port=self.config.ustreamer_port
                )
                self.webui.start()
                logger.info(f"Web UI available at http://0.0.0.0:{self.config.webui_port}")
            except Exception as e:
                logger.warning(f"Failed to start Web UI: {e}")
                self.webui = None

        # Check HDMI signal IMMEDIATELY - we want to show display ASAP (within 3-5s)
        # This is done BEFORE WiFi manager (which takes ~5s) to minimize startup delay
        signal_info = self.check_hdmi_signal()

        # If HDMI signal present, show loading display IMMEDIATELY
        # The loading mode uses videotestsrc (no ustreamer needed) so it starts instantly
        if signal_info and self.ad_blocker:
            logger.info("HDMI signal detected - showing loading display while initializing...")
            self.ad_blocker.start_loading_mode()

        # Start WiFi manager and monitor thread
        # If no WiFi, it will auto-start AP mode after 30 seconds
        if HAS_WIFI_MANAGER:
            try:
                self.wifi_manager = get_wifi_manager()

                # Define callbacks for AP mode events
                def on_ap_started():
                    logger.info("[WiFi] AP mode started - captive portal available")
                    self._set_led_state('wifi_setup')
                    if HAS_OVERLAY:
                        try:
                            overlay = SystemNotification(ustreamer_port=self.config.ustreamer_port)
                            overlay.show(
                                "Connect to WiFi: Minus\nPassword: minussetup\nOpen browser to configure",
                                duration=0,  # Persistent until AP stops
                                position='center'
                            )
                        except Exception as e:
                            logger.warning(f"Failed to show AP overlay: {e}")

                def on_ap_stopped():
                    logger.info("[WiFi] AP mode stopped - connected to WiFi")
                    self._set_led_state('idle')
                    if HAS_OVERLAY:
                        try:
                            overlay = SystemNotification(ustreamer_port=self.config.ustreamer_port)
                            overlay.hide()
                        except Exception as e:
                            logger.warning(f"Failed to hide AP overlay: {e}")

                self.wifi_manager._on_ap_started = on_ap_started
                self.wifi_manager._on_ap_stopped = on_ap_stopped

                # Start the WiFi monitor thread
                self.wifi_manager.start_monitor()
                logger.info("[WiFi] WiFi manager and monitor started")

                # Log current WiFi status
                status = self.wifi_manager.get_status()
                if status.connected:
                    logger.info(f"[WiFi] Connected to: {status.ssid} ({status.ip_address})")
                else:
                    logger.info("[WiFi] Not connected - AP will start in 30 seconds if no connection")
            except Exception as e:
                logger.warning(f"Failed to start WiFi manager: {e}")
                self.wifi_manager = None
        else:
            self.wifi_manager = None

        # Start health monitor early so status is available
        if self.health_monitor:
            self.health_monitor.start()
            logger.info("Health monitor started")

        # Note: HDMI check and start_loading_mode() already done above (before WiFi manager)
        # signal_info variable is already set from that earlier check

        # Start d1 preload in a background thread (non-blocking)
        # This runs while the loading display is showing and main startup continues
        d1_preloaded = False
        d1_preload_thread = None
        if self.d1_preload and self.d1:
            def _preload_d1():
                nonlocal d1_preloaded
                logger.info("Preloading d1 model in background thread...")
                d1_preloaded = self._load_d1_model()
                if d1_preloaded:
                    logger.info("d1 preload complete - model ready")

            d1_preload_thread = threading.Thread(target=_preload_d1, daemon=True)
            d1_preload_thread.start()
            logger.info("d1 preload started in background")

        # If no HDMI signal, handle the no-signal case
        if not signal_info:
            logger.warning("No HDMI signal detected - starting in no-signal mode")
            # Start display in no-signal mode to show "NO HDMI INPUT"
            no_signal_display_ok = False
            if self.ad_blocker:
                no_signal_display_ok = self.ad_blocker.start_no_signal_mode()
                if no_signal_display_ok:
                    logger.info("Display showing NO SIGNAL message - waiting for HDMI...")
                else:
                    logger.warning("Could not start no-signal display (DRM unavailable?) - waiting for HDMI without display")
            else:
                logger.warning("No ad_blocker available - waiting for HDMI without display")

            # Poll for HDMI signal every 2 seconds (even if no-signal display failed)
            self.running = not self._stop_requested

            # Reconnect the remote NOW rather than after the picture appears.
            #
            # A streaming stick that has put itself to sleep sends no picture,
            # and waking it takes a keypress -- which needs the remote. Device
            # setup used to run only after this loop saw a signal, so starting
            # with the stick asleep left no way to reach it: seen live, the
            # Fire TV's ADB answered in one second once Minus finally tried,
            # but Minus did not try for 5.5 minutes because it was waiting for
            # the picture only a keypress could bring back. It also left
            # autonomous mode's source wake with no controller to press Home on.
            self._start_device_setup_delayed(delay_seconds=5.0, known_only=True)

            # Autonomous mode too. It owns the "no signal -> press Home" wake,
            # and it used to start only after this wait loop saw a picture --
            # so with the remote connected but autonomous not yet running,
            # nothing would ever press the button. Its screen checks need the
            # d1 and frame capture, which do not exist yet; those degrade to
            # "screen unknown" until the full startup below attaches them and
            # calls start_if_enabled() again, which is a no-op once running.
            if self.autonomous_mode:
                self.autonomous_mode.set_ad_blocker(self)
                self.autonomous_mode.start_if_enabled()
            # Until start_display() below returns, startup owns the display;
            # see _on_hdmi_restored.
            self._startup_waiting_for_signal = True
            try:
                poll_count = 0
                while self.running:
                    time.sleep(2)
                    poll_count += 1
                    if poll_count % 15 == 0:  # Log every 30 seconds
                        logger.info("Still waiting for HDMI input...")

                    # Retry no-signal display periodically if it failed initially —
                    # but only once a TV is connected: with none it can't start,
                    # and retrying every 10 s logged 3 warnings each time (236x in
                    # 40 min on minus with the source and the TV off, 2026-10-16).
                    if (not no_signal_display_ok and self.ad_blocker and poll_count % 5 == 0
                            and _hdmi_output_connected()):
                        no_signal_display_ok = self.ad_blocker.start_no_signal_mode()
                        if no_signal_display_ok:
                            logger.info("No-signal display now working")

                    signal_info = self.check_hdmi_signal()
                    if signal_info:
                        width, height, fps = signal_info
                        logger.info(f"HDMI signal detected: {width}x{height} @ {fps}fps - switching to loading mode")
                        # Switch to loading mode while we start the display
                        if self.ad_blocker:
                            self.ad_blocker.start_loading_mode()
                        break
            except KeyboardInterrupt:
                self.stop()
                return True

            if not self.running:
                self.stop()
                return True

        width, height, fps = signal_info
        logger.info(f"HDMI signal: {width}x{height} @ {fps}fps")

        # If ad_blocker doesn't have a loading/no-signal screen showing, start loading now
        # This ensures we always show loading during ustreamer startup
        if self.ad_blocker and self.ad_blocker.current_source not in ('loading', 'no_hdmi_device'):
            logger.info("Starting loading display while initializing...")
            self.ad_blocker.start_loading_mode()

        # Start ML threads flag - set early so threads can start
        self.running = not self._stop_requested

        # Start display (will transition from loading to live when ready)
        self._startup_waiting_for_signal = True
        try:
            display_ok = self.start_display()
        finally:
            self._startup_waiting_for_signal = False
        if not display_ok:
            logger.warning("Failed to start display - will retry in background")
            self.display_connected = False
            self.display_error = "Display output not available. Check HDMI-TX connection to TV/monitor."
            # Start retry loop in background
            self._start_display_retry_loop()
        else:
            self.display_connected = True
            self.display_error = None
            # Reset signal lost flag - display is running so signal is present
            # This fixes race condition where health monitor may have triggered
            # signal lost callback during startup before ustreamer was ready
            self._hdmi_signal_lost = False
            # Resume audio watchdog if it was paused during startup
            if self.audio:
                self.audio.resume_watchdog()
                self.audio.unmute()
            logger.info("Display running at 30 FPS with instant ad blocking")

        if self.ocr:
            self.ml_thread = threading.Thread(target=self.ml_worker, daemon=True)
            self.ml_thread.start()

            if PaddleOCR:
                all_keywords = PaddleOCR.AD_KEYWORDS_EXACT + PaddleOCR.AD_KEYWORDS_WORD
                logger.info(f"OCR watching for ad keywords: {all_keywords}")

        # Note: Health monitor and Web UI already started at beginning of run()

        # Start Fire TV setup early (runs in parallel with d1 loading)
        # 5 second delay ensures display is stable before scanning
        self._start_device_setup_delayed(delay_seconds=5.0)

        # Load d1 model and start worker thread
        # If d1_preload=True, wait for background preload to finish. Otherwise load now.
        if self.d1:
            if d1_preload_thread and d1_preload_thread.is_alive():
                # Wait for background preload to complete (should be nearly done by now)
                logger.info("Waiting for d1 preload to complete...")
                d1_preload_thread.join(timeout=60)  # Max 60s wait
                if d1_preload_thread.is_alive():
                    logger.warning("d1 preload still running after 60s, continuing anyway")
            elif not d1_preloaded and not self.d1_preload:
                # Load d1 now (d1_preload=False means wait for HDMI)
                logger.info("Loading d1 model after HDMI detected (d1_preload=False)...")
                d1_preloaded = self._load_d1_model()

            # Start d1 worker thread if model is loaded (check d1.is_ready).
            # Re-check self.d1: a failed preload sets it to None while we
            # were waiting on the join above.
            if self.d1 and self.d1.is_ready:
                self.d1_thread = threading.Thread(target=self.d1_worker, daemon=True)
                self.d1_thread.start()
                logger.info("d1 worker started (process-based with a hard timeout)")

        # Start night mode if it was enabled (persisted setting)
        if self.autonomous_mode:
            # Pass self (MinusAdBlocker) not self.ad_blocker (AdBlocker)
            # Autonomous mode needs: audio module, last_ocr_texts
            self.autonomous_mode.set_ad_blocker(self)
            if hasattr(self, 'd1') and self.d1:
                self.autonomous_mode.set_d1(self.d1)
            if hasattr(self, 'frame_capture') and self.frame_capture:
                self.autonomous_mode.set_frame_capture(self.frame_capture)

            # Track autonomous active/inactive transitions and reflect on the
            # status LEDs. Don't override blocking — when an ad is blocked
            # while autonomous is running, blocking visuals win and we'll
            # come back to autonomous after hide().
            self._autonomous_was_active = False
            def _on_autonomous_status(status):
                active = bool(status.get('active'))
                if active and not self._autonomous_was_active:
                    self._autonomous_was_active = True
                    if not self.blocking_active:
                        self._set_led_state('autonomous')
                elif not active and self._autonomous_was_active:
                    self._autonomous_was_active = False
                    if not self.blocking_active:
                        # Fall back to whatever baseline applies (paused?
                        # — unlikely while autonomous was running but possible).
                        self._set_led_state(self._baseline_led_state())
            self.autonomous_mode.set_status_callback(_on_autonomous_status)
            self.autonomous_mode.start_if_enabled()

        self._startup_complete = True
        logger.info("Minus running - press Ctrl+C to stop")

        # Monitor ustreamer
        try:
            restart_failures = 0
            while self.running:
                # Skip main loop restart if HDMI recovery is in progress (health monitor handles it)
                if self._hdmi_recovery_in_progress:
                    time.sleep(1)
                    continue

                # Skip restart if display is already disconnected (retry loop handles it)
                if not self.display_connected:
                    time.sleep(1)
                    continue

                # _restart_ustreamer() is replacing it (thermal switch, recovery)
                if getattr(self, '_ustreamer_restarting', False):
                    time.sleep(1)
                    continue

                if self.ustreamer_process and self.ustreamer_process.poll() is not None:
                    logger.warning("ustreamer process died, restarting...")
                    if not self.start_display():
                        restart_failures += 1
                        logger.error(f"Failed to restart display (attempt {restart_failures})")
                        # Don't exit - wait and retry (health monitor may also be handling this)
                        if restart_failures >= 5:
                            logger.error("Too many restart failures, exiting")
                            break
                        time.sleep(5)  # Wait before retry
                    else:
                        restart_failures = 0  # Reset on success
                        self.display_connected = True  # Update status
                        self.display_error = None
                time.sleep(1)
        except KeyboardInterrupt:
            pass

        self.stop()
        return True

    def stop(self):
        """Stop everything."""
        logger.info("Stopping...")
        self.running = False

        if getattr(self, 'contributor', None) is not None:
            self.contributor.stop()

        # Stop WiFi manager
        if hasattr(self, 'wifi_manager') and self.wifi_manager:
            self.wifi_manager.stop_monitor()
            # Stop AP mode if active
            if self.wifi_manager._ap_mode_active:
                self.wifi_manager.stop_ap_mode()
            self.wifi_manager = None

        # Stop night mode
        if self.autonomous_mode:
            self.autonomous_mode.destroy()
            self.autonomous_mode = None

        # Release IR transmitter PWM
        if self.ir_transmitter:
            try:
                self.ir_transmitter.shutdown()
            except Exception:
                pass
            self.ir_transmitter = None

        # Stop status-LED animation thread and blank the strip
        if self.status_leds:
            try:
                self.status_leds.stop()
            except Exception:
                pass
            self.status_leds = None

        # Stop Fire TV setup first
        if self.fire_tv_setup:
            self.fire_tv_setup.destroy()
            self.fire_tv_setup = None
            self.fire_tv_controller = None

        # Stop health monitor
        if self.health_monitor:
            self.health_monitor.stop()

        # Stop web UI
        if self.webui:
            self.webui.stop()

        # Clean up frame capture temp file
        if self.frame_capture:
            self.frame_capture.cleanup()

        if self.ustreamer_process:
            self.ustreamer_process.terminate()
            try:
                self.ustreamer_process.wait(timeout=5)
            except:
                self.ustreamer_process.kill()

        if getattr(self, 'cadence', None) is not None:
            self.cadence.stop()

        # Stop ASR BEFORE tearing down audio so any in-flight whisper-cli
        # subprocess can finish/timeout cleanly while the audio pipeline
        # is still alive.
        if self.asr:
            try:
                self.asr.stop()
            except Exception as e:
                logger.debug(f"ASR stop error: {e}")

        if self.audio:
            self.audio.destroy()

        if self.ad_blocker:
            self.ad_blocker.destroy()

        if self.ocr:
            self.ocr.release()

        if self.d1:
            self.d1.release()

        # Restore console settings (show cursor, unblank, restore dmesg level)
        restore_console()

        logger.info("Stopped")


def _install_shutdown_handlers(minus, timeout_s=None):
    """SIGTERM/SIGINT -> run() stops on the main thread -> exit, made robust.

    The handler only sets flags. run()'s loops see `running` go False within
    a couple of seconds and call stop() on the main thread. Stopping inside
    the handler re-entered whatever the main thread was in the middle of
    ("reentrant call inside BufferedWriter" when it was logging).

    `systemctl stop` delivers SIGTERM twice (the unit's ExecStop `kill -TERM`
    and then systemd's own), so a repeated signal is ignored: on 2026-10-17 a
    second one re-entered stop() and the stop hung until systemd's SIGKILL.
    If stopping takes longer than MINUS_SHUTDOWN_TIMEOUT_S the process exits
    anyway; that watchdog is started here and only waits on the event, so the
    handler never starts a thread."""
    if timeout_s is None:
        timeout_s = float(os.environ.get('MINUS_SHUTDOWN_TIMEOUT_S', '20'))
    stopping = threading.Event()

    def force_exit():
        # A daemon thread: it must not be writing a log line while the main
        # thread finishes and the interpreter finalizes ("could not acquire
        # lock for <stdout> at interpreter shutdown" -> abort). So no log on
        # waking (stop() logs "Stopping..." on the main thread), and none if
        # the interpreter is already on its way out.
        stopping.wait()
        time.sleep(timeout_s)
        if not sys.is_finalizing():
            logger.warning(f"Shutdown still running after {timeout_s:.0f}s - exiting anyway")
            logging.shutdown()
        os._exit(0)

    threading.Thread(target=force_exit, name='shutdown-timeout', daemon=True).start()

    def signal_handler(sig, frame):
        if stopping.is_set():
            return
        minus._stop_requested = True
        minus.running = False
        stopping.set()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    return signal_handler


def main():
    parser = argparse.ArgumentParser(
        description='Minus - HDMI passthrough with ML-based ad detection'
    )
    parser.add_argument(
        '--device', '-d',
        default='/dev/video0',
        help='Video device path (default: /dev/video0)'
    )
    parser.add_argument(
        '--screenshot-dir', '-s',
        default='screenshots',
        help='Directory to save screenshots (default: screenshots)'
    )
    parser.add_argument(
        '--check-signal',
        action='store_true',
        help='Just check HDMI signal and exit'
    )
    parser.add_argument(
        '--ocr-timeout',
        type=float,
        default=1.5,
        help='Skip OCR frames taking longer than this (seconds, default: 1.5)'
    )
    parser.add_argument(
        '--max-screenshots',
        type=int,
        default=0,
        help='Keep only this many recent screenshots (0=unlimited for training, default: 0)'
    )
    parser.add_argument(
        '--connector-id',
        type=int,
        default=None,
        help='DRM connector ID for HDMI output (auto-detected if not specified)'
    )
    parser.add_argument(
        '--plane-id',
        type=int,
        default=None,
        help='DRM plane ID for video overlay (auto-detected if not specified)'
    )
    parser.add_argument(
        '--webui-port',
        type=int,
        default=80,
        help='Web UI port (default: 80, requires root)'
    )
    parser.add_argument(
        '--no-ocr',
        action='store_true',
        help='Disable OCR processing (for testing)'
    )
    parser.add_argument(
        '--no-d1', '--no-d1',
        dest='no_d1',
        action='store_true',
        help='Disable the d1 decider (OCR-only, for testing)'
    )
    parser.add_argument(
        '--no-blocking',
        action='store_true',
        help='Disable all blocking overlays (for testing)'
    )

    args = parser.parse_args()

    # NOTE: Bandwidth fallback check moved to early init at top of file
    # (must run before GStreamer/DRM imports)

    config = MinusConfig(
        device=args.device,
        screenshot_dir=args.screenshot_dir,
        ocr_timeout=args.ocr_timeout,
        max_screenshots=args.max_screenshots,
        drm_connector_id=args.connector_id,
        drm_plane_id=args.plane_id,
        webui_port=args.webui_port,
        no_ocr=args.no_ocr,
        no_d1=args.no_d1,
        no_blocking=args.no_blocking,
    )

    minus = Minus(config)

    if args.check_signal:
        signal_info = minus.check_hdmi_signal()
        if signal_info:
            width, height, fps = signal_info
            print(f"HDMI signal detected: {width}x{height} @ {fps}fps")
            sys.exit(0)
        else:
            print("No HDMI signal detected")
            sys.exit(1)

    _install_shutdown_handlers(minus)

    minus.run()


if __name__ == '__main__':
    main()
