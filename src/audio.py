"""
Audio Passthrough for Stream Sentry.

Captures audio from HDMI-RX and outputs to HDMI-TX with mute control for ad blocking.

Features:
- Automatic error detection via GStreamer bus messages
- Watchdog thread to detect pipeline stalls
- Auto-restart on failure
- Auto-detection of HDMI capture device

Architecture:

    PLAYBACK BRANCH (always present, latency-critical):
        alsasrc (hw:X,0) -> audioconvert -> volume -> alsasink (hw:Y,0)
                                              ^
                                              | mute=true during ads

    ASR TAP BRANCH (optional, attached when AudioASRTap is passed in):
        alsasrc -> tee ─┬─► playback branch (above)
                        │
                        └─► leaky queue -> audioresample 48kHz/2ch -> 16kHz/1ch
                                          -> appsink -> AudioASRTap ring buffer
                                          -> snapshot_to_wav() for the ASR worker

    Tap branch is non-blocking: its queue is `leaky=downstream` so a slow
    consumer (the ASR worker falling behind) drops the oldest buffers rather
    than backpressuring the tee. Playback latency is identical with or
    without the tap branch present. See `_init_pipeline` for the exact
    pipeline string + the safety properties asserted by
    tests/test_audio_tap.py.
"""

import gc
import logging
import os
import re
import subprocess
import threading

import av_sync
import time
import wave

import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib
from gst_bus import drop_unconsumed_messages

logger = logging.getLogger(__name__)

# Timeout for GStreamer state changes (in nanoseconds)
GST_STATE_CHANGE_TIMEOUT = 5 * Gst.SECOND  # 5 seconds


def hdmiin_card_present() -> bool:
    """True when /proc/asound/cards names an HDMI-RX ('hdmiin') card."""
    try:
        with open('/proc/asound/cards', 'r') as f:
            return 'hdmiin' in f.read().lower()
    except OSError:
        return False


def detect_hdmi_capture_device() -> str:
    """
    Auto-detect the HDMI capture device by scanning ALSA cards.

    Looks for 'hdmiin' in the card name which indicates the HDMI-RX audio input.

    Returns:
        ALSA device string (e.g., 'hw:4,0') or 'hw:4,0' as fallback
    """
    try:
        # Read /proc/asound/cards to find hdmiin device
        with open('/proc/asound/cards', 'r') as f:
            cards_output = f.read()

        # Parse lines like: " 4 [rockchiphdmiin ]: rockchip_hdmiin - rockchip,hdmiin"
        for line in cards_output.split('\n'):
            if 'hdmiin' in line.lower():
                # Extract card number from start of line
                parts = line.strip().split()
                if parts and parts[0].isdigit():
                    card_num = parts[0]
                    device = f"hw:{card_num},0"
                    logger.info(f"[AudioPassthrough] Auto-detected HDMI capture device: {device}")
                    return device

        logger.warning("[AudioPassthrough] Could not find hdmiin in /proc/asound/cards, using fallback hw:4,0")
        return "hw:4,0"

    except Exception as e:
        logger.warning(f"[AudioPassthrough] Error detecting HDMI capture device: {e}, using fallback hw:4,0")
        return "hw:4,0"


class AudioPassthrough:
    """
    Audio passthrough from HDMI-RX to HDMI-TX.

    Uses GStreamer pipeline with volume element for instant mute control.
    Runs as a separate pipeline from video for simplicity and robustness.
    Includes automatic error recovery and watchdog monitoring.
    """

    # HDMI capture device candidates - we try these in order until one works
    # The card number can change depending on boot order
    HDMI_CAPTURE_DEVICES = ["hw:4,0", "hw:2,0", "hw:3,0", "hw:5,0"]

    def __init__(self, capture_device=None, playback_device="hw:0,0",
                 asr_tap=None):
        """
        Initialize audio passthrough.

        Args:
            capture_device: ALSA capture device (HDMI-RX) - auto-detected if None or "auto"
            playback_device: ALSA playback device (HDMI-TX)
            asr_tap: optional AudioASRTap instance. If passed, the pipeline
                will include a parallel `tee` branch that feeds 16kHz mono
                S16LE audio into the tap's ring buffer for ASR.
                The playback branch is unchanged whether asr_tap is set or
                not — same elements, same parameters, same latency budget.
                Passing None keeps the pre-ASR pipeline shape byte-identical
                (used by installs without faster-whisper present).
        """
        # Auto-detect capture device if not specified or set to "auto"
        if capture_device is None or capture_device == "auto":
            capture_device = detect_hdmi_capture_device()

        self.capture_device = capture_device
        self.playback_device = playback_device
        self.asr_tap = asr_tap
        if hdmiin_card_present():
            # The card named 'hdmiin' IS the HDMI input; every other card is an
            # HDMI output or the analog es8316 codec. Falling back to one of
            # those "works" but records silence forever: minus, 2026-11-28, the
            # HDMI-in pipeline missed PLAYING by a moment after a restart (the
            # source was re-syncing), start() moved on to hw:3,0 (es8316), and
            # every block was then held back by No Blocking Without Sound.
            self._capture_device_candidates = [capture_device]
        else:
            self._capture_device_candidates = self.HDMI_CAPTURE_DEVICES.copy()
            # Move the auto-detected/specified device to front of candidates list
            if capture_device in self._capture_device_candidates:
                self._capture_device_candidates.remove(capture_device)
            self._capture_device_candidates.insert(0, capture_device)
        self.pipeline = None
        self.volume = None
        self.bus = None
        self.is_muted = False
        self.is_running = False
        self._lock = threading.Lock()

        # Watchdog state
        self._watchdog_thread = None
        self._stop_watchdog = threading.Event()
        self._watchdog_paused = False  # Pause watchdog when HDMI is lost
        self._last_buffer_time = 0
        self._restart_count = 0
        self._watchdog_interval = 3.0  # Check every 3 seconds
        self._stall_threshold = 6.0  # Consider stalled if no buffer for 6s

        # Exponential backoff for restarts (no max limit - always try to recover)
        self._base_restart_delay = 1.0  # Start with 1 second delay
        self._max_restart_delay = 60.0  # Cap at 60 seconds
        self._current_restart_delay = self._base_restart_delay
        self._last_restart_time = 0
        self._consecutive_failures = 0

        # Track our PID for ALSA device ownership check
        self._our_pid = os.getpid()

        # Restart coordination - prevent multiple concurrent restarts
        self._restart_in_progress = False
        self._restart_lock = threading.Lock()  # Separate lock for restart coordination
        # True when the playback branch fell back to fakesink because HDMI-TX
        # is disconnected (capture + ASR tap still run; no TV audio out).
        self._playback_fakesink = False

        # A/V sync watchdog - periodic queue flush to prevent drift
        # The sync queue adds fixed delay but clock drift over time could cause issues
        # Flushing every 45 minutes resets the sync queue with minimal audio dropout (~300ms)
        self._sync_interval = 45 * 60  # 45 minutes between sync resets (currently disabled — see _sync_reset_enabled)
        self._last_sync_reset = 0

        # Rolling audio level history for the blocking-overlay visualizer.
        # Stores normalized RMS (0.0-1.0) samples of the mixer output. Kept
        # as a bounded deque so memory is O(1) over a 24h run.
        from collections import deque
        self._level_history = deque(maxlen=16)
        self._last_level_sample_time = 0.0
        # Only sample RMS every N seconds — full-rate would thrash the CPU
        # and we only need ~10 Hz updates for the bar visualizer.
        self._level_sample_interval = 0.1
        # Is anything playing? Measured before the mute, so a block doesn't
        # read as silence. Program audio sits around -26..-12 dBFS; menus
        # and paused screens are digital silence. See seconds_since_audible().
        self.AUDIBLE_DBFS = float(os.environ.get('MINUS_AUDIBLE_DBFS', '-55'))
        self._last_level_mono = 0.0
        self._last_audible_mono = 0.0
        self._level_since_mono = 0.0
        # Disabled: the sync-queue flush cannot cleanly recover the pipeline —
        # alsasink closes the PCM device when the pipeline goes to PAUSED mid-
        # flush, and with min-threshold-time on the upstream queue, nothing
        # short of a full pipeline restart wakes it back up. The flush has
        # therefore always triggered a full restart every fire (~ once per
        # 45min of uptime), which is the exact "spurious restart" we set out
        # to eliminate. Drift isn't a real concern here (provide-clock=false,
        # sync=false) and 48h+ runs without a working flush showed no A/V
        # sync issues. Set to True only if a proper drift-recovery mechanism
        # is added.
        self._sync_reset_enabled = False

        # ── A/V drift resync (Sep 2026) ───────────────────────────────────
        # The old approach (above) flushed the queue; that closes the ALSA
        # PCM and needs a full pipeline rebuild, which is why it's disabled.
        # This replaces it with something that never leaves PLAYING:
        #
        # Why drift exists at all: the HDMI source's audio clock and the
        # RK3588's HDMI-TX audio clock are independent crystals. alsasink
        # runs sync=false, so when the source is even a few ppm FASTER than
        # the sink the extra samples pile up in `syncqueue` — it sits at its
        # 300ms min-threshold floor after (re)start and creeps toward its
        # 500ms max-size-time, i.e. audio lags video by up to ~200ms extra
        # and then the queue saturates (overruns → glitches). 50ppm ≈ 180ms
        # per hour, so a long movie can drift audibly. (The other direction
        # self-corrects: a slower source just makes the queue dip and pause
        # briefly at the floor.)
        #
        # Detection: read syncqueue's current-level-time each watchdog tick;
        # drift = level - 300ms baseline. Correction: temporarily shrink the
        # queue to its baseline with leaky=downstream so it discards the
        # OLDEST backlog (the stale audio that is late), then restore. That
        # is a ~150-350ms skip forward with no PCM close, no restart, no
        # dropout — and we prefer to do it while muted (ad block) or while
        # the source is silent, so it's inaudible. A hard cap forces it
        # regardless once lag is clearly perceptible.
        self.SYNC_BASELINE_MS = 300.0   # == syncqueue min-threshold-time
        self.SYNC_MAX_MS = 500.0        # == syncqueue max-size-time
        # The baseline is no longer fixed: av_sync measures the video latency
        # and set_sync_delay() moves the baseline (and max = baseline +
        # SYNC_HEADROOM_MS) to match, live. 300 is only the value used until
        # the first measurement. See av_sync.py for why.
        self.SYNC_HEADROOM_MS = 200.0
        # Learned offset per display (EDID id), + = later audio. Owner's -/+.
        self.sync_offsets = {}
        self.legacy_trim_ms = None       # pre-per-display trim, migrated once
        self.on_sync_settings = None     # callback(dict) to persist offsets + delay
        self._display_id = 'unknown'
        self._display_name = 'unknown'
        self._calibrated_once = False
        import av_sync
        self._smoother = av_sync.DelaySmoother(band=40.0)
        self.video_latency_fn = None     # -> dict (see Minus._measure_video_latency) or None
        self.SYNC_AUTO = os.environ.get('MINUS_AV_AUTO', '1') != '0'
        self.CALIBRATE_INTERVAL_S = float(os.environ.get('MINUS_AV_CALIBRATE_S', '300'))
        self._calibrate_at = time.time() + 15.0
        self._last_calibration = None    # dict, for /api/audio/sync
        # NOTE the reachable drift range is 0..(SYNC_MAX - baseline) = 0..200ms:
        # the queue cannot hold more than max-size-time, so at drift ~200ms it
        # saturates and alsasrc starts overrunning. Thresholds must sit inside
        # that range (a unit test caught an unreachable 350 here).
        self.DRIFT_RESYNC_MS = float(os.environ.get('MINUS_AUDIO_DRIFT_RESYNC_MS', '100'))
        self.DRIFT_HARD_MS = float(os.environ.get('MINUS_AUDIO_DRIFT_HARD_MS', '170'))
        self.DRIFT_SUSTAIN_CHECKS = int(os.environ.get('MINUS_AUDIO_DRIFT_SUSTAIN', '3'))
        self.RESYNC_MIN_INTERVAL_S = float(os.environ.get('MINUS_AUDIO_RESYNC_MIN_INTERVAL', '120'))
        self._drift_enabled = os.environ.get('MINUS_AUDIO_DRIFT_DISABLE', '0') != '1'
        self._drift_over_checks = 0
        self._resync_count = 0
        self._last_resync_time = 0.0
        self._last_resync_reason = ''
        self._last_sync_level_ms = None
        self._max_sync_level_ms = 0.0

        # Initialize GStreamer (may already be initialized by video pipeline)
        Gst.init(None)

    def _is_alsa_device_running(self) -> bool:
        """Check if our ALSA playback device is actually producing audio.

        Uses /proc/asound/.../status as the source of truth: ALSA state must
        be RUNNING AND hw_ptr must advance between two samples. If hw_ptr moves,
        audio is definitively flowing — regardless of what GStreamer's state
        machine or owner_pid reports.

        Historical note: the old implementation compared ALSA's owner_pid to
        self._our_pid (main PID), but owner_pid is actually a thread TID — and
        often a stale one from the thread that originally opened the device.
        That made this check return False in healthy states and the watchdog
        fired a spurious full restart every time GStreamer transiently reported
        PAUSED (e.g. post-flush). Sampling hw_ptr sidesteps all that.
        """
        try:
            if not self.playback_device.startswith("hw:"):
                return False

            parts = self.playback_device[3:].split(",")
            if len(parts) != 2:
                return False
            card = parts[0]
            device = parts[1]

            status_path = f"/proc/asound/card{card}/pcm{device}p/sub0/status"
            if not os.path.exists(status_path):
                return False

            def _read():
                with open(status_path, 'r') as f:
                    content = f.read()
                state_running = False
                hw_ptr = None
                for line in content.split('\n'):
                    line = line.strip()
                    if line.startswith('state:'):
                        state_running = 'RUNNING' in line
                    elif line.startswith('hw_ptr'):
                        try:
                            hw_ptr = int(line.split(':', 1)[1].strip())
                        except (IndexError, ValueError):
                            pass
                return state_running, hw_ptr

            state1, ptr1 = _read()
            if not state1 or ptr1 is None:
                return False

            # 50ms at 48kHz ≈ 2400 frames — any real playback will advance
            # well beyond any noise. Costs ~50ms on the watchdog thread,
            # which runs every 3s.
            time.sleep(0.05)
            state2, ptr2 = _read()
            if not state2 or ptr2 is None:
                return False

            return ptr2 > ptr1

        except Exception as e:
            logger.debug(f"[AudioPassthrough] Error checking ALSA status: {e}")
            return False

    def _hdmi_tx_connected(self) -> bool:
        """Whether an HDMI-TX output (the TV) is connected, via sysfs.

        Fast, no-subprocess read of /sys/class/drm/card0-HDMI-A-*/status —
        mirrors HealthMonitor._check_hdmi_output_connected(). Used to decide
        whether the playback branch can use alsasink (TV present) or must fall
        back to fakesink (TV off) so HDMI-RX capture + the ASR tap stay alive.
        Fails OPEN (returns True) on any error so a probe glitch never
        needlessly downgrades a working playback path to fakesink.
        """
        try:
            from pathlib import Path
            for connector in Path('/sys/class/drm').glob('card0-HDMI-A-*'):
                status_file = connector / 'status'
                if status_file.exists() and status_file.read_text().strip() == 'connected':
                    return True
            return False
        except Exception as e:
            logger.debug(f"[AudioPassthrough] HDMI-TX check error: {e}")
            return True

    def _init_pipeline(self):
        """Initialize GStreamer audio pipeline.

        SAFETY INVARIANT: the playback branch (alsasrc → syncqueue →
        audioqueue → audioconvert → volume → alsasink) MUST be
        byte-identical regardless of whether the ASR tap is attached.
        Same elements, same names, same parameters. Latency budget
        (~500ms to match video) is unchanged. The tap is added as a
        parallel `tee` branch with its own leaky queue so a slow
        ASR consumer cannot backpressure the playback side.
        """
        try:
            # Audio passthrough pipeline with A/V sync delay
            # Video pipeline has ~350-500ms latency (HTTP streaming + decode + queue)
            # Audio needs matching delay to stay in sync
            # Using provide-clock=false to prevent alsasrc from being clock master
            #
            # Latency breakdown (PLAYBACK branch — applies whether or not the
            # ASR tap branch is attached):
            #   - alsasrc: 10ms periods in a 200ms ring (the ring only absorbs
            #     stalls; at 50ms a busy box overran it and lost 10-20% of the
            #     audio -- measured on the asr-first branch)
            #   - syncqueue: 300ms delay (min-threshold-time forces buffering before output)
            #   - audioqueue: up to 100ms for jitter absorption
            #   - alsasink: 50ms buffer
            #   Total: ~500ms to match video latency
            #
            # When asr_tap is not None, we additionally insert a `tee` right
            # after the source caps, with the playback chain on one branch
            # and the 16kHz mono downsampling + appsink on the other. tee
            # buffer fanout is zero-copy reference-counting, so it adds no
            # measurable latency to the playback branch.
            # Pick the playback sink based on HDMI-TX availability. When the
            # TV (HDMI-TX) is off/disconnected, alsasink can't open its device
            # and would error the WHOLE pipeline — which also kills the HDMI-RX
            # capture feeding the ASR tap. Fall back to fakesink so capture +
            # the ASR tap keep running (ASR works off HDMI-RX even with the TV
            # off — useful for autonomous-mode data collection). The display
            # recovery loop rebuilds with alsasink when HDMI-TX returns.
            self._playback_fakesink = not self._hdmi_tx_connected()
            if self._playback_fakesink:
                sink = "fakesink sync=false"
                logger.warning("[AudioPassthrough] HDMI-TX not connected — "
                               "playback via fakesink; HDMI-RX capture + ASR tap stay live")
            else:
                sink = (f"alsasink device={self.playback_device} "
                        f"buffer-time=50000 latency-time=10000 sync=false")
            playback_chain = (
                f"queue name=syncqueue min-threshold-time={int(self.SYNC_BASELINE_MS * 1e6)} max-size-time={int(self.SYNC_MAX_MS * 1e6)} max-size-buffers=0 max-size-bytes=0 ! "
                f"queue max-size-buffers=0 max-size-bytes=0 max-size-time={int(av_sync.AUDIOQUEUE_MAX_MS * 1e6)} leaky=downstream name=audioqueue ! "
                f"audioconvert ! "
                # Built with the CURRENT mute state: start() after stop() (the
                # HDMI-reconnect path in DRMAdBlocker) rebuilds the pipeline
                # mid-block, and a hard-coded mute=false played the ad's sound
                # while is_muted stayed True (seen live 2026-10-29).
                f"volume name=vol volume=1.0 mute={'true' if self.is_muted else 'false'} ! "
                f"{sink}"
            )
            if self.asr_tap is not None:
                # ASR tap branch is leaky: if the ASR worker falls behind, the
                # tap queue drops the oldest buffers rather than blocking
                # the tee. max-size-buffers=40 at 48kHz with ~1024-sample
                # buffers ≈ 850ms of headroom; more than enough for the
                # 2s ASR cadence even under transient CPU pressure.
                asr_chain = (
                    f"audiotee. ! "
                    f"queue name=asrqueue max-size-buffers=40 max-size-time=2000000000 leaky=downstream ! "
                    f"audioconvert ! audioresample quality=4 ! "
                    f"audio/x-raw,rate=16000,channels=1,format=S16LE ! "
                    f"appsink name=asr_sink emit-signals=true drop=true sync=false max-buffers=20"
                )
                pipeline_str = (
                    f"alsasrc device={self.capture_device} buffer-time=200000 latency-time=10000 provide-clock=false ! "
                    f"audio/x-raw,rate=48000,channels=2,format=S16LE ! "
                    # Capture gets its own thread: a stall downstream (a Python
                    # probe waiting on the GIL) backs up here instead of
                    # overrunning the ALSA ring and losing samples.
                    f"queue name=srcqueue max-size-time=1000000000 max-size-buffers=0 max-size-bytes=0 ! "
                    f"tee name=audiotee allow-not-linked=true "
                    # Playback branch (this comes off the tee and runs the
                    # same elements as the no-tap pipeline)
                    f"audiotee. ! {playback_chain} "
                    # ASR tap branch
                    f"{asr_chain}"
                )
            else:
                # No tap configured — keep the original linear pipeline so
                # behaviour on installs without faster-whisper is identical
                # to pre-ASR Minus. No tee, no risk of pipeline-shape
                # regressions on those installs.
                pipeline_str = (
                    f"alsasrc device={self.capture_device} buffer-time=200000 latency-time=10000 provide-clock=false ! "
                    f"audio/x-raw,rate=48000,channels=2,format=S16LE ! "
                    # Capture gets its own thread: a stall downstream (a Python
                    # probe waiting on the GIL) backs up here instead of
                    # overrunning the ALSA ring and losing samples.
                    f"queue name=srcqueue max-size-time=1000000000 max-size-buffers=0 max-size-bytes=0 ! "
                    f"{playback_chain}"
                )

            logger.debug(f"[AudioPassthrough] Creating pipeline: {pipeline_str}")
            self.pipeline = Gst.parse_launch(pipeline_str)

            # Get volume element for mute control
            self.volume = self.pipeline.get_by_name('vol')
            if self.is_muted and self.volume:
                self.volume.set_property('mute', True)

            # Set up bus message handling for error detection
            self.bus = self.pipeline.get_bus()
            self.bus.add_signal_watch()
            drop_unconsumed_messages(self.bus)  # no GLib main loop: don't queue messages forever
            self.bus.connect('message::error', self._on_error)
            self.bus.connect('message::eos', self._on_eos)
            self.bus.connect('message::state-changed', self._on_state_changed)

            # Buffer-flow probe (stall detection, level meter). It needs the
            # GIL, so with the ASR tap it sits on the tap's leaky branch, off
            # the playback path: on audioqueue a GIL stall paused the output
            # (up to 0.7 s with the web API busy, measured on asr-first), an
            # audible gap that also left the delay that much longer.
            asrqueue = self.pipeline.get_by_name('asrqueue')
            queue = asrqueue or self.pipeline.get_by_name('audioqueue')
            if queue:
                pad = queue.get_static_pad('src')
                if pad:
                    pad.add_probe(Gst.PadProbeType.BUFFER, self._buffer_probe, None)

            # Attach the ASR tap to the appsink (if a tap is configured).
            # Done here, after parse_launch, so the tap gets re-attached
            # automatically across pipeline restarts (the appsink element
            # is recreated each time the pipeline is rebuilt).
            if self.asr_tap is not None:
                appsink = self.pipeline.get_by_name('asr_sink')
                if appsink is not None:
                    self.asr_tap.attach_to(appsink)
                    logger.info("[AudioPassthrough] ASR tap attached to pipeline")
                else:
                    logger.error("[AudioPassthrough] asr_tap configured but appsink "
                                 "'asr_sink' not found in pipeline — tap inactive")

            if self.volume:
                tap_status = " + ASR tap" if self.asr_tap is not None else ""
                logger.info(f"[AudioPassthrough] Pipeline created: "
                            f"{self.capture_device} -> {self.playback_device}{tap_status}")
            else:
                logger.error("[AudioPassthrough] Failed to get volume element")

        except Exception as e:
            logger.error(f"[AudioPassthrough] Failed to create pipeline: {e}")
            import traceback
            traceback.print_exc()
            self.pipeline = None

    def _buffer_probe(self, pad, info, user_data):
        """Probe callback to track buffer flow for stall detection.

        Also samples the buffer's RMS at `_level_sample_interval` so the
        blocking overlay can render an audio-reactive bar visualization.
        Skips the RMS math on most buffers to keep CPU overhead negligible.
        """
        now = time.time()
        self._last_buffer_time = now

        # Sample audio level for the visualizer (throttled)
        if now - self._last_level_sample_time >= self._level_sample_interval:
            self._last_level_sample_time = now
            try:
                buf = info.get_buffer()
                if buf is not None:
                    self._sample_rms(buf)
            except Exception as e:
                logger.debug(f"[AudioPassthrough] RMS sample skipped: {e}")

        # Reset backoff counter after sustained buffer flow (5+ seconds)
        if self._consecutive_failures > 0:
            time_since_restart = now - self._last_restart_time
            if time_since_restart > 5.0:
                self._consecutive_failures = 0
                self._current_restart_delay = self._base_restart_delay
                logger.debug("[AudioPassthrough] Backoff reset - sustained buffer flow")

        return Gst.PadProbeReturn.OK

    def _sample_rms(self, buf):
        """Compute RMS from an S16LE audio buffer, append to history.

        Format is locked to S16LE stereo at 48 kHz elsewhere in the pipeline
        so we can treat the buffer as signed 16-bit little-endian samples.
        """
        success, mapinfo = buf.map(Gst.MapFlags.READ)
        if not success:
            return
        try:
            import struct
            data = bytes(mapinfo.data)
            # Down-sample — we don't need every one of ~1000 samples per 50ms
            # buffer. Stride picks one sample every ~0.5 ms, plenty for bar
            # heights.
            n = len(data) // 2  # S16 = 2 bytes
            if n == 0:
                return
            stride = max(1, n // 64)
            samples = struct.unpack_from(f'<{n}h', data)
            total = 0
            count = 0
            peak = 0
            for i in range(0, n, stride):
                s = samples[i]
                total += s * s
                if abs(s) > peak:
                    peak = abs(s)
                count += 1
            if count == 0:
                return
            import math
            rms = math.sqrt(total / count) / 32767.0
            # Nudge the perceived range — quiet speech is ~0.02 RMS, peaks
            # are ~0.3. A sqrt curve makes the bars feel more responsive.
            visual = min(1.0, math.sqrt(rms))
            self._level_history.append(visual)
            now_m = time.monotonic()
            if not self._level_since_mono:
                self._level_since_mono = now_m
            self._last_level_mono = now_m
            if rms > 0 and 20.0 * math.log10(rms) >= self.AUDIBLE_DBFS:
                self._last_audible_mono = now_m
        finally:
            buf.unmap(mapinfo)

    def seconds_since_audible(self):
        """Seconds since the input last carried audible sound, or None when
        it can't be told (pipeline not running, no level samples lately).

        None means "unknown" and callers must not treat it as silence: an
        audio outage must never stop ad blocking.
        """
        if not self.is_running or not self._last_level_mono:
            return None
        now = time.monotonic()
        if now - self._last_level_mono > 2.0:
            return None          # no samples flowing: unknown, not quiet
        if not self._last_audible_mono:
            # Flowing but nothing audible since start: quiet for as long as
            # we have been listening.
            return now - self._level_since_mono
        return now - self._last_audible_mono

    def get_level_bars(self, width=16):
        """Render the current audio history as a unicode block bar string.

        Returns a `width`-character string like `.,;ozIMI;,.` that rises and
        falls with audio energy. Designed for the blocking overlay stats
        area (monospace). Returns empty string if no history yet.
        """
        if not self._level_history:
            return ''
        # ASCII-only bar ramp so it renders reliably through the MPP text pass
        # no matter what font the encoder picked.
        ramp = ' .,-;+ox*#@'
        levels = list(self._level_history)[-width:]
        # Pad with zeros on the left if history is shorter than width
        if len(levels) < width:
            levels = [0.0] * (width - len(levels)) + levels
        chars = []
        for lv in levels:
            idx = int(round(lv * (len(ramp) - 1)))
            idx = max(0, min(len(ramp) - 1, idx))
            chars.append(ramp[idx])
        return ''.join(chars)

    def _on_error(self, bus, message):
        """Handle GStreamer error messages."""
        err, debug = message.parse_error()
        logger.error(f"[AudioPassthrough] Pipeline error: {err.message}")
        logger.debug(f"[AudioPassthrough] Debug info: {debug}")

        # Schedule restart on error
        threading.Thread(target=self._restart_pipeline, daemon=True).start()

    def _on_eos(self, bus, message):
        """Handle end-of-stream (shouldn't happen for live source)."""
        logger.warning("[AudioPassthrough] Unexpected EOS received")

        # Restart on EOS
        threading.Thread(target=self._restart_pipeline, daemon=True).start()

    def _on_state_changed(self, bus, message):
        """Handle state changes."""
        if message.src != self.pipeline:
            return

        old, new, pending = message.parse_state_changed()
        if new == Gst.State.PLAYING:
            self._last_buffer_time = time.time()
            logger.debug("[AudioPassthrough] Pipeline now PLAYING")

    def _flush_sync_queue(self):
        """Flush the sync queue to reset A/V sync without full pipeline restart.

        This causes a brief audio dropout (~300ms) while the queue refills,
        but is much faster than a full pipeline restart (~1s).

        Returns:
            True if flush succeeded, False otherwise
        """
        if not self.pipeline:
            return False

        try:
            syncqueue = self.pipeline.get_by_name('syncqueue')
            if not syncqueue:
                logger.warning("[AudioPassthrough] Could not find syncqueue element")
                return False

            # Get the sink pad to send flush events
            sink_pad = syncqueue.get_static_pad('sink')
            if not sink_pad:
                logger.warning("[AudioPassthrough] Could not get syncqueue sink pad")
                return False

            # Send flush-start event (clears queue, puts downstream in flushing mode)
            flush_start = Gst.Event.new_flush_start()
            if not sink_pad.send_event(flush_start):
                logger.warning("[AudioPassthrough] Failed to send flush-start event")
                return False

            # Brief pause to let flush propagate
            time.sleep(0.05)

            # Send flush-stop event (ends flushing, allows data flow to resume)
            # reset_time=True resets the running time
            flush_stop = Gst.Event.new_flush_stop(True)
            if not sink_pad.send_event(flush_stop):
                logger.warning("[AudioPassthrough] Failed to send flush-stop event")
                return False

            self._last_sync_reset = time.time()
            logger.info("[AudioPassthrough] Sync queue flushed - A/V sync reset (~300ms dropout)")
            return True

        except Exception as e:
            logger.error(f"[AudioPassthrough] Error flushing sync queue: {e}")
            return False

    def _restart_pipeline(self):
        """Restart the audio pipeline after an error with exponential backoff.

        This method is resilient to memory pressure and includes:
        - Protection against concurrent restart attempts
        - Timeouts on all GStreamer state changes
        - Explicit garbage collection to help during memory pressure
        - Comprehensive error logging
        """
        # Prevent multiple concurrent restarts using a separate lock
        # Use trylock to avoid blocking the watchdog if restart is in progress
        if not self._restart_lock.acquire(blocking=False):
            logger.debug("[AudioPassthrough] Restart already in progress, skipping")
            return

        try:
            self._restart_in_progress = True

            # Use timeout on main lock to prevent deadlock during memory pressure
            if not self._lock.acquire(timeout=10.0):
                logger.error("[AudioPassthrough] Could not acquire lock for restart (timeout)")
                return

            try:
                self._restart_count += 1
                self._consecutive_failures += 1

                # After 3 consecutive failures, try the next capture device
                if self._consecutive_failures >= 3 and len(self._capture_device_candidates) > 1:
                    old_device = self.capture_device
                    # Rotate to next device
                    self._capture_device_candidates.append(self._capture_device_candidates.pop(0))
                    self.capture_device = self._capture_device_candidates[0]
                    logger.warning(f"[AudioPassthrough] Trying alternate capture device: {old_device} -> {self.capture_device}")
                    self._consecutive_failures = 0  # Reset for new device

                # Calculate backoff delay (cap exponent at 10 to prevent overflow)
                exponent = min(self._consecutive_failures - 1, 10)
                delay = min(
                    self._base_restart_delay * (2 ** exponent),
                    self._max_restart_delay
                )
                self._current_restart_delay = delay

                logger.warning(
                    f"[AudioPassthrough] Restarting pipeline (attempt {self._restart_count}, "
                    f"delay {delay:.1f}s, {self._consecutive_failures} consecutive failures)"
                )

                # Stop current pipeline and clean up resources
                if self.pipeline:
                    try:
                        # CRITICAL: Remove bus signal watch to prevent file descriptor leak
                        if hasattr(self, 'bus') and self.bus:
                            try:
                                self.bus.remove_signal_watch()
                            except Exception as e:
                                logger.debug(f"[AudioPassthrough] Error removing bus watch: {e}")
                            self.bus = None
                        self.pipeline.set_state(Gst.State.NULL)
                        # Wait for NULL state with TIMEOUT - prevents indefinite blocking
                        ret, state, pending = self.pipeline.get_state(GST_STATE_CHANGE_TIMEOUT)
                        if ret == Gst.StateChangeReturn.FAILURE:
                            logger.warning("[AudioPassthrough] Failed to set pipeline to NULL state")
                        elif ret != Gst.StateChangeReturn.SUCCESS:
                            logger.warning(f"[AudioPassthrough] Timeout waiting for NULL state (ret={ret})")
                    except Exception as e:
                        logger.warning(f"[AudioPassthrough] Error stopping pipeline: {e}")
                    self.pipeline = None
                    self.volume = None

                    # Force garbage collection to help during memory pressure
                    gc.collect()

                    # Extra delay to ensure ALSA device is fully released
                    time.sleep(0.5)

            finally:
                self._lock.release()

            # Wait with exponential backoff OUTSIDE the lock
            # This allows other operations to proceed during the delay
            time.sleep(delay)

            # Check if we should still be running
            if not self.is_running:
                logger.info("[AudioPassthrough] Restart cancelled - not running")
                return

            # Reacquire lock for pipeline creation
            if not self._lock.acquire(timeout=10.0):
                logger.error("[AudioPassthrough] Could not acquire lock for pipeline creation (timeout)")
                return

            try:
                # Force GC before creating new pipeline
                gc.collect()

                # Recreate and start
                self._init_pipeline()
                if not self.pipeline:
                    logger.error("[AudioPassthrough] Failed to create pipeline during restart")
                    return

                ret = self.pipeline.set_state(Gst.State.PLAYING)
                if ret == Gst.StateChangeReturn.FAILURE:
                    # Get more details about the failure
                    logger.error("[AudioPassthrough] Failed to restart pipeline (set_state returned FAILURE)")
                    # Try to get error from bus
                    if self.bus:
                        msg = self.bus.pop_filtered(Gst.MessageType.ERROR)
                        if msg:
                            err, debug = msg.parse_error()
                            logger.error(f"[AudioPassthrough] GStreamer error: {err.message}")
                            logger.debug(f"[AudioPassthrough] Debug: {debug}")
                elif ret == Gst.StateChangeReturn.ASYNC:
                    # Wait for state change with timeout
                    ret2, state, pending = self.pipeline.get_state(GST_STATE_CHANGE_TIMEOUT)
                    if ret2 == Gst.StateChangeReturn.SUCCESS and state == Gst.State.PLAYING:
                        logger.info("[AudioPassthrough] Pipeline restarted successfully (async)")
                        self._last_buffer_time = time.time()
                        self._last_restart_time = time.time()
                        self._last_sync_reset = time.time()  # Reset A/V sync timer
                        if self.is_muted and self.volume:
                            self.volume.set_property('mute', True)
                    else:
                        logger.error(f"[AudioPassthrough] Failed to reach PLAYING state: ret={ret2}, state={state.value_nick if state else 'None'}")
                else:
                    logger.info("[AudioPassthrough] Pipeline restarted successfully")
                    self._last_buffer_time = time.time()
                    self._last_restart_time = time.time()
                    self._last_sync_reset = time.time()  # Reset A/V sync timer
                    # Restore mute state
                    if self.is_muted and self.volume:
                        self.volume.set_property('mute', True)
            finally:
                self._lock.release()

        except Exception as e:
            logger.error(f"[AudioPassthrough] Unexpected error during restart: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self._restart_in_progress = False
            self._restart_lock.release()

    def _watchdog_loop(self):
        """Watchdog thread to detect pipeline stalls.

        Enhanced with:
        - Protection against triggering restart if one is already in progress
        - Better logging of pipeline state
        - Detection of completely dead pipelines (no pipeline object)
        """
        logger.debug("[AudioPassthrough] Watchdog started")

        while not self._stop_watchdog.is_set():
            self._stop_watchdog.wait(self._watchdog_interval)

            if self._stop_watchdog.is_set():
                break

            if not self.is_running:
                continue

            # Skip restart attempts if watchdog is paused (e.g., HDMI lost)
            if self._watchdog_paused:
                continue

            # Skip if a restart is already in progress
            if self._restart_in_progress:
                logger.debug("[AudioPassthrough] Watchdog: restart in progress, skipping check")
                continue

            needs_restart = False
            restart_reason = ""

            # Stranded on fakesink after the TV came back.
            #
            # The playback branch falls back to fakesink when HDMI-TX is
            # absent, so HDMI-RX capture and the ASR tap stay alive with the
            # TV off. Nothing rebuilt it when the TV returned, and NOTHING
            # ELSE IN THIS LOOP CAN NOTICE: the pipeline is genuinely healthy,
            # buffers flow, the state is PLAYING, the source is not silent --
            # it is playing perfectly into /dev/null. Every stall and zombie
            # check stays green. Seen live after 63h of uptime: the TV was
            # connected and audible in every diagnostic while playback had
            # been routed to fakesink since boot.
            if getattr(self, '_playback_fakesink', False) and self._hdmi_tx_connected():
                needs_restart = True
                restart_reason = "playback stranded on fakesink after TV reconnect"

            # A/V drift check: two cheap property reads; resyncs in-place
            # (no restart) when the sync queue has crept off its baseline.
            try:
                self._check_av_drift()
            except Exception as e:
                logger.debug(f"[AudioPassthrough] drift check error: {e}")

            # A/V Sync reset - periodically flush sync queue to prevent clock drift
            # Uses queue flush instead of full restart for minimal dropout (~300ms vs ~1s)
            if self._sync_reset_enabled and self._last_sync_reset > 0:
                time_since_sync = time.time() - self._last_sync_reset
                if time_since_sync >= self._sync_interval:
                    # Try queue flush first (faster, less disruptive)
                    if self._flush_sync_queue():
                        # Flush succeeded. The flush-start/flush-stop event pair
                        # transiently moves the pipeline out of PLAYING; running the
                        # state check below in the same iteration mis-reads that as
                        # a stall and triggers a spurious full restart. Skip to next
                        # watchdog tick — by then the pipeline is PLAYING again.
                        self._last_buffer_time = time.time()
                        continue
                    else:
                        # Flush failed, fall back to full restart
                        needs_restart = True
                        restart_reason = f"A/V sync reset failed flush (every {self._sync_interval // 60}min)"

            # Check if pipeline exists at all
            if not self.pipeline:
                needs_restart = True
                restart_reason = "pipeline is None"
            # Check if buffers are flowing
            elif self._last_buffer_time > 0:
                time_since_buffer = time.time() - self._last_buffer_time
                if time_since_buffer > self._stall_threshold:
                    # GStreamer says stalled, but check ALSA status first
                    # PipeWire can interfere with GStreamer buffer probes
                    if self._is_alsa_device_running():
                        logger.debug(
                            f"[AudioPassthrough] Buffer probe stale ({time_since_buffer:.1f}s) "
                            f"but ALSA device is RUNNING - updating buffer time"
                        )
                        self._last_buffer_time = time.time()
                    else:
                        needs_restart = True
                        restart_reason = f"stalled ({time_since_buffer:.1f}s since last buffer)"

            # Check pipeline state (only if we have a pipeline and haven't already decided to restart)
            if not needs_restart and self.pipeline:
                try:
                    state_ret, state, pending = self.pipeline.get_state(0)
                    if state != Gst.State.PLAYING and self.is_running:
                        # GStreamer says not PLAYING, but check if audio is ACTUALLY flowing
                        # via ALSA /proc status. This handles PipeWire/WirePlumber interference
                        # where GStreamer state may be incorrect but audio works fine.
                        if self._is_alsa_device_running():
                            logger.debug(
                                f"[AudioPassthrough] GStreamer reports {state.value_nick if state else 'None'} "
                                f"but ALSA device is RUNNING with our PID - skipping restart"
                            )
                            # Update last buffer time since audio is actually flowing
                            self._last_buffer_time = time.time()
                        else:
                            needs_restart = True
                            restart_reason = f"not in PLAYING state ({state.value_nick if state else 'None'})"
                except Exception as e:
                    needs_restart = True
                    restart_reason = f"error checking state: {e}"

            if needs_restart:
                logger.warning(f"[AudioPassthrough] Pipeline issue detected: {restart_reason}")
                # Start restart in a separate thread to not block watchdog
                threading.Thread(
                    target=self._restart_pipeline,
                    daemon=True,
                    name="AudioRestart"
                ).start()

        logger.debug("[AudioPassthrough] Watchdog stopped")

    def start(self):
        """Start audio passthrough.

        Tries all candidate capture devices until one works.
        """
        with self._lock:
            # Try each candidate device until one works. With a single
            # (known HDMI-in) candidate, give it a few rounds: right after a
            # restart the source can take several seconds to send audio again.
            devices_tried = []
            rounds = 4 if len(self._capture_device_candidates) == 1 else 1
            for candidate in self._capture_device_candidates * rounds:
                if candidate in devices_tried and rounds == 1:
                    continue
                if candidate in devices_tried:
                    time.sleep(2.0)
                devices_tried.append(candidate)

                # Update capture device and reinitialize pipeline
                self.capture_device = candidate

                # Clean up any existing pipeline
                if self.pipeline:
                    try:
                        if hasattr(self, 'bus') and self.bus:
                            try:
                                self.bus.remove_signal_watch()
                            except:
                                pass
                            self.bus = None
                        self.pipeline.set_state(Gst.State.NULL)
                        self.pipeline.get_state(Gst.CLOCK_TIME_NONE)
                    except:
                        pass
                    self.pipeline = None
                    self.volume = None
                    time.sleep(0.3)

                # Initialize pipeline with this device
                self._init_pipeline()

                if not self.pipeline:
                    logger.warning(f"[AudioPassthrough] Failed to create pipeline with {candidate}")
                    continue

                try:
                    ret = self.pipeline.set_state(Gst.State.PLAYING)
                    if ret == Gst.StateChangeReturn.FAILURE:
                        logger.warning(f"[AudioPassthrough] Failed to start pipeline with {candidate}")
                        continue

                    # For async state changes, wait for completion
                    if ret == Gst.StateChangeReturn.ASYNC:
                        ret2, state, pending = self.pipeline.get_state(2 * Gst.SECOND)
                        if ret2 != Gst.StateChangeReturn.SUCCESS or state != Gst.State.PLAYING:
                            logger.warning(f"[AudioPassthrough] Pipeline {candidate} failed to reach PLAYING state")
                            continue

                    # Success!
                    self.is_running = True
                    self._last_buffer_time = time.time()
                    self._last_sync_reset = time.time()  # Start A/V sync timer
                    self._restart_count = 0

                    # Reorder candidates so working device is first
                    if candidate in self._capture_device_candidates:
                        self._capture_device_candidates.remove(candidate)
                    self._capture_device_candidates.insert(0, candidate)

                    # Start watchdog thread
                    self._stop_watchdog.clear()
                    self._watchdog_thread = threading.Thread(
                        target=self._watchdog_loop,
                        daemon=True,
                        name="AudioWatchdog"
                    )
                    self._watchdog_thread.start()

                    logger.info(f"[AudioPassthrough] Audio passthrough started with {candidate}")
                    return True

                except Exception as e:
                    logger.warning(f"[AudioPassthrough] Failed to start with {candidate}: {e}")
                    continue

            # All devices failed
            logger.error(f"[AudioPassthrough] All capture devices failed: {devices_tried}")
            return False

    def mute(self):
        """Mute audio (for ad blocking)."""
        with self._lock:
            if self.volume and not self.is_muted:
                self.volume.set_property('mute', True)
                self.is_muted = True
                logger.info("[AudioPassthrough] Audio MUTED")

    def unmute(self):
        """Unmute audio (after ad ends)."""
        with self._lock:
            if self.volume and self.is_muted:
                self.volume.set_property('mute', False)
                self.is_muted = False
                logger.info("[AudioPassthrough] Audio UNMUTED")

    def set_volume(self, level):
        """
        Set volume level.

        Args:
            level: Volume level (0.0 = silent, 1.0 = 100%, 10.0 = 1000%)
        """
        with self._lock:
            if self.volume:
                self.volume.set_property('volume', level)
                logger.info(f"[AudioPassthrough] Volume set to {level}")

    def get_status(self):
        """Get current audio pipeline status."""
        # Use timeout to prevent hanging if lock is held by restart
        if not self._lock.acquire(timeout=2.0):
            return {
                "state": "unknown",
                "muted": self.is_muted,
                "restart_count": self._restart_count,
                "restart_in_progress": self._restart_in_progress,
                "last_buffer_age": time.time() - self._last_buffer_time if self._last_buffer_time > 0 else -1
            }

        try:
            if not self.pipeline:
                return {
                    "state": "stopped",
                    "muted": self.is_muted,
                    "restart_count": self._restart_count,
                    "restart_in_progress": self._restart_in_progress,
                    "last_buffer_age": -1
                }

            try:
                state_ret, state, pending = self.pipeline.get_state(0)
                state_name = state.value_nick if state else "unknown"
            except Exception:
                state_name = "error"

            # Peak RMS over recent buffer history. Used by autonomous mode
            # to distinguish "audio buffer flowing with silence" (HDMI source
            # paused → still emits silent buffers) from "audio has real
            # content". Empty history → 0.0 (no buffers seen yet).
            try:
                recent_level = max(self._level_history) if self._level_history else 0.0
            except Exception:
                recent_level = 0.0
            st = {
                "state": state_name,
                "muted": self.is_muted,
                "restart_count": self._restart_count,
                "restart_in_progress": self._restart_in_progress,
                "last_buffer_age": time.time() - self._last_buffer_time if self._last_buffer_time > 0 else -1,
                "recent_level": recent_level,
                "resync_count": self._resync_count,
                "last_resync_reason": self._last_resync_reason,
                "max_sync_level_ms": round(self._max_sync_level_ms, 1),
            }
            try:
                st.update(self.get_sync_levels())
            except Exception:
                pass
            return st
        finally:
            self._lock.release()

    def pause_watchdog(self):
        """Pause the watchdog to prevent restart loops (e.g., when HDMI is lost).

        The pipeline will be stopped but the module remains ready to resume.
        """
        # Use timeout on lock to prevent hanging
        if not self._lock.acquire(timeout=10.0):
            logger.error("[AudioPassthrough] Could not acquire lock for pause (timeout)")
            # Still set paused flag even if we can't acquire lock
            self._watchdog_paused = True
            return

        try:
            self._watchdog_paused = True
            logger.info("[AudioPassthrough] Watchdog paused - no auto-restart")

            # Stop current pipeline to save resources
            if self.pipeline:
                try:
                    self.pipeline.set_state(Gst.State.NULL)
                    # Wait with timeout
                    self.pipeline.get_state(GST_STATE_CHANGE_TIMEOUT)
                except Exception as e:
                    logger.debug(f"[AudioPassthrough] Error pausing pipeline: {e}")
        finally:
            self._lock.release()

    def resume_watchdog(self):
        """Resume the watchdog and restart the pipeline.

        Call this when HDMI signal is restored.
        """
        # Use timeout on lock to prevent hanging
        if not self._lock.acquire(timeout=10.0):
            logger.error("[AudioPassthrough] Could not acquire lock for resume (timeout)")
            return

        try:
            self._watchdog_paused = False

            # Reset failure counters
            self._consecutive_failures = 0
            self._current_restart_delay = self._base_restart_delay

            # Check if pipeline is already working - don't restart unnecessarily
            if self.pipeline:
                try:
                    state_ret, state, pending = self.pipeline.get_state(0)
                    if state == Gst.State.PLAYING:
                        logger.info("[AudioPassthrough] Watchdog resumed - pipeline already PLAYING, no restart needed")
                        return
                    # Also check ALSA status - if device is running with our PID, audio is working
                    if self._is_alsa_device_running():
                        logger.info("[AudioPassthrough] Watchdog resumed - ALSA device already running, no restart needed")
                        self._last_buffer_time = time.time()
                        return
                except Exception as e:
                    logger.debug(f"[AudioPassthrough] Error checking pipeline state during resume: {e}")

            logger.info("[AudioPassthrough] Watchdog resumed - restarting pipeline")

            # Force GC before restart
            gc.collect()

            # Clean up existing pipeline before creating new one
            if self.pipeline:
                try:
                    if hasattr(self, 'bus') and self.bus:
                        try:
                            self.bus.remove_signal_watch()
                        except:
                            pass
                        self.bus = None
                    self.pipeline.set_state(Gst.State.NULL)
                    self.pipeline.get_state(GST_STATE_CHANGE_TIMEOUT)
                except Exception as e:
                    logger.debug(f"[AudioPassthrough] Error cleaning up old pipeline: {e}")
                self.pipeline = None
                self.volume = None
                time.sleep(0.5)  # Give ALSA time to release device

            # Restart pipeline
            if self.is_running:
                self._init_pipeline()
                if self.pipeline:
                    ret = self.pipeline.set_state(Gst.State.PLAYING)
                    if ret == Gst.StateChangeReturn.FAILURE:
                        logger.error("[AudioPassthrough] Failed to resume pipeline (set_state returned FAILURE)")
                    elif ret == Gst.StateChangeReturn.ASYNC:
                        # Wait with timeout
                        ret2, state, pending = self.pipeline.get_state(GST_STATE_CHANGE_TIMEOUT)
                        if ret2 == Gst.StateChangeReturn.SUCCESS and state == Gst.State.PLAYING:
                            logger.info("[AudioPassthrough] Pipeline resumed successfully (async)")
                            self._last_buffer_time = time.time()
                            self._last_sync_reset = time.time()  # Reset A/V sync timer
                            if self.is_muted and self.volume:
                                self.volume.set_property('mute', True)
                        else:
                            logger.error(f"[AudioPassthrough] Failed to resume: ret={ret2}, state={state.value_nick if state else 'None'}")
                    else:
                        logger.info("[AudioPassthrough] Pipeline resumed successfully")
                        self._last_buffer_time = time.time()
                        self._last_sync_reset = time.time()  # Reset A/V sync timer
                        if self.is_muted and self.volume:
                            self.volume.set_property('mute', True)
                else:
                    logger.error("[AudioPassthrough] Failed to create pipeline during resume")
        except Exception as e:
            logger.error(f"[AudioPassthrough] Error during resume: {e}")
        finally:
            self._lock.release()

    def stop(self):
        """Stop audio passthrough."""
        # Mark as not running first to signal restart threads to stop
        self.is_running = False

        # Stop watchdog
        self._stop_watchdog.set()
        if self._watchdog_thread:
            self._watchdog_thread.join(timeout=2.0)
            self._watchdog_thread = None

        # Wait for any in-progress restart to complete
        if self._restart_in_progress:
            logger.debug("[AudioPassthrough] Waiting for restart to complete before stopping...")
            for _ in range(50):  # Wait up to 5 seconds
                if not self._restart_in_progress:
                    break
                time.sleep(0.1)

        # Use timeout on lock in case restart is stuck
        if not self._lock.acquire(timeout=5.0):
            logger.warning("[AudioPassthrough] Could not acquire lock for stop, forcing cleanup")
            # Force cleanup even without lock
            try:
                if self.pipeline:
                    self.pipeline.set_state(Gst.State.NULL)
            except:
                pass
            self.pipeline = None
            self.volume = None
            self.bus = None
            return

        try:
            # Stop pipeline
            if self.pipeline:
                try:
                    if self.bus:
                        self.bus.remove_signal_watch()
                    self.pipeline.set_state(Gst.State.NULL)
                    # Wait with timeout
                    self.pipeline.get_state(GST_STATE_CHANGE_TIMEOUT)
                    logger.info("[AudioPassthrough] Audio passthrough stopped")
                except Exception as e:
                    logger.error(f"[AudioPassthrough] Error stopping: {e}")

                self.pipeline = None
                self.volume = None
                self.bus = None
        finally:
            self._lock.release()

    def restart(self, reason="manual"):
        """Force a full pipeline rebuild (web UI button / post-modeset re-prepare).

        Closing and reopening the ALSA playback device is what makes the
        rockchip HDMI-TX driver re-program its audio lane (audio infoframe +
        clock regen). That re-programming only happens at PCM prepare time,
        so a stream that was opened while the TX link was still training
        (TV power-on / video modeset race) plays into a dead audio lane
        forever — buffers flow, hw_ptr advances, but the TV hears nothing.
        The buffer-flow watchdog cannot see that state; a rebuild fixes it.

        Returns a dict for the web UI. The actual restart runs in a
        background thread (~1-2s audio dropout).
        """
        if not self.is_running:
            return {'success': False, 'error': 'Audio not running'}
        if self._restart_in_progress:
            return {'success': True, 'message': 'Restart already in progress'}
        logger.info(f"[AudioPassthrough] Pipeline restart requested ({reason})")
        # A requested restart is not a failure — skip the backoff penalty
        # so the rebuild happens after the base delay (~1s), not 2^n.
        self._consecutive_failures = 0
        threading.Thread(target=self._restart_pipeline, daemon=True,
                         name="audio-manual-restart").start()
        return {'success': True, 'message': 'Audio pipeline restarting (~1-2s dropout)'}

    def get_diagnostics(self):
        """End-to-end audio health check for the web UI Check Audio button.

        Walks the chain capture -> pipeline -> mute -> ALSA playback device
        and returns a verdict plus the raw signals, so silent-audio problems
        can be triaged from the Home tab without shell access.
        """
        status = self.get_status()
        diag = dict(status)
        diag['is_running'] = self.is_running
        diag['capture_device'] = self.capture_device
        diag['playback_device'] = self.playback_device
        diag['playback_fakesink'] = bool(getattr(self, '_playback_fakesink', False))

        # Kernel-side view of the playback PCM (authoritative — GStreamer
        # state can lie when PipeWire or a dead thread is involved).
        alsa_state = 'unknown'
        try:
            m = re.match(r'hw:(\d+),(\d+)', self.playback_device or '')
            if m:
                path = f"/proc/asound/card{m.group(1)}/pcm{m.group(2)}p/sub0/status"
                with open(path) as f:
                    content = f.read()
            else:
                content = ''
            sm = re.search(r'state:\s*(\w+)', content)
            if sm:
                alsa_state = sm.group(1)
        except Exception:
            alsa_state = 'unavailable'
        diag['alsa_playback_state'] = alsa_state

        problems = []
        if not self.is_running:
            problems.append('audio passthrough is not running')
        elif status.get('state') != 'playing':
            problems.append(f"pipeline not playing (state: {status.get('state')})")
        if diag['playback_fakesink']:
            problems.append('TV (HDMI-TX) disconnected — playback routed to fakesink')
        age = status.get('last_buffer_age', -1)
        if age is not None and (age < 0 or age > 3.0):
            problems.append('no audio buffers flowing from HDMI input')
        if status.get('muted'):
            problems.append('audio is muted (ad block active or stuck mute)')
        if alsa_state != 'RUNNING' and not diag['playback_fakesink'] and self.is_running:
            problems.append(f'ALSA playback device not running (state: {alsa_state})')
        drift = status.get('sync_drift_ms')
        if drift is not None and drift >= self.DRIFT_HARD_MS:
            problems.append(f'audio lagging video by ~{drift:.0f}ms beyond baseline (resync pending)')

        # Everything green but the source itself is quiet — not a fault,
        # but worth surfacing (paused video, menu without autoplay, etc.).
        source_silent = (not problems
                         and status.get('recent_level', 0.0) < 0.01)
        diag['source_silent'] = source_silent

        diag['problems'] = problems
        diag['ok'] = not problems
        if problems:
            diag['verdict'] = problems[0]
        elif source_silent:
            diag['verdict'] = 'audio path healthy — source is currently silent'
        else:
            diag['verdict'] = 'audio path healthy — sound is flowing to the TV'
        return diag

    # ------------------------------------------------------------------
    # A/V drift: measurement + resync (see the block comment in __init__)
    # ------------------------------------------------------------------
    def _queue_level_ms(self, name):
        """current-level-time of a named queue in ms, or None."""
        try:
            if not self.pipeline:
                return None
            q = self.pipeline.get_by_name(name)
            if q is None:
                return None
            return float(q.get_property('current-level-time')) / 1e6
        except Exception:
            return None

    def get_sync_levels(self) -> dict:
        sync = self._queue_level_ms('syncqueue')
        aq = self._queue_level_ms('audioqueue')
        drift = None if sync is None else round(sync - self.SYNC_BASELINE_MS, 1)
        return {
            'sync_level_ms': None if sync is None else round(sync, 1),
            'audioqueue_level_ms': None if aq is None else round(aq, 1),
            'sync_drift_ms': drift,
            'sync_baseline_ms': self.SYNC_BASELINE_MS,
        }

    def _source_silent(self) -> bool:
        try:
            return (max(self._level_history) if self._level_history else 0.0) < 0.01
        except Exception:
            return False

    def _should_resync(self, drift_ms, muted: bool, source_silent: bool, now: float):
        """Pure decision logic (unit-tested). Returns a reason string or None.

        - below DRIFT_RESYNC_MS: nothing, counter resets
        - >= DRIFT_HARD_MS: resync now (lag is clearly perceptible)
        - between: must persist DRIFT_SUSTAIN_CHECKS ticks, then wait for a
          quiet moment (muted or silent source) — but not forever: after
          4x the sustain window, go anyway.
        - all paths rate-limited by RESYNC_MIN_INTERVAL_S (hard: 30s).
        """
        if not self._drift_enabled or drift_ms is None:
            self._drift_over_checks = 0
            return None
        if drift_ms >= self.DRIFT_HARD_MS:
            reason = 'hard'
        elif drift_ms >= self.DRIFT_RESYNC_MS:
            self._drift_over_checks += 1
            if self._drift_over_checks < self.DRIFT_SUSTAIN_CHECKS:
                return None
            quiet = muted or source_silent
            if not quiet and self._drift_over_checks < self.DRIFT_SUSTAIN_CHECKS * 4:
                return None
            reason = 'quiet' if quiet else 'sustained'
        else:
            self._drift_over_checks = 0
            return None
        min_gap = 30.0 if reason == 'hard' else self.RESYNC_MIN_INTERVAL_S
        # _last_resync_time == 0 means "never" — no rate limit applies yet.
        if self._last_resync_time > 0 and now - self._last_resync_time < min_gap:
            return None
        return reason

    def resync_av(self, reason: str = 'manual') -> dict:
        """Drain syncqueue back to its baseline WITHOUT a pipeline restart.

        Shrinks max-size-time to the baseline and sets leaky=downstream so
        the queue discards its OLDEST buffers (the late backlog) on the next
        incoming buffer, then restores the original size/leaky. ~150ms.
        """
        if not self.pipeline or not self.is_running:
            return {'success': False, 'error': 'audio pipeline not running'}
        if self._restart_in_progress:
            return {'success': False, 'error': 'restart in progress'}
        q = self.pipeline.get_by_name('syncqueue')
        if q is None:
            return {'success': False, 'error': 'syncqueue not found'}
        before = self._queue_level_ms('syncqueue')
        try:
            # max-size-time=0 means UNLIMITED in GStreamer, so a 0 ms
            # baseline must drain to a small positive size instead.
            q.set_property('max-size-time', int(max(self.SYNC_BASELINE_MS, 5.0) * 1e6))
            q.set_property('leaky', 2)  # GST_QUEUE_LEAK_DOWNSTREAM: drop oldest
            time.sleep(0.15)
        finally:
            try:
                q.set_property('leaky', 0)
                q.set_property('max-size-time', int(self.SYNC_MAX_MS * 1e6))
            except Exception as e:
                logger.warning(f"[AudioPassthrough] resync restore failed: {e}")
        after = self._queue_level_ms('syncqueue')
        self._resync_count += 1
        self._last_resync_time = time.time()
        self._last_resync_reason = reason
        self._drift_over_checks = 0
        logger.info(f"[AudioPassthrough] A/V resync ({reason}): syncqueue "
                    f"{before if before is None else round(before)}ms -> "
                    f"{after if after is None else round(after)}ms "
                    f"(baseline {self.SYNC_BASELINE_MS:.0f}ms, total resyncs {self._resync_count})")
        return {'success': True, 'reason': reason, 'before_ms': before, 'after_ms': after}

    def _check_av_drift(self):
        """Watchdog hook: measure, decide, and resync if warranted."""
        if not self._drift_enabled or not self.pipeline or not self.is_running:
            return
        if getattr(self, '_playback_fakesink', False):
            return  # no TV audio path; nothing to keep in sync
        if getattr(self, 'SYNC_AUTO', False) and time.time() >= getattr(self, '_calibrate_at', float('inf')):
            self._calibrate_at = time.time() + self.CALIBRATE_INTERVAL_S
            self.calibrate_sync('periodic')
        level = self._queue_level_ms('syncqueue')
        if level is None:
            return
        self._last_sync_level_ms = level
        if level > self._max_sync_level_ms:
            self._max_sync_level_ms = level
        drift = level - self.SYNC_BASELINE_MS
        reason = self._should_resync(drift, self.is_muted, self._source_silent(), time.time())
        logger.debug(f"[AudioPassthrough] syncqueue={level:.0f}ms drift={drift:+.0f}ms "
                     f"over={self._drift_over_checks} -> {reason}")
        if reason:
            self.resync_av(reason)

    def request_calibration(self, delay_s: float = 10.0):
        """Re-measure soon, e.g. after ustreamer restarted with a new rate."""
        self._calibrate_at = min(self._calibrate_at, time.time() + delay_s)

    def calibrate_sync(self, reason: str = 'manual', force: bool = False) -> dict:
        """Measure the video latency and set the audio delay to match it.

        delay = box video (measured) + display video (EDID) - display audio
        (EDID) - box audio (measured) + the learned offset for this display.
        See av_sync.py.
        """
        import av_sync
        if not self.video_latency_fn:
            return {'success': False, 'error': 'no video latency source'}
        try:
            m = self.video_latency_fn()
        except Exception as e:
            m = None
            logger.debug(f"[AudioPassthrough] video latency measurement failed: {e}")
        if not m or m.get('ustreamer_ms') is None:
            return {'success': False, 'error': 'video latency not measurable (ustreamer down?)'}
        if not m.get('display_id'):
            # No TV/projector connected: there is no picture to sync to. Doing
            # it anyway set the delay to the box alone (~18 ms instead of the
            # Optoma's ~347) and saved it, so the sound ran ~330 ms early
            # after the projector came back until the next calibration, up to
            # 5 min later (minus, 2026-10-19). Keep the delay as it is.
            return {'success': False, 'error': 'no display connected'}
        disp_v = m.get('display_video_ms') or 0.0
        disp_a = m.get('display_audio_ms') or 0.0
        display = m.get('display_id') or 'unknown'
        if display != self._display_id:
            self._display_id = display
            self._display_name = m.get('display_name') or display
            force = True                       # a different display: no stale smoothing
        offset = self.sync_offsets.get(display)
        if offset is None:
            offset = 0.0
            if self.legacy_trim_ms is not None:
                # Carry the owner's old global trim over so the delay stays
                # where they set it by ear (the EDID part is now counted
                # separately, so it comes out of the trim).
                offset = av_sync.clamp_trim(self.legacy_trim_ms - disp_v + disp_a)
                self.legacy_trim_ms = None
            self.sync_offsets[display] = offset
            self._sync_settings_changed()
        box_video = av_sync.video_latency_ms(m['ustreamer_ms'], m.get('source_fps') or 60.0,
                                             m.get('display_pipeline_ms'))
        video_ms = box_video + disp_v
        aq = self._queue_level_ms('audioqueue') or 0.0
        self._cap_audioqueue()
        target = av_sync.target_delay_ms(video_ms, av_sync.AUDIOQUEUE_TYPICAL_MS, offset,
                                         display_audio_ms=disp_a)
        drained = None
        if not self._calibrated_once:
            force = True                       # first calibration since start
        value = self._smoother.propose(target, self.SYNC_BASELINE_MS, force=force)
        if value is not None and abs(value - self.SYNC_BASELINE_MS) >= 1.0:
            self.set_sync_delay(value, reason=f"calibration ({reason})")
            self._sync_settings_changed()
        self._calibrated_once = True
        self._last_calibration = {
            'at': time.time(), 'reason': reason,
            'ustreamer_ms': round(m['ustreamer_ms'], 1), 'source_fps': m.get('source_fps'),
            'box_video_ms': round(box_video, 1),
            'display_pipeline_ms': (None if m.get('display_pipeline_ms') is None
                                    else round(m['display_pipeline_ms'], 1)),
            'display': self._display_name, 'display_video_ms': disp_v, 'display_audio_ms': disp_a,
            'video_latency_ms': round(video_ms, 1), 'audioqueue_ms': round(aq, 1),
            'offset_ms': offset, 'target_delay_ms': target,
            'applied_ms': value, 'pending_ms': self._smoother.pending,
            'audioqueue_drained_to_ms': drained,
        }
        logger.info(f"[AudioPassthrough] A/V calibration ({reason}): box video {box_video:.0f}ms "
                    f"(ustreamer {m['ustreamer_ms']:.0f}ms, display pipeline "
                    f"{'n/a' if m.get('display_pipeline_ms') is None else '%.0fms' % m['display_pipeline_ms']}) "
                    f"+ {self._display_name} {disp_v:.0f}ms"
                    f" - display audio {disp_a:.0f}ms, audioqueue {aq:.0f}ms, offset {offset:+.0f}ms "
                    f"-> target {target:.0f}ms, delay {self.SYNC_BASELINE_MS:.0f}ms"
                    + ("" if value is not None else
                       ("" if self._smoother.pending is None else " (waiting for a second reading)"))
                    + ("" if drained is None else f", audioqueue drained to {drained:.0f}ms"))
        return {'success': True, **self._last_calibration}

    def set_sync_delay(self, delay_ms: float, reason: str = 'manual') -> dict:
        """Change the audio delay live: no restart, no PCM close.

        Raising it makes syncqueue hold output until it has the extra audio
        (a gap of the difference, once). Lowering it drains the oldest audio
        down to the new floor, as resync_av does.
        """
        import av_sync
        delay_ms = round(max(0.0, min(av_sync.MAX_DELAY_MS, float(delay_ms))), 1)
        old = self.SYNC_BASELINE_MS
        self.SYNC_BASELINE_MS = delay_ms
        self.SYNC_MAX_MS = delay_ms + self.SYNC_HEADROOM_MS
        q = self.pipeline.get_by_name('syncqueue') if self.pipeline else None
        if q is not None:
            try:
                q.set_property('min-threshold-time', int(delay_ms * 1e6))
                q.set_property('max-size-time', int(self.SYNC_MAX_MS * 1e6))
            except Exception as e:
                logger.warning(f"[AudioPassthrough] could not set sync delay: {e}")
            if delay_ms < old:
                self.resync_av(f'delay {old:.0f}->{delay_ms:.0f}ms')
        logger.info(f"[AudioPassthrough] A/V delay {old:.0f}ms -> {delay_ms:.0f}ms ({reason})")
        return {'success': True, 'delay_ms': delay_ms, 'previous_ms': old}

    @property
    def sync_trim_ms(self) -> float:
        """The learned offset for the display that is connected now."""
        return float(self.sync_offsets.get(self._display_id, 0.0) or 0.0)

    def set_sync_trim(self, trim_ms: float) -> dict:
        """Owner's -/+: the offset for THIS display. Applied at once."""
        import av_sync
        self.sync_offsets[self._display_id] = av_sync.clamp_trim(trim_ms)
        self.legacy_trim_ms = None
        self._sync_settings_changed()
        result = self.calibrate_sync('trim', force=True)
        if not result.get('success'):
            self.set_sync_delay(self.SYNC_BASELINE_MS, reason='trim')
        return self.get_sync_info()

    def _sync_settings_changed(self):
        cb = getattr(self, 'on_sync_settings', None)
        if cb:
            try:
                cb({'av_sync_offsets': dict(self.sync_offsets),
                    'av_sync_last_delay_ms': self.SYNC_BASELINE_MS})
            except Exception as e:
                logger.debug(f"[AudioPassthrough] saving A/V settings failed: {e}")

    def get_sync_info(self) -> dict:
        return {
            'success': True,
            'delay_ms': self.SYNC_BASELINE_MS,
            'trim_ms': self.sync_trim_ms,
            'display': self._display_name,
            'auto': self.SYNC_AUTO,
            'last_calibration': self._last_calibration,
            **self.get_sync_levels(),
        }

    def _cap_audioqueue(self):
        """Keep audioqueue at its small cap (also fixes a pipeline built
        before the cap existed, live)."""
        q = self.pipeline.get_by_name('audioqueue') if self.pipeline else None
        if q is None:
            return
        want = int(av_sync.AUDIOQUEUE_MAX_MS * 1e6)
        try:
            if q.get_property('max-size-time') != want:
                q.set_property('max-size-buffers', 0)
                q.set_property('max-size-time', want)
                logger.info(f"[AudioPassthrough] audioqueue capped at {av_sync.AUDIOQUEUE_MAX_MS:.0f}ms")
        except Exception as e:
            logger.debug(f"[AudioPassthrough] could not cap audioqueue: {e}")

    def _drain_queue(self, name: str, keep_ms: float):
        """Drop a leaky queue's oldest audio down to ~keep_ms. Returns the level after."""
        q = self.pipeline.get_by_name(name) if self.pipeline else None
        if q is None:
            return None
        try:
            orig = q.get_property('max-size-time')
            q.set_property('max-size-time', int(max(keep_ms, 5.0) * 1e6))
            time.sleep(0.12)
            q.set_property('max-size-time', orig)
        except Exception as e:
            logger.debug(f"[AudioPassthrough] drain {name} failed: {e}")
        return self._queue_level_ms(name)

    def reset_av_sync(self):
        """Manually reset A/V sync by flushing the sync queue.

        This can be called via the web UI when audio/video are out of sync.
        Causes a brief audio dropout (~300ms) while the queue refills.

        Returns:
            dict with success status and message
        """
        if not self.is_running:
            return {'success': False, 'error': 'Audio not running'}

        if not self.pipeline:
            return {'success': False, 'error': 'No audio pipeline'}

        # Drain-to-baseline (no PCM close, no dropout). The old flush path
        # (_flush_sync_queue) is kept for reference but not used: it drops the
        # pipeline out of PLAYING and needs a full restart to recover.
        result = self.resync_av('manual')
        if result.get('success'):
            b, a = result.get('before_ms'), result.get('after_ms')
            return {'success': True,
                    'message': f"A/V resynced (syncqueue {b and round(b)}ms -> {a and round(a)}ms), no dropout"}
        # Fall back to full pipeline restart
        logger.info(f"[AudioPassthrough] Resync unavailable ({result.get('error')}), doing full restart for A/V sync")
        threading.Thread(target=self._restart_pipeline, daemon=True).start()
        return {
            'success': True,
            'message': 'A/V sync reset via pipeline restart - audio will resume in ~1s'
        }

    def destroy(self):
        """Clean up resources."""
        self.stop()


# ===========================================================================
# Audio ASR Tap — ring buffer for ASR worker consumption
# ===========================================================================


class AudioASRTap:
    """Ring-buffer audio tap fed by the GStreamer appsink on the ASR
    pipeline branch.

    Receives 16kHz mono S16LE buffers from the GStreamer appsink
    callback (called from a GStreamer streaming thread, NOT the main
    Python thread). Writes them into a fixed-size numpy ring buffer.
    Exposes `snapshot_to_wav(seconds)` for the ASR worker to atomically
    grab the most recent N seconds as a WAV file on disk for
    the ASR worker (faster-whisper).

    Threading model:
      - GStreamer streaming thread: holds _lock briefly to append samples
      - ASR thread:                 holds _lock briefly to copy the
                                    snapshot region out of the ring
      - Both lock holds are O(samples) without I/O; the lock is fine to
        be a regular Lock, no contention concern.

    Survives pipeline restarts because `attach_to` is called fresh in
    `_init_pipeline` each time the GStreamer pipeline is rebuilt. The
    ring buffer state persists across restarts (older audio stays until
    overwritten) — desired behaviour, since whisper inference doesn't
    care about discontinuities and a brief audio gap mid-buffer just
    looks like silence in the transcript.
    """

    SAMPLE_RATE = 16000
    CHANNELS = 1
    SAMPLE_WIDTH_BYTES = 2  # S16LE
    BUFFER_SECONDS = 8  # Hold a bit more than the 5s window so we never run short

    def __init__(self, wav_path: str = '/dev/shm/minus_asr_window.wav'):
        # numpy import is local so AudioPassthrough's import chain stays
        # numpy-free for installs that never enable the tap.
        import numpy as np
        self._np = np
        self.wav_path = wav_path
        self._buffer_samples = self.SAMPLE_RATE * self.BUFFER_SECONDS
        self._ring = np.zeros(self._buffer_samples, dtype=np.int16)
        self._write_pos = 0      # Next index to write (0..buffer_samples-1)
        self._samples_written = 0  # Total samples ever received
        self._lock = threading.Lock()
        self._last_buffer_time = 0.0
        self._attach_count = 0   # Bumped on each attach_to (track restarts)

    def attach_to(self, appsink):
        """Connect this tap to a GStreamer appsink. Idempotent; called
        once per `_init_pipeline` invocation (including across pipeline
        restarts)."""
        appsink.connect('new-sample', self._on_new_sample)
        self._attach_count += 1

    def _on_new_sample(self, appsink):
        """GStreamer appsink callback. Pull the sample and append to the
        ring buffer. Runs on a GStreamer streaming thread."""
        sample = appsink.emit('pull-sample')
        if sample is None:
            return Gst.FlowReturn.OK
        buf = sample.get_buffer()
        if buf is None:
            return Gst.FlowReturn.OK
        ok, mapinfo = buf.map(Gst.MapFlags.READ)
        if not ok:
            return Gst.FlowReturn.OK
        try:
            samples = self._np.frombuffer(mapinfo.data, dtype=self._np.int16)
            n = len(samples)
            if n == 0:
                return Gst.FlowReturn.OK
            with self._lock:
                end = self._write_pos + n
                if end <= self._buffer_samples:
                    self._ring[self._write_pos:end] = samples
                else:
                    split = self._buffer_samples - self._write_pos
                    self._ring[self._write_pos:] = samples[:split]
                    self._ring[:n - split] = samples[split:]
                self._write_pos = end % self._buffer_samples
                self._samples_written += n
                self._last_buffer_time = time.time()
        finally:
            buf.unmap(mapinfo)
        return Gst.FlowReturn.OK

    def snapshot_to_wav(self, seconds: float = 5.0) -> bool:
        """Write the most recent `seconds` of audio to self.wav_path as
        a 16kHz mono 16-bit WAV file. Atomic via tmp + rename.

        Returns False if the ring buffer doesn't yet have `seconds` of
        audio (cold start) — the ASR worker waits and retries.
        """
        n_samples = min(int(seconds * self.SAMPLE_RATE), self._buffer_samples)
        with self._lock:
            if self._samples_written < n_samples:
                return False
            start = (self._write_pos - n_samples) % self._buffer_samples
            if start + n_samples <= self._buffer_samples:
                data = self._ring[start:start + n_samples].copy()
            else:
                first_part = self._buffer_samples - start
                data = self._np.concatenate([
                    self._ring[start:],
                    self._ring[:n_samples - first_part],
                ])

        # Atomic write — whisper-cli may open the file while we're
        # writing if we don't go through tmp+rename.
        tmp = self.wav_path + '.tmp'
        with wave.open(tmp, 'wb') as wf:
            wf.setnchannels(self.CHANNELS)
            wf.setsampwidth(self.SAMPLE_WIDTH_BYTES)
            wf.setframerate(self.SAMPLE_RATE)
            wf.writeframes(data.tobytes())
        os.replace(tmp, self.wav_path)
        return True

    @property
    def last_buffer_age(self) -> float:
        """Seconds since the last appsink callback. -1 if no buffer ever
        received (no audio source connected, or pipeline not running)."""
        if self._last_buffer_time == 0.0:
            return -1.0
        return time.time() - self._last_buffer_time

    @property
    def is_active(self) -> bool:
        age = self.last_buffer_age
        return 0.0 <= age < 5.0

    def get_status(self) -> dict:
        return {
            'attached_count': self._attach_count,
            'samples_written': self._samples_written,
            'last_buffer_age_s': round(self.last_buffer_age, 2),
            'is_active': self.is_active,
            'buffer_seconds': self.BUFFER_SECONDS,
            'wav_path': self.wav_path,
        }
