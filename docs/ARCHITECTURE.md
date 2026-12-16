# Minus Architecture

## System Overview

```
┌──────────────┐     ┌────────────────────┐     ┌─────────────────────┐
│   HDMI-RX    │────▶│     ustreamer      │────▶│  GStreamer Pipeline │
│ /dev/video0  │     │ (MJPEG encoding)   │     │  (queue + kmssink)  │
│  4K@30fps    │     │                    │     │                     │
│              │     │   :9090/stream     │     │                     │
│              │     │   :9090/snapshot   │     │                     │
└──────────────┘     └────────┬───────────┘     └─────────────────────┘
                              │
                              ▼ HTTP snapshot (~150ms, non-blocking)
              ┌───────────────┴───────────────┐
              │                               │
     ┌────────┴────────┐           ┌──────────┴──────────┐
     │   OCR Worker    │           │    d1 Worker        │
     │  ┌───────────┐  │           │  ┌───────────────┐  │
     │  │ PaddleOCR │  │           │  │ d1-omni-600M  │  │
     │  │ NPU core 0│  │           │  │ NPU core 2    │  │
     │  │ ~200ms    │  │           │  │ ~0.8s         │  │
     │  └───────────┘  │           │  └───────────────┘  │
     └────────┬────────┘           └──────────┬──────────┘
              │                               │
              └───────────────┬───────────────┘
                              │
                     ┌────────┴────────┐
                     │ Blocking Mode   │
                     │ (ustreamer API) │
                     └─────────────────┘
```

## Hardware Requirements

### Board: RK3588 (everything runs on it)
- **SoC**: Rockchip RK3588
- **NPU**: 3 cores, 6 TOPS: PaddleOCR on core 0, SenseVoice ASR on core 1, d1 on core 2
- **HDMI-RX**: 4K@30fps video capture
- **HDMI-TX**: 4K@60fps video output
- **Memory**: 8GB minimum (d1's weights, 2.7 GB, live in host RAM; Minus uses ~4.6 GB in all)

No add-on accelerator: the decision model (d1-omni-600M, fine-tuned, 320×320 fp16 RKNN)
replaced the Axera AX-M1 card's LFM2.5-VL model on 2026-11-28.

## Software Components

### Core Modules

| Module | File | Purpose |
|--------|------|---------|
| Main | `minus.py` | Entry point, orchestration |
| Ad Blocker | `src/ad_blocker.py` | GStreamer pipeline, blocking API |
| Audio | `src/audio.py` | Audio passthrough, mute control |
| OCR Client | `src/ocr.py` | PaddleOCR model + `AD_EXCLUSIONS`, keyword scan |
| OCR Worker | `src/ocr_worker.py` | Process-based OCR with hard 1.0s timeout, warmup, keepalive |
| d1 Client | `src/d1_decider.py` | d1 on RKNN NPU core 2 — `detect_ad` (P(yes) from the ad graph), `query_image` (top class from the screen graph); one vision pass per call |
| d1 Worker | `src/decider_worker.py` | Process-based d1 (`DeciderProcess`) with soft (3.0s) / hard (4.0s) timeout, P95 latency auto-recovery, `_call_lock` serializing detect_ad and query_image |
| Health | `src/health.py` | Health monitoring, recovery, ALSA zombie detection, HDMI DPMS reinit |
| Web UI | `src/webui.py` | Flask web interface |

### Support Modules

| Module | File | Purpose |
|--------|------|---------|
| Fire TV | `src/fire_tv.py` | ADB remote control |
| Fire TV Setup | `src/fire_tv_setup.py` | Auto-setup flow |
| Roku | `src/roku.py` | ECP (External Control Protocol) remote control |
| Device Config | `src/device_config.py` | Device type selection + persistence (Fire TV / Roku / Google TV / generic) |
| WiFi Manager | `src/wifi_manager.py` | Captive portal and AP-mode fallback |
| Overlay | `src/overlay.py` | Notification overlays |
| Vocabulary | `src/vocabulary.py` | Spanish vocabulary list |
| Screenshots | `src/screenshots.py` | Training data with dHash dedup |
| Autonomous Mode | `src/autonomous_mode.py` | Device-agnostic d1-guided playback |
| Skip Detection | `src/skip_detection.py` | Skip button detection |
| Config | `src/config.py` | Configuration dataclass |
| Capture | `src/capture.py` | Snapshot capture |
| Console | `src/console.py` | Console blanking |
| DRM | `src/drm.py` | DRM output probing, adaptive 4K bandwidth fallback |
| V4L2 | `src/v4l2.py` | V4L2 device probing |

### Detection Loop Execution Model

OCR and d1 do *not* run on pooled threads inside the main loop. Each is
a long-lived child process:

- `OCRProcess` (`src/ocr_worker.py`) loads the RKNN model once, processes
  requests via a `multiprocessing.Queue`, and has a **hard 1.0s timeout**
  backed by worker-process kill-and-restart with exponential backoff.
- `DeciderProcess` (`src/decider_worker.py`) loads d1 once (three RKNN
  graphs on NPU core 2: vision, ad decision, screen decision) and uses a
  **soft/hard timeout** split: soft (3.0s) returns `"TIMEOUT"` to the
  caller while letting the worker keep finishing; hard (4.0s) kills the
  worker. In parallel, a rolling 10-sample P95 latency check triggers an
  auto-recovery restart above 3.0s. If a recent restart did not clear the
  state, the next trigger escalates to a *deep* restart with a longer
  NPU-release backoff. d1 generates no tokens, so latency is near-constant
  (~0.8s at 320×320).
- Both processes run warmup inferences at start and a periodic keepalive
  to avoid NPU cold-start penalties on the first real frame.
- `DeciderProcess._call_lock` serializes `detect_ad` and `query_image` so the
  autonomous-mode thread and the main detection-loop thread cannot race
  on the shared request/response queue.

## Data Flow

### Video Pipeline

1. **Capture**: HDMI-RX captures video at 4K@30fps
2. **Encoding**: ustreamer encodes to MJPEG via MPP hardware
3. **Streaming**: HTTP stream available at :9090/stream
4. **Display**: GStreamer pipeline decodes and displays via DRM/KMS
5. **Blocking**: ustreamer composites blocking overlay at 60fps

### ML Detection Pipeline

1. **Snapshot**: HTTP GET to :9090/snapshot (~150ms)
2. **Parallel Processing**:
   - OCR: Downscale to 960x540, run PaddleOCR
   - d1: Squash to 320x320, run on NPU core 2 (is it an ad? / screen state)
3. **Voting**: Combine results with weighted logic
4. **Action**: Trigger/release blocking based on consensus

### Audio Pipeline

```
alsasrc (HDMI-RX) ──┐
                    ├──► audiomixer ──► volume ──► alsasink (HDMI-TX)
audiotestsrc ───────┘
(silent keepalive)
```

## Threading Model

### Main Thread
- Orchestrates startup/shutdown
- Handles signals (SIGINT, SIGTERM)

### Background Threads

| Thread | Purpose | Interval |
|--------|---------|----------|
| OCR Dispatcher | Send snapshots to `OCRProcess` and collect results | ~500ms |
| d1 Dispatcher | Send snapshots to `DeciderProcess` and collect results | ~1s |
| Health Monitor | Check subsystem health | 5s |
| Vocabulary Rotation | Rotate displayed word | 11-15s |
| Debug Update | Update debug overlay | 2s |
| Video Watchdog | Detect pipeline stalls | 3s |
| Audio Watchdog | Detect audio stalls | 3s |
| Fire TV Keepalive | Maintain ADB connection | 5min |
| Autonomous Mode | d1 screen check + keepalive | 60s check, 2min d1 |

### Thread Safety

**Lock Usage:**

| Module | Lock | Protects |
|--------|------|----------|
| `ad_blocker.py` | `_lock` | `is_visible`, `current_source`, animation state |
| `audio.py` | `_lock` | `is_muted`, pipeline state, restart flag |
| `fire_tv.py` | `_lock` | `_connected`, `_device`, connection state |
| `health.py` | `_status_lock` | Health status updates |
| `capture.py` | `_capture_lock` | Rate limiting between workers |
| `capture.py` | `_session_lock` | HTTP session creation |
| `autonomous_mode.py` | `_lock` | Active state, schedule, settings |

**Thread-Safe Patterns:**

1. **State Reads**: Use `with self._lock:` for compound reads
2. **State Updates**: Always lock before modifying shared state
3. **API Calls**: HTTP calls are inherently thread-safe
4. **GStreamer**: Pipeline accessed from single thread only
5. **Atomic Flags**: `threading.Event()` for stop signals

**Critical Sections:**

```python
# Example: ad_blocker.py show/hide
def show(self, source='default'):
    with self._lock:
        if self.is_visible:
            return
        self.is_visible = True
        self.current_source = source
    # API calls outside lock to prevent blocking
    self._send_blocking_request(...)
```

**Watchdog Pattern:**

```python
# Watchdogs use Event for clean shutdown
self._stop_event = threading.Event()

def _watchdog_loop(self):
    while not self._stop_event.is_set():
        self._check_health()
        self._stop_event.wait(timeout=5.0)  # Interruptible sleep
```

**Rate Limiting:**

The capture module uses a global lock to prevent HTTP contention:
- Minimum 500ms between captures during normal operation
- Minimum 1s between captures during blocking (MPP encoder busy)

## API Endpoints

### ustreamer API (port 9090)

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/stream` | GET | MJPEG video stream |
| `/snapshot` | GET | Single JPEG frame |
| `/state` | GET | Device state JSON |
| `/blocking` | GET | Blocking mode config |
| `/blocking/set` | GET | Configure blocking |
| `/blocking/background` | POST | Upload NV12 background |
| `/overlay` | GET | Notification overlay config |
| `/overlay/set` | GET | Configure overlay |

### Web UI API (port 80)

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/api/status` | GET | System status |
| `/api/health` | GET | Health check |
| `/api/detections` | GET | Detection history |
| `/api/logs` | GET | Recent logs |
| `/api/pause/<mins>` | POST | Pause blocking |
| `/api/resume` | POST | Resume blocking |
| `/api/video/restart` | POST | Restart video pipeline |
| `/api/video/color` | GET/POST | Color settings |
| `/api/audio/sync-reset` | POST | Reset A/V sync |
| `/api/firetv/status` | GET | Fire TV status |
| `/api/firetv/command` | POST | Send Fire TV command |
| `/api/blocking/skip` | POST | Trigger Fire TV skip |
| `/api/autonomous` | GET | Autonomous mode status |
| `/api/autonomous/enable` | POST | Enable autonomous mode |
| `/api/autonomous/schedule` | POST | Set schedule |
| `/api/screenshots/review/<cat>` | GET | Unreviewed screenshots |
| `/api/screenshots/classify` | POST | Move between categories |
| `/api/screenshots/approve` | POST | Mark as reviewed |
| `/api/screenshots/undo` | POST | Undo last action |

## Configuration

### MinusConfig Dataclass

```python
@dataclass
class MinusConfig:
    device: str = "/dev/video0"
    screenshot_dir: str = "screenshots"
    ocr_timeout: float = 1.5
    ustreamer_port: int = 9090
    webui_port: int = 80
    max_screenshots: int = 0
```

### Environment Detection

At startup, Minus auto-detects:
1. Connected HDMI output (HDMI-A-1 or HDMI-A-2)
2. Display's preferred resolution
3. NV12-capable DRM plane
4. Audio output device matching HDMI output
5. V4L2 device format (NV12, BGR24, etc.)

## Health Monitoring and Recovery

The health monitor (`src/health.py`) runs in a background thread and checks:

| Subsystem | Check | Recovery |
|-----------|-------|----------|
| HDMI signal | v4l2-ctl --query-dv-timings | Show "NO SIGNAL" overlay, mute audio |
| No HDMI at startup | check_hdmi_signal() | Show the bouncing NO SIGNAL screen (see *Boot Splash, INITIALIZING and NO SIGNAL Screens*) |
| ustreamer | HTTP HEAD to :9090/snapshot | Restart ustreamer + video pipeline |
| Video pipeline | Buffer flow + FPS monitoring | Restart pipeline with exponential backoff |
| Output FPS | GStreamer pad probe | Log warning if < 25fps |
| d1 | Consecutive timeouts < 5 | Degrade to OCR-only, retry d1 after 30s |
| Memory | Usage < 90% | Force GC, clear frame buffers |
| Disk | Free > 500MB | Log warning |

**HDMI Disconnect/Reconnect Recovery:**
- Detects HDMI signal loss via ustreamer's `/state` API (`captured_fps` field)
- Signal considered lost if FPS is 0 for more than 5 seconds (handles source going to sleep)
- Shows "NO SIGNAL" overlay and mutes audio immediately
- On signal restoration: restarts ustreamer → restarts video pipeline → restores display
- Full recovery typically completes in ~7 seconds

**Display Output Resilience (HDMI-TX Disconnected):**
- Service continues running even if HDMI-TX display output is disconnected
- ustreamer runs independently for web preview and ML detection
- Web UI shows "DISPLAY DISCONNECTED" overlay with grayscale video feed underneath
- Display retry loop attempts reconnection every 7 seconds (only display pipeline, not ustreamer)
- OCR/d1 ad detection continues working without display output
- API exposes `display_connected` and `display_error` fields in `/api/status`

**Video Pipeline Watchdog:**
- Buffer watchdog detects stalls (10 seconds without buffer)
- Monitors GStreamer pipeline state (must be PLAYING)
- Handles HTTP connection errors from souphttpsrc
- Handles unexpected EOS (end-of-stream) events
- Exponential backoff for restarts (1s → 2s → 4s → ... → 30s max)
- Backoff resets after 10 seconds of sustained buffer flow

**Startup grace period:**
- 30-second grace period before ustreamer health checks begin
- Prevents false positives during d1 model loading

**Graceful degradation (startup):**
- OCR initialization: 3 retries with 2s delay, continues without OCR if all fail
- d1 model loading: 3 retries with 5s delay, continues without d1 if all fail
- Both failures are non-fatal — the system runs with whatever subsystems loaded
- `ocr_ready` and `ocr_disabled` fields in `/api/status` (matching existing `d1_ready`/`d1_disabled`)
- OCR status badge in web UI header: `OCR: Ready / Disabled / Failed`

**Graceful degradation (runtime):**
- If d1 fails 5+ times consecutively, switches to OCR-only mode
- d1 restart is attempted after 30 seconds in background
- OCR continues working independently

**Scene skip cap:**
- OCR: Force run after 30 consecutive skips
- d1: Force run after 10 consecutive skips
- Prevents missing ads that appear without scene change

**Periodic logging:**
- FPS logged every 60 seconds
- Full status logged every 5 minutes (uptime, fps, hdmi, video, audio, d1, mem, disk)

## Build & Deployment

### Dependencies

```bash
# System packages
sudo apt install -y gstreamer1.0-tools gstreamer1.0-plugins-* \
  librockchip-mpp-dev libfreetype-dev fonts-dejavu-core fonts-ibm-plex

# Python packages
pip3 install pyclipper shapely numpy opencv-python flask requests \
  androidtv rknnlite
```

### ustreamer Build

```bash
git clone https://github.com/garagehq/ustreamer.git
cd ustreamer && make WITH_MPP=1
```

### PyInstaller Build

```bash
pip3 install pyinstaller
pyinstaller minus.spec
```

### Service Installation

```bash
sudo ./install.sh   # Install service
sudo ./uninstall.sh # Remove service
```

## Performance Metrics

| Metric | Target | Actual |
|--------|--------|--------|
| Video FPS | 60fps | ~50-60fps (30fps capped in thermal-degraded mode) |
| Blocking FPS | 60fps | 60fps |
| OCR latency | <500ms | ~180ms p50, ~275ms p90 (PP-OCRv6) |
| d1 latency | <1.5s | ~0.8s |
| Blocking start | <500ms | ~300ms |
| Blocking end | <300ms | ~250ms |
| Memory usage | <2GB | ~1.5GB |
