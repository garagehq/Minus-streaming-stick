# Minus Features

## Overview

Minus is an HDMI passthrough device that detects and blocks advertisements in real-time using machine learning on the RK3588's 3-core NPU (OCR, speech recognition and the d1 decision model, one core each; no add-on accelerator).

## Core Features

### Ad Detection

**ML Pipeline (all on the RK3588's 3-core NPU):**
- **PaddleOCR PP-OCRv6** on NPU core 0 (~180ms p50 / ~275ms p90 per frame) — detects text-based ad indicators, and reads an ad's own countdown to know how long to hold the block
- **d1** (model Minus v0.3, `minus-v0.3`: Liquid's d1-omni-600M fine-tuned for Minus) on NPU core 2 (~0.8s per decision at 320×320, one forward pass, no tokens generated) — is this frame an ad, and the screen state for autonomous mode
- Both workers run in dedicated **subprocesses** (`src/ocr_worker.py`, `src/decider_worker.py`) with hard timeouts so a stuck NPU inference can never freeze the detection loop. The worker processes ship with warmup inferences, keepalive pings, and soft/hard timeout escalation.

**Detection Methods:**
- OCR keyword matching (Skip, Ad, Advertisement, timestamp patterns, etc.)
- OCR self-overlay exclusions: Minus' own on-screen notifications (e.g. "Ad skipping enabled") are excluded from ad detection so the system does not self-trigger
- d1 frame classification with a confidence (P(ad)) feeding the sliding window
- Weighted voting with anti-waffle protection
- Home screen detection to prevent false positives (with `AD_ONLY_KEYWORDS` guard to avoid home-screen triggers during ads that also contain "Shorts"/"Search" text)
- Transition frame detection for smoother blocking

### Blocking Overlay

**When ads are detected:**
- Full-screen blocking overlay at 60fps
- Pixelated background from pre-ad content (optional)
- Live preview window showing blocked content — **desaturated** (greyscale chroma) by default so the Spanish overlay is more eye-catching than the ad
- Spanish vocabulary practice during blocks
- Debug dashboard with stats

**Overlay Features:**
- Smooth animations (0.3s start, 0.25s end)
- Multi-color text rendering via FreeType — Spanish word cycles through a 10-color YUV palette (purple / magenta / cyan / lime / amber / pink / mint / sky / coral / teal) each rotation so the overlay doesn't feel static
- Hardware-accelerated compositing in ustreamer MPP encoder
- Configurable preview window, debug overlay, and greyscale-preview flag (all toggleable in the web UI Settings tab)

**Block-duration falloff:**
Minimum block time starts at 3.0s for the first ad in a sequence and shrinks by 0.5s on each consecutive ad (3.0 → 2.5 → 2.0 → 1.5 → 1.0s). Floor is 1.5s when OCR+d1 both agree, 1.0s when OCR is alone. Counter resets after 30s without a block. The goal: unblock as soon as the ad actually ends instead of holding a fixed 3-4s every time. Can be disabled from Settings → Blocking Optimizations.

**HDMI reconnect grace period:**
For 90 seconds after the TV reconnects (detected by the health monitor), ad blocking is suppressed so the user can navigate menus without overlays jumping in. Toggleable from Settings → Blocking Optimizations.

**Replacement modes (Settings → Replace):**
The blocking overlay rolls a single *replacement mode* at the start of each ad break and sticks with it for the whole break (plus a 30-second cooldown so back-to-back ads reuse the same style). Available kinds:
- **Vocabulary** — Spanish words with 1-2 example sentences (default)
- **Did You Know?** — short trivia cards (`src/facts.py`)
- **Photo Screensaver** — cycles user-uploaded photos as the blocking background every 5 seconds. Photos are uploaded via the web UI Settings → Replace tab, stored under `~/.minus_media/photos/` (re-encoded to 1920px max, JPEG quality 85, capped at 200 photos / 200 MB).

The overlay also gets:
- **Pixelated pre-ad background** — heavy pixelation + 60% darken of the screen as it looked ~6s before the ad. Gives context without competing for attention. Falls back to a dark radial gradient when the snapshot buffer is empty (e.g. within the first seconds after a restart).
- **Ad countdown bar** — when OCR reads "Ad 0:30" or "Ad 10", a `[###...] 12s` bar drains in real time so the user sees how long is left.
- **Only block when there's sound** (`block_requires_audio`), for d1-alone detections: no d1-alone block starts after 3 s of silence and one ends after 10 s — menus, banners and pauses are silent and fool d1. Ads OCR can read block regardless. ASR (SenseVoice on NPU core 1) confirms, and vetoes a d1-alone block when d1 is under 95%. See docs/ASR.md.
- **Audio-reactive visualizer** — a short ASCII ramp bar (`' .,-;+ox*#@'`) driven by RMS of the alsasrc capture in `src/audio.py`. Bounded 16-sample deque — no memory growth over a 24h run.
- **Rotating Spanish word color** — 10-color YUV palette cycled per rotation.

### Audio Passthrough

**Features:**
- Full HDMI audio passthrough (48kHz stereo)
- Instant mute/unmute during ad blocking
- Automatic A/V sync reset every 45 minutes
- Silent keepalive to prevent pipeline stalls
- Exponential backoff restart on failures
- **Lip sync that adapts** (`src/av_sync.py`): the audio delay = box video
  latency (measured from ustreamer's per-frame headers) + the display's video
  latency (its EDID's HDMI lip-sync fields) - the display's audio latency - the
  audio path's own buffers + a correction learned per display (Settings → Audio
  → Audio Delay Trim, −/+ 20 ms, remembered per EDID). Re-measured every 5 min
  and after each ustreamer restart; changes only when two readings agree, by
  > 40 ms, and are applied to the live queue (no restart). Starts from the last
  delay that was right.
- **Capture fixed at 30 fps** (`capture_fps` setting, 0 = old source-rate +
  thermal cap): switching rates restarted ustreamer, which dropped the block
  on screen and moved the video latency.
- A block survives a ustreamer restart: the blocker checks ustreamer's
  `/blocking` while a block is up and re-applies it to a new ustreamer.
- Thermal: a lone zone far above the rest of the die (a bad reading, e.g. the
  exact 85.0 °C seen on minus) is ignored.

### Streaming Device Remote Control

**Supported devices:**
- **Fire TV / Amazon** — ADB over Wi-Fi (`src/fire_tv.py`)
- **Roku** — ECP over HTTP (`src/roku.py`)
- **Google TV / Android TV** — ADB Wireless debugging (port is dynamic; users paste the `IP:PORT` printed on the TV)
- **Generic / No remote** — ad blocking still works, only skip-automation is disabled

**Common behavior:**
- Discovery (network scan) where the protocol supports it
- Persistent device config at `~/.minus_device_config.json`
- Auto-reconnect on drops
- Skip button detection via OCR
- Guided setup flow with overlay notifications

**Web UI skip** (`POST /api/blocking/skip`) is device-agnostic: the handler calls `minus.try_skip_ad()` which dispatches to whichever controller is connected. There is no Fire TV-only path.

### Autonomous Mode

**d1-guided YouTube playback** — keeps content rolling overnight so OCR/d1 keep generating training data.

- Device-agnostic: runs against any of the streaming controllers above
- Configurable schedule (start/end hours, or 24/7 mode)
- d1 screen-state classification every 2 minutes (`PLAYING` / `PAUSED` / `DIALOG` / `MENU` / `SCREENSAVER`)
- OCR screen-state pre-check before d1: explicit keyword lists for login screens, home/browse rows, ad banners (`AD_ONLY_KEYWORDS`), and a "signed-out" fallback. OCR is cheaper and more accurate on static UI chrome than d1.
- Roku-specific active-app query via ECP — more reliable than d1 for "YouTube closed" or "Roku City screensaver on top of YouTube"
- Pause detection combines dHash frame comparison with audio state:
  - Static frames + audio flowing = music stream, NOT paused (no action)
  - Static frames + no audio + pipeline healthy = truly paused (send play)
  - Static frames + audio pipeline unavailable (e.g. display disconnected) = suspicious; increments a `PERSISTENT_STATIC_LIMIT` counter. Escalates to STUCK only after ~5–7 minutes of unchanged frames, which prevents misfiring on live streams whose output path is temporarily down.
- Dismiss action sends a single `back` (previously `select + play_pause`, which could confirm unwanted buttons and toggle the player)
- Stats tracking: videos played, ads detected, ads skipped, session duration
- Settings persist at `~/.minus_autonomous_mode.json`
- Web UI controls: enable/disable, schedule time selectors, 24/7 checkbox, "start now" manual override

**Commands (all controllers):**
- Navigation: up, down, left, right, select, back, home
- Media: play, pause, fast_forward, rewind
- Volume: volume_up, volume_down, mute
- Power: power, wakeup, sleep
- Google Assistant (Google TV only): `assistant`

### Web UI

**Remote Monitoring:**
- Live MJPEG video stream
- Status display (blocking state, FPS, HDMI info, uptime)
- Detection history with timestamps
- Log viewer

**Controls:**
- Pause ad blocking (1/2/5/10 minute presets)
- Toggle preview window and debug dashboard
- Test trigger/stop blocking
- Fire TV skip button
- A/V sync reset

**Video Color Controls:**
- Real-time saturation adjustment (0.5-1.5)
- Brightness adjustment (-0.5 to 0.5)
- Contrast adjustment (0.5-1.5)
- Hue adjustment (-0.5 to 0.5)

### Health Monitoring

**Automatic Recovery:**
- HDMI signal detection and recovery
- HDMI PHY reinit via DPMS cycle on TV reconnect (works around silent PHY stalls after TV power cycles)
- Adaptive HDMI bandwidth fallback: when 4K@60Hz RGB/4:4:4 fails, we fall back to 4:2:0 (half bandwidth) automatically. See `docs/ARCHITECTURE.md` and `src/drm.py`.
- ustreamer health checks with restart
- After 3+ consecutive video pipeline failures we also kill ustreamer to force a clean MPP decoder state (fixes the "stuck after brief HDMI drop" class of bugs)
- Video pipeline watchdog
- Audio pipeline watchdog with **ALSA zombie detection**: if the GStreamer audio pipeline thread dies but the ALSA device still reports RUNNING, we detect via `/proc/asound` owner-TID check and restart. The detector understands that `owner_pid` is a thread ID, not a process ID.
- Memory monitoring with cleanup
- d1 rolling P95 latency check: if P95 of the last 10 inferences exceeds 3s, we restart the worker. If a second trigger follows quickly, we escalate to a deep restart with a longer NPU-release backoff.
- d1 degradation to OCR-only mode after consecutive hard timeouts

**Graceful Degradation:**
- OCR init: 3 retries with 2s delay, continues without OCR if all fail
- d1 model load: 3 retries with 5s delay, continues without d1 if all fail
- OCR + d1 status badges in web UI (Ready/Disabled/Failed)
- System continues running with whatever subsystems loaded

**Status Tracking:**
- FPS monitoring (logged every 60s)
- Full status logged every 5 minutes
- Startup grace period for d1 loading

## Spanish Vocabulary Practice

**Content:**
- 500+ intermediate-level words and phrases
- Common verbs, nouns, adjectives, expressions
- False friends and subjunctive triggers
- Pronunciation guides
- Example sentences in context

**Display:**
- Random vocabulary rotation every 11-15 seconds
- Purple Spanish word (IBM Plex Mono Bold)
- White translation (DejaVu Sans Bold)
- Gray pronunciation and example

## Screenshot Collection

**Training Data:**
- `screenshots/ads/` - OCR-detected ads
- `screenshots/non_ads/` - User paused (false positives). For **d1-only blocks**, saves d1-triggering frame (cached on each `is_ad=True` verdict) rather than the current frame — see *User-Feedback Cooldown* below.
- `screenshots/vlm_spastic/` - d1 uncertainty cases
- `screenshots/static/` - Static screen suppression

**User-Feedback Cooldown (d1-only blocks):**
Pausing ad-blocking during a d1-only block tells Minus d1 misclassified the frame. Response: save d1-triggering frame to `non_ads/` and put d1 inference on a **5-min cooldown** so the same content can't immediately re-trigger if the user resumes early. OCR keeps running. Only fires when `blocking_source == "vlm"` strictly — `"ocr"` and `"both"` blocks use the existing save-current-frame behaviour. Status exposed at `/api/status` as `vlm_user_paused` + `vlm_user_pause_remaining`.

**Quality Filtering (all categories):**
- dHash perceptual deduplication (hamming distance < 10 bits = ~85% similar)
- Black/blank frame rejection (mean brightness < 15)
- Solid-color frame rejection (std deviation < 10)
- Rate limiting (5s minimum between saves per category)
- Rolling dedup window (last 200 hashes per category)
- Configurable max screenshots per folder with automatic truncation

**Review System (Tinder-style):**
- Swipe-based screenshot classification in web UI
- Per-category review buttons (Ads, Non-Ads, d1 Spastic, Static)
- Swipe right = approve/classify as ad, swipe left = reclassify/not ad
- 3-card visual stack with fly-out animations
- Progress tracking (oldest unreviewed first)
- Undo support (Ctrl+Z)
- Keyboard shortcuts (arrow keys, Escape)

## Anonymous Ad-Snapshot Contribution (opt-in)

Off by default. Settings → **Help Improve Minus** turns it on, after a consent dialog. The API refuses to enable it without `{"consent": true}`. It's the TV twin of the Chrome extension's "Contribute anonymous ad snapshots" and uses the same ingest server and dataset. Full details are in [PRIVACY.md](PRIVACY.md); the code is in `src/contribute.py`.
- Only frames **blocked as ads**: up to 3 per ad, ≥ 8 s apart, dHash near-duplicates skipped, downscaled to 960 px
- Payload = the extension's schema: `key` (random per frame), `img`, `p_ad` (d1 probability or null), `verdict: "ad"`, `host: "tv"`, `w`, `h`, `engine: "minus-tv/vlm|ocr"`. No device, network, app, time, text or audio data
- 10-minute local cool-down. **Pausing blocking during that ad (or ≤ 60 s after it ends) deletes its queued frames**
- Turning it off deletes the queue (`~/.minus_contrib_queue/`). The queue is capped at 200 frames / 7 days. Uploads back off from 20 s up to 6 h when the server is unreachable and never touch detection
- Setting `contribute_snapshots` in `~/.minus_system_settings.json`; env `MINUS_INGEST_URL` / `MINUS_INGEST_KEY` / `MINUS_CONTRIB_QUEUE_DIR`
## Release Checks and Updates

Settings → **Minus Updates** (`src/updates.py`, `tools/minus_update.py`):
- **Minus code** — on a `v*` release tag: compared with the latest GitHub release; from source: `git fetch` + commits behind the branch's upstream (a branch with no upstream is info-only)
- **ustreamer** — its checkout against its upstream branch; rebuilt (`make WITH_MPP=1`) on update
- **d1 model** — `models/d1_model.json` names the local dir and pins the files by sha256 (and, once published, the Hugging Face repo/subfolder); installed files are compared by sha256 (README edits on HF aren't updates). With no `hf_repo` the check only verifies the installed copy. A new model is a manifest change: the code update brings the manifest, phase 2 of the updater (running the NEW code) downloads it
- **Update now** — detached systemd unit; fast-forward only, refuses local changes; downloads to a staging dir, verifies, swaps (old model kept as `<dir>.prev`); restarts Minus and waits up to `MINUS_UPDATE_HEALTH_S` (240 s) for the web UI to answer, the same process to stay up `MINUS_UPDATE_STABLE_S` (30 s) and — if it was loaded before — d1 to load again; otherwise rolls back code, ustreamer binary and model and restarts again. Phase 2 runs as a child of phase 1, so a new updater that can't start is rolled back by the old one. One run at a time (`flock` on `update_status.lock`); a run whose updater is gone shows as `interrupted`. Python requirement changes install with `pip --user` as the checkout owner (the service's PYTHONPATH puts that site first); they aren't reverted on rollback
- git (and the ustreamer build) run as the checkout's owner — the root service switches uid/gid for the subprocess (no PAM session), so it uses the owner's GitHub SSH key and files stay owned by them
- First check 5 min after startup (`MINUS_UPDATE_FIRST_CHECK_S`), cached 1 h (`MINUS_UPDATE_CHECK_INTERVAL_S`); never updates without the button
- `install.sh` step 13 and `tools/minus_update.py --install-model` install the model from the same manifest

## Configuration

**Command Line Options:**
```bash
--device /dev/video1      # Custom capture device
--ocr-timeout 1.5         # OCR timeout in seconds
--max-screenshots 100     # Keep N recent screenshots
--check-signal            # Just check HDMI signal and exit
--connector-id 231        # DRM connector ID
--plane-id 192            # DRM plane ID
--webui-port 80           # Web UI port
```

**Auto-Detection:**
- HDMI output (HDMI-A-1 or HDMI-A-2)
- Display resolution (4K or 1080p)
- NV12-capable DRM plane
- Audio output device

## Systemd Service

**Installation:**
```bash
sudo ./install.sh
```

**Service Features:**
- Starts on boot
- Conflicts with display managers
- Auto-restart on crash
- Journal logging
