# Video Pipeline and Overlays

The capture, encode and display path, the blocking overlay, and the screens Minus draws itself.

## Performance

| Metric | Value |
|--------|-------|
| Display (video) | **30fps** (GStreamer kmssink, MJPEG → NV12 → DRM plane) |
| Display (blocking) | **60fps** (ustreamer MPP blocking mode with FreeType) |
| Preview window | **60fps** (hardware-scaled in MPP encoder) |
| Blocking composite | **~0.5ms** per frame overhead |
| Audio mute/unmute | **INSTANT** (volume element mute property) |
| ustreamer MJPEG stream | **~60fps** (MPP hardware encoding at 4K) |
| OCR latency | **100-200ms** capture + **~180ms p50 / ~275ms p90** inference (PP-OCRv6) |
| d1 latency | **~0.8s per decision, near-constant** (320×320: vision ~320ms + decision graph ~450ms; same with OCR and ASR busy) |
| d1 model load | **~10-20s** (3 RKNN graphs, 2.7 GB, + 4 warmup inferences) |
| Snapshot capture | **~100ms** (4K JPEG fetch ~85ms + 1/4-scale DCT decode ~17ms); OCR+d1 share a 0.2s limiter, OCR reads the screen every ~0.5s |
| OCR image size | 960x540 (downscaled from 4K for speed) |
| ustreamer quality | 80% JPEG (MPP encoder) |
| Animation start | **0.3s** (fast blocking response) |
| Animation end | **0.25s** (fast unblocking) |

**FPS Tracking:**
- GStreamer identity element with pad probe counts frames
- FPS logged every 60 seconds via health monitor
- Warning logged if FPS drops below 25

## The ustreamer fork

We use a patched version of ustreamer from `garagehq/ustreamer` that adds:
- **NV12/NV16/NV24 format support** for RK3588 HDMI-RX devices
- **MPP hardware JPEG encoding** using RK3588 VPU (~60fps at 4K!)
- **Blocking mode system** with FreeType TrueType rendering for ad blocking overlays
- **Extended timeouts** for RK3588 HDMI-RX driver compatibility
- **Multi-worker MPP support** (4 parallel encoders optimal)
- **Cache sync fix** for DMA-related visual artifacts
- **Thread-safe FreeType** mutex for multi-worker encoding

**Why patched ustreamer?**
The stock PiKVM ustreamer doesn't support NV12 format or RK3588 hardware encoding.
Our fork adds NV12→JPEG encoding via Rockchip MPP (Media Process Platform) that
achieves ~60fps on 4K input with minimal CPU usage.

**Dynamic Format Detection:**
Minus automatically probes the V4L2 device to detect its current format and resolution. Supported formats:
- **NV12** - RK3588 HDMI-RX native (uses MPP hardware encoder directly)
- **NV24** - Some devices like Roku (converted to NV12 for MPP, ~60fps)
- **BGR24/BGR3** - Google TV and similar devices (converted to NV12 for MPP, ~42fps at 4K)
- **YUYV/UYVY** - Webcam-style devices
- **MJPEG** - Pre-compressed JPEG sources

Format conversions (NV24→NV12, BGR24→NV12) are done in software in the MPP encoder before hardware JPEG encoding.

**Performance comparison (4K HDMI input):**

| Mode | ustreamer FPS | CPU Usage | Notes |
|------|---------------|-----------|-------|
| CPU encoding | ~4 fps | ~100% | CPU can't keep up with 4K JPEG encoding |
| MPP hardware | **~60 fps** | **~5%** | `--encoder=mpp-jpeg` (default) |

**ustreamer command (used by Minus):**
```bash
/home/radxa/ustreamer-patched \
  --device=/dev/video0 \
  --format=NV12 \
  --resolution=3840x2160 \
  --persistent \
  --port=9090 \
  --host=0.0.0.0 \
  --encoder=mpp-jpeg \
  --encode-scale=passthrough \
  --quality=80 \
  --workers=4 \
  --buffers=5
```

**Installation:**
```bash
# Clone and build with MPP support
git clone https://github.com/garagehq/ustreamer.git /home/radxa/ustreamer-garagehq
cd /home/radxa/ustreamer-garagehq
make WITH_MPP=1
cp ustreamer /home/radxa/ustreamer-patched

# Minus uses /home/radxa/ustreamer-patched automatically
```

**Key changes in garagehq/ustreamer:**
- `src/ustreamer/encoders/mpp/encoder.c` - MPP hardware JPEG encoder with cache sync, blocking composite, NV24→NV12 and BGR24→NV12 format conversion
- `src/libs/capture.c` - NV12/NV16/NV24/BGR24 format support, extended timeouts
- `src/libs/blocking.c` - FreeType text rendering, NV12 compositing, thread-safe mutex
- `src/ustreamer/http/server.c` - Blocking API endpoints (`/blocking`, `/blocking/set`, `/blocking/background`)
- `src/ustreamer/encoder.c` - MPP encoder integration, multi-worker support
- `src/ustreamer/options.c` - `--encoder=mpp-jpeg` CLI option

## Blocking Overlay

When ads are detected, the screen shows a full blocking overlay **rendered at 60fps via ustreamer's native MPP blocking mode**:
- **Pixelated Background**: Blurred/pixelated version of the screen from ~6 seconds before the ad
- **Header** (debug only): `[ BLOCKING // OCR ]`, `[ BLOCKING // d1 ]`, `[ BLOCKING // OCR+d1 ]`, plus `+ASR` once ASR confirms (`OCR+ASR`, `d1+ASR`, `OCR+d1+ASR`). The per-frame `OCR #N ... [BLOCKING ...]` log tag uses the same parts.
- **Spanish vocabulary**: Random intermediate-level word with translation
- **Example sentence**: Shows the word in context
- **Rotation**: New vocabulary every 11-15 seconds
- **Ad Preview Window**: Live preview of the blocked ad in bottom-right corner (60fps!)
- **Debug stats** (debug only): bottom-left dashboard with uptime, blocks, time saved, ad countdown bar, audio level
- **OCR trigger snippet** (debug only): top-right `(Ad) 0:30 left` style — the OCR text that fired the block, with the matched keyword wrapped in parens. Empty for d1-only blocks. Capped at 50 chars.

**Multi-color Text Per Line:**
- **Purple** - Spanish word (IBM Plex Mono Bold font)
- **White** - Header and translation (DejaVu Sans Bold font)
- **Gray** - Pronunciation and example sentence (DejaVu Sans Bold font)

**Font Configuration:**
- `FONT_PATH_VOCAB_PRIMARY` = DejaVu Sans Bold (vocabulary text, centered)
- `FONT_PATH_WORD_PRIMARY` = IBM Plex Mono Bold (Spanish word, purple)
- `FONT_PATH_STATS_PRIMARY` = IBM Plex Mono Regular (debug stats, monospace)

**Rendering Pipeline:**
All overlay rendering is done inside ustreamer's MPP encoder, NOT GStreamer:
1. `ad_blocker.py` captures pre-ad frame and creates pixelated NV12 background
2. Background uploaded via `POST /blocking/background` (async, non-blocking)
3. Text and preview configured via `GET /blocking/set`
4. FreeType renders TrueType fonts directly to NV12 planes at encoder resolution
5. Composite runs at 60fps with ~0.5ms overhead per frame

**Pixelated Background:**
Instead of a plain black background, the blocking overlay shows a heavily pixelated (20x downscale) and darkened (60% brightness) version of what was on screen before the ad appeared. This provides visual context while clearly indicating blocking is active.

Implementation (`src/ad_blocker.py`):
- Rolling 6-second snapshot buffer (3 frames at 2-second intervals)
- Uses oldest frame when blocking starts (ensures pre-ad content)
- OpenCV pixelation: downscale by 20x, upscale with INTER_NEAREST
- Converted to NV12 and uploaded via `/blocking/background` POST API
- Upload runs in background thread for non-blocking operation

**Preview Window:**
Unlike the old GStreamer approach (limited to ~4fps), the ustreamer blocking mode provides:
- Full 60fps live preview of the blocked ad
- Hardware-accelerated scaling in the MPP encoder
- Automatic resolution handling (works at 1080p, 2K, 4K)

**Web UI Toggles:** *Ad Preview Window* (default on) and *Debug* (default **off**) in Settings. *Debug* is the box-wide technical-detail switch (persisted as `debug_overlay` in `~/.minus_system_settings.json`); see *Debug off: plain wording for testers* in [ENGINEERING_NOTES.md](ENGINEERING_NOTES.md).

**Frame cadence:** `GET /cadence?frames=N` returns `{"frames": [[capture_time, difference], ...], "cost_ms": ...}` for the last captures (up to 160), in capture order. `difference` is the mean change in grey levels from the capture before, measured before the blocking composite or any overlay. See [DETECTION.md](DETECTION.md).

**Recursion safety for the OCR snippet:** OCR consumes `/snapshot/raw` (`src/capture.py:134`), which the patched ustreamer serves from `us_blocking_store_raw_frame()` *before* the blocking composite is applied. The new top-right text — and every other element on the blocking overlay — is therefore invisible to OCR, so the displayed `(Ad) 0:30 left` cannot loop back into detection. Don't break this: if you ever route OCR through `/snapshot` (the composited path), all of these debug texts will become self-triggering.

## Blocking mode architecture

**NEVER REVERT TO GSTREAMER TEXTOVERLAY FOR BLOCKING OVERLAYS.**

The blocking overlay system uses ustreamer's native MPP blocking mode (`/blocking/*` API), NOT GStreamer's input-selector or textoverlay. This is a one-way migration - we only move forward.

**Current Architecture:**
- Simple GStreamer pipeline with `queue max-size-buffers=3 leaky=downstream` for smooth video
- All blocking compositing (background, preview, text) done in ustreamer's MPP encoder at 60fps
- Control via HTTP API: `/blocking/set`, `/blocking/background`
- FreeType TrueType font rendering:
  - **IBM Plex Mono Bold** for Spanish word (purple, centered)
  - **DejaVu Sans Bold** for vocabulary text (white/gray, centered)
  - **IBM Plex Mono Regular** for stats dashboard (bottom-left, monospace)
- Per-line multi-color text matching web UI aesthetic (see AESTHETICS.md)
- Thread-safe with mutex protection for 4 parallel MPP encoder workers

**Resolution Flexibility:**
The blocking system automatically handles resolution mismatches:
- API calls may specify 4K dimensions (3840x2160)
- With `--encode-scale passthrough`, encoder uses source resolution directly
- Preview dimensions are scaled proportionally to fit
- Positions are clamped to valid ranges
- All coordinates aligned to even values for NV12

**Thread Safety:**
FreeType is NOT thread-safe. With 4 parallel MPP encoder workers, a `pthread_mutex_t _ft_mutex` serializes all FreeType calls in the composite function to prevent crashes. Without this, concurrent FT_Set_Pixel_Sizes/FT_Load_Glyph calls corrupt FreeType's internal state.

**Why NOT GStreamer textoverlay:**
- Caused pipeline stalls every ~12 seconds
- NV12 format incompatibility issues
- 4K→1080p resolution mismatch problems
- gdkpixbufoverlay limited to ~4fps for preview updates
- Complex input-selector switching logic

**Key files:**
- `ustreamer-garagehq/src/libs/blocking.c` - NV12 compositing with FreeType, mutex protection
- `ustreamer-garagehq/src/libs/blocking.h` - Blocking mode API
- `src/ad_blocker.py` - Python client using blocking API

## ustreamer Overlay and Blocking API

**Notification Overlay** (for Fire TV setup messages, etc.):
- `GET /overlay` - Get current overlay configuration
- `GET /overlay/set?params` - Set overlay configuration

| Parameter | Description |
|-----------|-------------|
| `text` | Text to display (URL-encoded, supports newlines) |
| `enabled` | `true` or `1` to enable overlay |
| `position` | 0=top-left, 1=top-right, 2=bottom-left, 3=bottom-right, 4=center |
| `scale` | Text scale factor (1-10) |
| `color_y`, `color_u`, `color_v` | Text color in YUV |
| `bg_enabled` | Enable background box |
| `bg_alpha` | Background transparency (0-255) |
| `clear` | Clear overlay |

**Example:**
```bash
curl "http://localhost:9090/overlay/set?text=LIVE&position=1&scale=3&enabled=true"
curl "http://localhost:9090/overlay/set?clear=true"
```

**Blocking Mode** (for ad blocking overlays):

**Blocking Mode Endpoints:**
- `GET /blocking` - Get current config (enabled, preview, colors, etc.)
- `GET /blocking/set?enabled=true&text_vocab=...&text_ocr=...&preview_enabled=true&preview_grayscale=true&word_y=140&word_u=175&word_v=145` - Configure. Includes `preview_grayscale` to desaturate the corner preview, `word_y/word_u/word_v` for cycling the Spanish word color per rotation, and `text_ocr` for the top-right OCR-trigger snippet (renders in IBM Plex Mono Regular at the same scale as `text_stats`; empty string clears it).
- `POST /blocking/background` - Upload pixelated NV12 background (width*height*1.5 bytes)

**Multi-color text auto-detection:** Lines starting with `[` → white (header), `(` → gray (pronunciation), `=` → white (translation), `"` → gray (example), other → purple (Spanish word)

## Overlay Priority System

The overlay system includes a priority mechanism to handle multiple overlays gracefully:

**Persistent Overlays:**
- Setup instructions (Roku Limited Mode, Fire TV ADB Enable) are "persistent"
- Registered with duration > 60 seconds
- Have a background monitor thread that checks every 5 seconds
- Auto-restore if overwritten by short notifications (d1 status, etc.)

**Short Overlays:**
- Status notifications (d1 Ready, Connected, etc.) are short-lived (5-10s)
- Can temporarily interrupt persistent overlays
- After they expire, the persistent overlay is automatically restored

**State Changes:**
- Successful device connection calls `_clear_persistent()` to dismiss setup instructions
- This prevents stale setup overlays from reappearing after connection

**Implementation:**
- Module-level singleton state in `src/overlay.py` (`_overlay_state` dict)
- Monitor thread spawned by `_set_persistent()` polls ustreamer overlay API
- Compares current overlay text to expected text, restores if different

## Boot Splash, INITIALIZING and NO SIGNAL Screens

What the TV shows before there is a picture, in the web UI's look (black,
faint matrix-green grid, scanlines, vignette; VT323 + IBM Plex Mono, both SIL
OFL and bundled in `assets/fonts/`; the white-to-red MINUS logo with a
blinking green block cursor). Art: `tools/render_screens.py` ->
`assets/screens/minus/` (PNGs + `layout.json`); re-run it after a design
change and commit the output. `MINUS_SCREEN_THEME` (default `minus`) picks
another theme directory (`plymouth/<theme>/` + `assets/screens/<theme>/`).

- **Boot splash** (Plymouth script theme `plymouth/minus/minus.script`,
  installed by `tools/install_boot_screen.sh` from install.sh; rebuilds the
  initramfs, keeps `/boot/initrd.img-*.bak-bootscreen`):
  - MINUS logo with the blinking cursor and a ~120 ms glitch every 4-6 s
    (three pre-rendered glitch frames).
  - A 40-segment green bar `[▮▮▮░░░] 62%` filled by Plymouth's boot progress,
    which it learns from the previous boot (`/var/lib/plymouth/boot-duration`),
    capped at 99% until Minus takes over.
  - A dim `> starting <unit>` line from systemd's status updates, in IBM Plex
    Mono. Debian's plymouth hook only copies DejaVu into the initramfs, so
    the installer adds `/etc/initramfs-tools/hooks/minus-plymouth-fonts`.
  - The script's numbers repeat `layout.json` (Plymouth script can't read
    JSON); `tests/test_boot_screen.py` checks they match. State written in
    a script function must be `global.x` (a plain assignment is local).
- **Hand-off.** plymouth-quit and plymouth-quit-wait are no-ops (both run
  before multi-user.target, which Minus starts after), so the splash stays
  until Minus is about to draw (~26 s) instead of the TV going black from
  ~9 s. `boot_screen.release_plymouth()` (first thing in start(),
  start_no_signal_mode() and start_loading_mode(): Plymouth holds DRM master)
  sends status `minus-finish` (bar runs to 100% in ~0.5 s, `> ready`), then
  `plymouth quit --retain-splash`. A 3-minute timer quits it if Minus never
  does. `plymouth.ignore-serial-consoles` is added to the kernel cmdline: with
  ttyFIQ0 the last console (silent boot) Plymouth prints text on the serial
  port and draws nothing on HDMI (found on kingblocker9000).
- **INITIALIZING** (`start_loading_mode`, while Minus starts with an input):
  logo, INITIALIZING with the blinking cursor, and live status lines
  `[ OK ] HDMI input  3840x2160 @ 30  NV12`, ustreamer, audio, OCR, d1, ASR
  from `Minus._boot_status_lines()` (states ok / wait `..` / off / fail).
  5 fps; lines are redrawn only when they change.
- **NO SIGNAL**: the NO SIGNAL block (red glow, `> waiting for HDMI input` +
  cursor, a hint line) bounces DVD-style (120/80 px/s), which also keeps it
  from burning into an OLED; a faint CRT roll bar sweeps down every 8 s; a
  corner hit shows a 1 s glitch (logged "NO SIGNAL hit a corner"). 20 fps.
- **Rendering**: frames are built straight in NV12 (BT.601 limited, what the
  kmssink plane expects) with numpy 8-bit fixed-point blending, only the moved
  regions are redrawn, and pushed to an `appsrc name=screen_src`. On minus:
  NO SIGNAL 4.2 ms/frame (~8% of one core at 20 fps), INITIALIZING 0.7 ms.
  They go straight to kmssink, never through ustreamer, so OCR can't read them.
- **Fallback**: missing art or libraries (or `MINUS_BOOT_SCREEN=0`) -> the old
  `[ NO SIGNAL ]` / `[ INITIALIZING ]` textoverlay screens.

## Color Correction

Color correction is done via GStreamer's `videobalance` element in the pipeline.

**Why not ustreamer/V4L2?**
The HDMI-RX device doesn't support V4L2 image controls (saturation, contrast, brightness).
Only read-only controls are available: `audio_sampling_rate`, `audio_present`, `power_present`.

**Default settings (in `src/ad_blocker.py`):**
```
videobalance saturation=1.25 brightness=0.0 contrast=1.0 hue=0.0
```

**Web UI Controls:**
Color settings can be adjusted in real-time via the Settings tab in the web UI:
- **Saturation**: 0.5-1.5 slider (default 1.25, higher = more vivid)
- **Brightness**: -0.5 to 0.5 slider (default 0.0)
- **Contrast**: 0.5-1.5 slider (default 1.0)
- **Hue**: -0.5 to 0.5 slider (default 0.0)

**API Endpoints:**
```bash
# Get current color settings
curl http://localhost/api/video/color

# Set color settings (any combination)
curl -X POST -H "Content-Type: application/json" \
  -d '{"saturation": 1.3, "brightness": 0.1}' \
  http://localhost/api/video/color
```

**GStreamer ranges (for advanced use):**
- `saturation`: 0.0-2.0 (default 1.0)
- `contrast`: 0.0-2.0 (default 1.0)
- `brightness`: -1.0 to 1.0 (default 0.0)
- `hue`: -1.0 to 1.0 (default 0.0)
