# Minus - Development Notes

Minus is an HDMI passthrough box (Radxa ROCK 5B+, RK3588) that detects ads and covers and mutes them until the show comes back. Everything runs on the board's 3-core NPU:

- **OCR** (PaddleOCR PP-OCRv6, core 0, ~180 ms): reads ad UI text ("Skip in 5", "Ad 1 of 2"). Starts and stops most blocks.
- **ASR** (SenseVoice-small, core 1): hears ad language; confirms blocks and vetoes unsure d1-alone blocks.
- **d1** (model Minus v0.3, core 2, ~0.8 s per decision): answers "is this an ad?" and the autonomous-mode screen state.

During a block the TV shows a Spanish vocabulary card, a fact or a photo instead of the ad.

## Where things are documented

| Document | What's in it |
|---|---|
| [README.md](README.md) | What Minus is, getting started |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components, data flow, threads, health monitoring and recovery |
| [docs/DETECTION.md](docs/DETECTION.md) | The rules that start and stop a block, the d1 model, training data |
| [docs/ASR.md](docs/ASR.md) | The audio signal |
| [docs/VIDEO_PIPELINE.md](docs/VIDEO_PIPELINE.md) | The ustreamer fork, blocking overlay and its API, boot / NO SIGNAL screens, colour |
| [docs/AUDIO.md](docs/AUDIO.md) | Audio passthrough |
| [docs/AUTONOMOUS_MODE.md](docs/AUTONOMOUS_MODE.md) | Unattended YouTube playback for data collection |
| [docs/DEVICES.md](docs/DEVICES.md) | Roku / Fire TV / Google TV control, Wi-Fi setup hotspot |
| [docs/API.md](docs/API.md) | Web UI REST API |
| [docs/FEATURES.md](docs/FEATURES.md) | Feature list |
| [docs/HARDWARE.md](docs/HARDWARE.md), [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | Parts, OS, install, environment variables, troubleshooting |
| [docs/TESTING.md](docs/TESTING.md) | Test suites, the on-box end-to-end run, the latency harness |
| [docs/ENGINEERING_NOTES.md](docs/ENGINEERING_NOTES.md) | **Past bugs and tuning decisions. Read the relevant section before changing a threshold or a recovery path.** |
| [docs/STATUS_LEDS.md](docs/STATUS_LEDS.md), [docs/IR_TRANSMITTER.md](docs/IR_TRANSMITTER.md), [docs/IR_RECEIVER.md](docs/IR_RECEIVER.md) | Status strip, IR blaster, IR receiver notes |
| [hdcp/README.md](hdcp/README.md) | HDCP 1.4 on the HDMI input |
| [docs/PRIVACY.md](docs/PRIVACY.md), [docs/RELEASING.md](docs/RELEASING.md), [docs/AESTHETICS.md](docs/AESTHETICS.md) | Privacy, releases, visual design |

## Architecture in one picture

```
HDMI-RX /dev/video0 ──▶ ustreamer (MPP JPEG, :9090) ──▶ GStreamer (mppjpegdec ▶ kmssink) ──▶ TV
                              │  /snapshot/raw
                              ├──▶ OCR worker (NPU 0) ─┐
                              ├──▶ d1 worker  (NPU 2) ─┼──▶ decision engine (minus.py)
HDMI-RX audio ──▶ ASR (NPU 1) ────────────────────────┘          │
              └──▶ audio passthrough (mute during a block)        ▼
                                              ustreamer /blocking/* draws the overlay
```

- OCR, d1 and ASR each run in their own process with a hard timeout and are restarted when they hang.
- The blocking overlay (background, text, live preview) is composited inside ustreamer's encoder at 60 fps.
- No X11: the display is DRM/KMS; the output, resolution, plane and audio device are auto-detected.
- The service runs as root (`minus.service`); its settings are under `/root/` on a box (`~/.minus_*.json`).

## Running and testing

```bash
python3 minus.py                         # run directly (see docs/DEPLOYMENT.md for options)
sudo systemctl restart minus             # the service
journalctl -u minus -f                   # logs (also /tmp/minus.log)

python3 tests/test_modules.py            # unit tests; each tests/test_*.py also runs alone
tests/run_box_e2e.sh                     # on a box: the regression run before merging
tests/run_box_e2e.sh --all               # + live UI tests and a source sleep/wake cycle
```

Run `tests/run_box_e2e.sh` on a box before merging anything that touches detection, recovery or the web UI. See [docs/TESTING.md](docs/TESTING.md).

## Working rules

**Find the root cause.** No band-aids that hide a symptom (limiting restart attempts instead of finding why it restarts). Trace it with logs, `/proc`, the API and system state.

**Test before pushing.** Restart the service, watch for the original symptom for at least 60 seconds, and check the logs for the error pattern. One change at a time.

**Git.** No "Co-Authored-By" or "Generated with" lines, no AI attribution. No `v2`/`v3` files; update the existing file.

**Docs.** A fix worth remembering gets a short entry in [docs/ENGINEERING_NOTES.md](docs/ENGINEERING_NOTES.md) (symptom, cause, fix, test), not in this file. Reference material goes in the matching doc above.

## Things that will bite you

Each of these has a story in [docs/ENGINEERING_NOTES.md](docs/ENGINEERING_NOTES.md).

- **Blocking overlays are drawn by ustreamer (`/blocking/*`), never by GStreamer `textoverlay`.** One-way migration.
- **OCR must read `/snapshot/raw`** (before the blocking composite), or the overlay's own text triggers detection. Text on the *notification* overlay is visible to OCR and must be in `AD_EXCLUSIONS`.
- **Keyword matching lives only in `PaddleOCR.check_ad_keywords`** (`src/ocr.py`). Don't add a copy.
- **`blocking_source` is `ocr` / `d1` / `both` / `cadence`** and drives the stop logic. ASR confirmation is a separate flag (`blocking_asr_confirmed`).
- **Autonomous mode: any action that interrupts playback must check audio first**, then player-overlay markers. A d1 screen verdict alone is not enough. Use `_blocking_active()` to ask whether a block is on.
- **Don't hold the GIL in the main process** (tracemalloc, `gc.get_objects()`, long loops): TV audio garbles.
- **After `bus.add_signal_watch()` call `gst_bus.drop_unconsumed_messages(bus)`**, and remove the watch before dropping a failed pipeline.
- **Kill ustreamer with `ustreamer_proc.kill_ustreamer(port)`**, not `pkill`.
- **All kmssinks need `driver-name=rockchip` and `skip-vsync=true`.**
- **Leave `_sync_reset_enabled` off** in `src/audio.py`.
- **Time waits with the monotonic clock.** Tests must not replace `time.time`/`sleep` at import (`tests/conftest.py` rejects it).
- **Old names still in use on boxes:** `vlm_ready` in `/api/status`, saved `vlm_*` settings, `MINUS_*VLM*` env vars. Keep them working.
- **Hidden-by-default UI goes behind `class="debug-only"`.**
- **Shown names differ from code names:** OCR is *Text*, ASR is *Sound*, d1 is *Vision* in the web UI and the TV block header (`detectorName()` in `index.html`). Code, API and logs keep `ocr` / `asr` / `d1`.
- **Colours come from the `--st-*` state variables** in `style.css`, shared with the LED strip's meanings. The web UI is light by default; the TV screens stay dark.
- **Status LEDs: never raise `BRIGHTNESS` (0.10)**, and only one program may write to SPI.
- **Never run live Wi-Fi/AP tests on a box.** They cut remote access.

## Key files

| File | Purpose |
|------|---------|
| `minus.py` | Main entry point - orchestrates everything |
| `minus.spec` | PyInstaller spec for building executable |
| `src/ad_blocker.py` | GStreamer video pipeline, blocking API client |
| `src/audio.py` | GStreamer audio passthrough with mute control |
| `src/ocr.py` | PaddleOCR on RKNN NPU, keyword detection |
| `src/ocr_worker.py` | Process-based OCR with hard timeout, warmup, and keepalive |
| `src/d1_decider.py` | d1 on RK3588 NPU core 2 (`D1Manager`) — `detect_ad` (P(yes) over yes/no) + `query_image` (top screen class); numpy preprocessing matching d1's; `model_present()` |
| `src/decider_worker.py` | Process-based d1 (`DeciderProcess`) with hard timeout, warmup, and keepalive |
| `src/autonomous_mode.py` | Autonomous mode - d1-guided YouTube playback |
| `src/health.py` | Unified health monitor for all subsystems |
| `src/webui.py` | Flask web UI for remote monitoring/control |
| `src/fire_tv.py` | Fire TV ADB remote control for ad skipping |
| `src/roku.py` | Roku ECP remote control |
| `src/ir_transmitter.py` | NEC IR transmitter over PWM3 (REI 8K HDMI switch). Thread-safe, 1.5 s cooldown |
| `src/status_leds.py` | Raw WS2812B SPI driver. 8 LEDs, 10% brightness cap, Adafruit-canonical 8-bit-per-WS-bit encoding at 6.4 MHz |
| `src/status_led_controller.py` | State machine + animation thread on top of `status_leds.py`. States: off/initializing/idle/blocking/paused/no_signal/autonomous/wifi_setup/updating/error; cross-fades; one-shot `identify` effect |
| `src/device_config.py` | Streaming device type configuration and persistence |
| `src/fire_tv_setup.py` | Fire TV auto-setup flow with overlay notifications |
| `src/wifi_manager.py` | WiFi captive portal and AP mode management |
| `src/overlay.py` | Notification overlay via ustreamer API |
| `src/vocabulary.py` | Spanish vocabulary: `SPANISH_VOCABULARY`, 1491 entries of `(spanish, pronunciation, english, (examples...))`, examples ≤48 chars and Latin-1 (the overlay draws one byte per glyph). `vocab_picker` shows every entry once before repeating. |
| `src/cadence.py` | Frame cadence: film rate inside live content is an ad break. Polls ustreamer's `/cadence`; starts (`blocking_source` = `cadence`) and holds blocks |
| `src/console.py` | Console blanking/restore functions |
| `src/drm.py` | DRM output probing, adaptive bandwidth fallback |
| `src/v4l2.py` | V4L2 device probing (format, resolution) |
| `src/config.py` | MinusConfig dataclass |
| `src/capture.py` | UstreamerCapture class for snapshot capture |
| `src/screenshots.py` | ScreenshotManager with dHash dedup + blank rejection |
| `src/contribute.py` | **Opt-in, default-off** anonymous ad-snapshot contribution (same ingest server + dataset as the Chrome extension). Frames from blocked ads only, 10-min local cool-down, a user pause retracts that ad's frames, opt-out deletes the queue. See docs/PRIVACY.md |
| `src/updates.py` | Release checks (Settings → Minus Updates): code vs GitHub release / upstream branch, ustreamer, d1 model vs the checksums pinned in `models/d1_model.json` (vs Hugging Face once it names a repo) |
| `tools/minus_update.py` | The updater behind "Update now" and `install.sh` step 5 (`--install-model`): two phases (new code handles the model), restart, rollback |
| `src/boot_screen.py` | Boot splash hand-off (`release_plymouth`) and the animated INITIALIZING / bouncing NO SIGNAL screens (NV12 frames built with numpy, pushed to an appsrc) |
| `tools/render_screens.py` | Renders the screen art (`assets/screens/minus/`, layout.json) from the bundled fonts (`assets/fonts/`) |
| `tools/install_boot_screen.sh` | Installs the Plymouth boot splash (`plymouth/minus/`), rebuilds the initramfs; run by install.sh |
| `src/skip_detection.py` | Skip button detection (regex patterns) |
| `ir_transmit.py` | Standalone CLI for the IR transmitter (`sudo python3 ir_transmit.py <button>`) |
| `tools/ad_block_monitor.py` | Log-driven ad-block health monitor (recovery latency, weak-FP / overlong / query-error triage); run periodically/by a recurring agent |
| `src/templates/index.html` | Web UI single-page app |
| `src/static/style.css` | Web UI dark theme styles |
| `models/paddleocr/` | PaddleOCR RKNN det/rec models + dictionaries for PP-OCRv6 (default) and PP-OCRv3 (rollback), shipped in-repo (see its README) |
| `install.sh` | Fresh-image installer: overlays, apt + pip packages, ustreamer build, models, boot (fsck.repair, boot splash, tty2 shell, no sleep), service, journald caps |
| `uninstall.sh` | Remove systemd service |
| `stop.sh` | Graceful shutdown script |
| `minus.service` | systemd service file |
