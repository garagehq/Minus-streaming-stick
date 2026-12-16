# Minus

[Video Demo](https://www.instagram.com/p/Db94HswNjMW/)

[Slides From HOPE Talk](https://bit.ly/4hv295g)

[Model: Minus v0.3 on Hugging Face](https://huggingface.co/garagehq/Minus-v0.3)
 

Minus is an open-source HDMI box that sits between your streaming device and your TV. It watches the video feed, detects ads with ML models running locally on its own NPU (the RK3588's, no add-on card), then mutes and covers them until your show comes back. Instead of the ad you get something useful, like a Spanish vocabulary card.

Nothing leaves your living room. There is no cloud service, no subscription, and no account. The OCR, the d1 decision model ([Minus v0.3](https://huggingface.co/garagehq/Minus-v0.3), which `install.sh` downloads for you), and the speech recognition all run on the device. The one exception is something you have to switch on yourself: you can choose to share anonymous snapshots of blocked ads to help train the next model. It's off by default; see [docs/PRIVACY.md](docs/PRIVACY.md).

![Minus blocking an ad and showing a Spanish vocabulary card instead](docs/images/blocking-overlay.jpg)

*An ad break as seen through Minus. The ad is muted and covered by a vocabulary card, with a small greyscale preview in the corner so you can tell when it's over.*

## How it works

Minus is a 4K@60fps HDMI passthrough. Your Roku, Fire TV, or Google TV plugs into Minus, and Minus plugs into your TV. Three detectors watch the stream and vote on whether an ad is playing:

```
┌──────────────┐     ┌────────────────────┐     ┌─────────────────────┐
│   HDMI IN    │────▶│     ustreamer      │────▶│  HDMI OUT to TV     │
│ (Roku, etc.) │     │ (MPP hw encoding)  │     │  (DRM/KMS, 60fps)   │
└──────────────┘     └────────┬───────────┘     └─────────────────────┘
                              │ snapshots + audio
              ┌───────────────┼────────────────┐
              ▼               ▼                ▼
     ┌────────────────┐ ┌──────────────┐ ┌──────────────┐
     │  PaddleOCR     │ │  d1-omni     │ │  SenseVoice  │
     │  NPU core 0    │ │  NPU core 2  │ │  NPU core 1  │
     │  reads ad UI   │ │  sees the ad │ │  hears ad    │
     │  text ~200ms   │ │  ~0.8s       │ │  language    │
     └────────────────┘ └──────────────┘ └──────────────┘
              └───────────────┼────────────────┘
                              ▼
                    blocking decision engine
              (mute + overlay, typically < 2s to react)
```

- OCR (PaddleOCR PP-OCRv6 on the RK3588's NPU, ~200ms a frame) reads on-screen ad UI like "Skip in 5", "Ad 2 of 3", and countdown timers, including the character misreads OCR makes on real TVs. When an ad shows its own countdown, Minus reads the number and counts it down in real time, so it knows the ad is still running even while OCR briefly loses the text. That clock only ever helps hold a block that the detectors already started. On its own it never starts one.
- d1 (the model is Minus v0.3: Liquid's d1-omni-600M decision model fine-tuned for this exact job), looks at the raw frame and answers "is this an advertisement?" in about 0.8s on the RK3588's own NPU (core 2). It needs no text on screen to work, and no add-on accelerator card.
- ASR (SenseVoice-small on the RK3588's NPU, Moonshine on the CPU as a fallback) transcribes the audio. Ad language confirms a block; show dialog with no ad language holds back a block that only an unsure d1 wanted.

When the votes say "ad", audio mutes immediately and the screen switches to an overlay rendered at 60fps inside the hardware JPEG encoder (no desktop stack, no X11). When the ad ends the show comes back after a few seconds, about 5 in practice. Minus waits for several clean frames and a short floor before it lets go, because OCR routinely loses an ad's text for a few seconds mid-ad, and releasing on the first gap would flash the ad back on screen.

## The model

The decision model is **Minus v0.3** ([garagehq/Minus-v0.3](https://huggingface.co/garagehq/Minus-v0.3); "d1" in the code and logs, *Vision* in the web UI): [LiquidAI's d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M) fine-tuned on frames captured from real TV streams (the same data as the earlier minus-v0.2 vision-language model, plus 11k frames from the box's November footage). d1 is a decision model, not a chat model: it reads the frame and the question in one forward pass and scores the answers directly, with no tokens generated, so latency is constant. It answers two questions:

- "Is this TV frame an advertisement?" (yes / no), for blocking.
- "What state is this TV screen in?" (playing / paused / dialog / menu / screensaver), for autonomous mode.

It runs as fp16 RKNN graphs on the RK3588's NPU core 2, next to OCR (core 0) and ASR (core 1), on frames squashed to 320×320. Running all three at once costs d1 nothing measurable.

| Metric | Minus v0.3 (d1, 320×320, RK3588 NPU) | Minus v0.2 (previous, Axera card) |
|---|---|---|
| Accuracy (800-image holdout) | **98.6%** | 99.1% |
| Screen-state check (autonomous mode, 193 frames) | **93.8%** | 95.9% |
| November test set (3,185 frames) | **99.65%** agreement | (the reference labels) |
| Latency per decision | **~0.8s** (vision 0.32s + decision 0.45s) | ~0.37s |
| Hardware | the board's own NPU | Radxa AX-M1 M.2 card |

Minus v0.3 is within half a point of Minus v0.2 and needs no extra hardware. In the full pipeline the gap closes further: on the November test frames where d1 and v0.2 disagreed, OCR caught every ad d1 missed (small "Ad" badges). Same yes/no as the PyTorch model on 40/40 frames after conversion to the NPU. Other input sizes trade speed for accuracy: 256×256 runs in 0.55s at 98.4%, 512×512 in 2.7s at 98.9%.

### What ships where

The two models are distributed differently, which trips people up when setting up a new board:

| Model | Runs on | Where it comes from |
|---|---|---|
| PaddleOCR PP-OCRv6 detection + recognition (default), plus PP-OCRv3 as a rollback | RK3588 NPU | **In this repository**, [`models/paddleocr/`](models/paddleocr/). ~17 MB for both generations, nothing to download. |
| Minus v0.3 (d1: d1-omni-600M fine-tune) | RK3588 NPU core 2 | Three RKNN graphs (~2.7 GB) in `/home/radxa/d1_models/minus-v0.3/`. Which model, where, and the files' checksums are set in [`models/d1_model.json`](models/d1_model.json). Downloaded from [garagehq/Minus-v0.3](https://huggingface.co/garagehq/Minus-v0.3) (`rknn/`) by `install.sh` and Settings → Minus Updates, verified by checksum. |

OCR needs three files per generation, all present in the repo: a detection model that finds text regions, a recognition model that reads each region, and the character dictionary the output is decoded through. Each generation has its own dictionary, and the two are not interchangeable. `MINUS_OCR_MODEL_VERSION` picks one: `v6` (the default) or `v3`. The loader keeps each model paired with its own dictionary and thresholds, so they can't be mixed up. v6 was chosen on latency: 183ms p50 and 274ms p90 in production, and a tighter tail that keeps text-heavy ad frames under the hard timeout. A rotated-text classifier is also included, but Minus doesn't load it, since TV overlay text is never upside down. [`models/paddleocr/README.md`](models/paddleocr/README.md) has the details and checksums.

## Features

- Real-time ad blocking via OCR + d1 + ASR triangulation. The decision engine handles the ugly cases: flicker between ads, paused screens that look like ads, black transition frames, frozen streams.
- Reads an ad's own countdown ("Skip in 12", "Ad 0:15") and counts it down to know how much of the ad is left. It's an extra signal on top of the detectors, never a trigger by itself. It lets go if the countdown freezes or the audio goes silent, which is what a paused video looks like.
- Ads get replaced, not just blacked out. Choose Spanish vocabulary cards (750+ entries), trivia facts, or a photo screensaver of your own pictures.
- 4K@60fps passthrough with a zero-copy VPU/RGA pipeline in a [patched ustreamer](https://github.com/garagehq/ustreamer), around 5% CPU.
- Audio mutes the instant a block starts, with watchdogs that recover the pipeline if anything wedges, including re-initialising the HDMI output when the TV comes back so sound isn't left silent.
- Thermal-adaptive: if the SoC holds at 83 °C, Minus caps the display at a steady 30fps and makes blocking stickier until it cools below 75 °C, rather than letting the frame rate collapse under throttling.
- Web UI with the live feed, pause controls, detection history, screenshot review, and settings, usable from any device on your network.
- Remote control integration for Fire TV (ADB), Roku (ECP), and Google TV (ADB), including pressing "Skip Ad" for you.
- Autonomous mode keeps YouTube playing unattended to collect training data, midnight to 9am by default, using d1's screen-state answer to navigate. It stands down the moment the TV is turned on so it never fights you for the remote, and if the streaming stick has put itself to sleep it presses Home to wake it. A music-video mode steers toward music, which carries far more ads per hour.
- Odds and ends: IR blaster for HDMI switches, WS2812B status LED strip, WiFi captive portal for first-time setup, HDCP 1.4 capture support.

## Web UI

| Desktop | Mobile |
|---|---|
| ![Minus web UI on desktop](docs/images/webui-home.png) | ![Minus web UI on mobile](docs/images/webui-mobile.png) |

The web UI is served by the device itself (Flask). Live feed, block/pause controls, per-detection history, a swipe-based screenshot review flow for cleaning up training data, device remotes, and every setting. A status row shows OCR, d1 and ASR state alongside CPU, memory, temperature, disk and HDMI signal, and turns amber or red as things get tight. No app to install.

## Hardware

Roughly **$200-$300** in parts (the board, storage, power, cooling and cables; no add-on AI accelerator). Full bill of materials, part links, and sizing notes: **[docs/HARDWARE.md](docs/HARDWARE.md)**.

| Component | Notes |
|---|---|
| [Radxa ROCK 5B+](https://radxa.com/products/rock5/5bp/) or [ROCK 5B](https://radxa.com/products/rock5/5b/), 8 GB RAM recommended (4 GB minimum) | RK3588 SoC. The 4K@60 HDMI **input** is the part that matters: boards without one can't do passthrough. Its 3-core NPU runs all three detectors (OCR, ASR, d1), and its VPU does the 4K60 JPEG encoding. |
| [Radxa Heatsink 6240B](https://radxa.com/products/accessories/heatsink-6240b/), heatsink **and** fan ([docs](https://docs.radxa.com/en/accessories/heatsink-case/heatsink-6240b)) | Required. This is Radxa's cooler for the ROCK 5B / 5B+ / 5T. For the 5B+, get **V2.0**: V1.0 has fins that hit the 5B+. 4K60 passthrough runs around 80 °C with the fan going; past 83 °C Minus drops to 30fps until it cools. Passive cooling alone will throttle. |
| [Radxa Power PD 30W](https://radxa.com/products/accessories/power-pd-30w/), or any [30 W+ USB-C PD supply](https://www.amazon.com/s?k=30W+USB-C+PD+power+adapter) | Required. Radxa's own supply is the one they test the ROCK 5B against. An underpowered supply (a 5 V/2 A phone charger, say) causes random pipeline restarts. |
| 2x [certified High Speed HDMI cables](https://www.amazon.com/s?k=certified+high+speed+HDMI+cable+18Gbps+4K60), 18 Gbps | Source → Minus → TV. Keep them short; marginal cables show up as "No Signal" at 4K60. |
| *Optional:* [64 GB+ microSD card](https://www.amazon.com/s?k=64GB+A2+microSD+card) (A2-rated) | Holds the OS if your board has no onboard eMMC. The ROCK 5B+ can be ordered with eMMC built in; the ROCK 5B boots from microSD or an eMMC module. |
| *Optional:* [IR LED](https://www.amazon.com/s?k=940nm+IR+LED+5mm) (940 nm) on GPIO | Controls an HDMI switch for multi-device setups, see [docs/IR_TRANSMITTER.md](docs/IR_TRANSMITTER.md) |
| *Optional:* [WS2812B 8-LED strip](https://www.amazon.com/s?k=WS2812B+8+LED+stick) | Status indicator (idle / blocking / error / ...), see [docs/STATUS_LEDS.md](docs/STATUS_LEDS.md) |
| *Optional:* HDCP 1.4 sink key | For capturing HDCP-protected sources, see [hdcp/](hdcp/README.md) |

**Operating system: Debian 12 (bookworm) on Radxa's BSP 6.1 kernel**, which is what their official ROCK 5B/5B+ images ship. This is not interchangeable with a mainline kernel: the HDMI receiver (`rk_hdmirx`), the Rockchip MPP encoder, RGA, and the RKNN NPU runtime all live in Rockchip's 6.1 tree. On a mainline kernel the board boots fine and `/dev/video0` simply never appears. Either the KDE or the CLI image works; there is no display server or desktop environment involved at runtime, since Minus talks straight to DRM/KMS and the hardware encoders.

## Getting started

```bash
git clone https://github.com/garagehq/Minus-streaming-stick.git /home/radxa/Minus
cd /home/radxa/Minus

# Install system + Python dependencies (GStreamer, fonts, rknnlite, ...)
# then build the patched ustreamer:
git clone https://github.com/garagehq/ustreamer.git /home/radxa/ustreamer-garagehq
cd /home/radxa/ustreamer-garagehq && make WITH_MPP=1
cp ustreamer /home/radxa/ustreamer-patched

# Install as a service that starts on boot. This also downloads the vision
# model (~740 MB from Hugging Face; the OCR models already ship in this repo):
cd /home/radxa/Minus && sudo ./install.sh

# ...or run directly (fetch the model first if install.sh hasn't):
sudo python3 tools/minus_update.py --install-model
sudo python3 minus.py
```

### Staying up to date

Settings → **Minus Updates** in the web UI shows whether this box is current and
updates it with one button:

![Settings → Minus Updates on a box: Minus, ustreamer and the model, all up to date after an update](docs/images/settings-updates-done.png)

- **Minus** — on a published release, compared with the latest
  [GitHub release](https://github.com/garagehq/Minus-streaming-stick/releases);
  running from source, compared with the latest commit on your branch (normally
  `main`).
- **ustreamer** — the `/home/radxa/ustreamer-garagehq` checkout against its
  branch; rebuilt when it changes.
- **d1 model** (Minus v0.3) — the files in `/home/radxa/d1_models/minus-v0.3/` against
  [garagehq/Minus-v0.3](https://huggingface.co/garagehq/Minus-v0.3) (`rknn/`), the repo
  [`models/d1_model.json`](models/d1_model.json) names. A new model arrives the same way as
  code: after the code update it is downloaded, checked and swapped in.

**Update now** pulls what's new (fast-forward only — it never overwrites local
changes; a branch with local commits or no upstream is reported but left alone),
rebuilds ustreamer if needed, downloads the model if needed, and restarts Minus,
about a minute without picture. Minus has to come back up within four minutes
and *stay* up (30 seconds on the same process, so a crash loop doesn't pass), and
if d1 was loaded before the update it has to load again; otherwise
the code, ustreamer and model are all rolled back and it restarts on the previous
version. Only one update can run at a time, and an update that was cut off (power
cut) shows as *interrupted* instead of blocking the button. The previous model is kept next to the new one as
`<model dir>.prev`. A check runs five minutes after startup and at most hourly
after that while the page is open; nothing updates without the button. From a
shell: `sudo python3 tools/minus_update.py` does the same thing.

Releases are cut by hand with `tools/release.sh` — see
[docs/RELEASING.md](docs/RELEASING.md). A box on a release is only ever moved to a
*newer* release; a box running from source follows its branch.

### Automatic security updates

`install.sh` installs Debian's `unattended-upgrades`, and Minus turns it on by
default (Settings → **System Updates** in the web UI toggles it, or set
`"unattended_upgrades": false` in `~/.minus_system_settings.json`). Only
`bookworm-security` fixes are applied, it never reboots by itself, and the
packages the video path depends on (kernel, u-boot, Rockchip MPP/RGA,
GStreamer, Mesa, RKNN, Tailscale) are blacklisted so a routine run can't swap
a driver the pipeline was validated against — update those deliberately with
`apt` when you choose to. Policy lives in
`/etc/apt/apt.conf.d/52minus-unattended-upgrades` (written by the service);
history is in `/var/log/unattended-upgrades/`. If the web UI says the
package is missing: `sudo apt-get install unattended-upgrades`.

The full dependency list and deployment walkthrough are in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md). Model paths, the OCR generation and detection thresholds are set with environment variables (`MINUS_D1_MODEL_DIR`, `MINUS_OCR_MODEL_DIR`, `MINUS_OCR_MODEL_VERSION`, etc.); [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md#configuration) lists them.

Minus auto-detects the connected HDMI output, resolution, DRM plane, and audio device at startup, and works with both 4K and 1080p displays.

## Documentation

| Document | Description |
|---|---|
| [docs/HARDWARE.md](docs/HARDWARE.md) | Bill of materials, OS and kernel requirements |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | Setting up a new device from scratch, configuration, troubleshooting |
| [docs/FEATURES.md](docs/FEATURES.md) | Complete feature list |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System architecture, data flow, health monitoring |
| [docs/DETECTION.md](docs/DETECTION.md) | How an ad is detected: OCR, the d1 model, the blocking rules |
| [docs/ASR.md](docs/ASR.md) | Audio-based ad confirmation |
| [docs/VIDEO_PIPELINE.md](docs/VIDEO_PIPELINE.md) | Capture, encode and display path, the blocking overlay |
| [docs/AUDIO.md](docs/AUDIO.md) | Audio passthrough pipeline |
| [docs/AUTONOMOUS_MODE.md](docs/AUTONOMOUS_MODE.md) | Unattended playback for collecting training data |
| [docs/DEVICES.md](docs/DEVICES.md) | Roku, Fire TV and Google TV control; Wi-Fi setup |
| [docs/API.md](docs/API.md) | Web UI REST API |
| [docs/STATUS_LEDS.md](docs/STATUS_LEDS.md) | WS2812B status strip |
| [docs/IR_TRANSMITTER.md](docs/IR_TRANSMITTER.md) | IR blaster for HDMI switches |
| [hdcp/README.md](hdcp/README.md) | HDCP 1.4 setup for the HDMI input |
| [docs/PRIVACY.md](docs/PRIVACY.md) | What stays on the box, and the opt-in anonymous ad-snapshot contribution |
| [docs/RELEASING.md](docs/RELEASING.md) | Cutting a release, shipping a new d1 model |
| [docs/TESTING.md](docs/TESTING.md) | Running the tests |
| [docs/ENGINEERING_NOTES.md](docs/ENGINEERING_NOTES.md) | Bug history and the reasons behind the tuning |
| [docs/AESTHETICS.md](docs/AESTHETICS.md), [docs/IDEAS.md](docs/IDEAS.md) | Visual design guide, future ideas |
| [CLAUDE.md](CLAUDE.md) | Short guide for AI coding agents working in this repo |

## Related projects

- [Minus-chrome-extension](https://github.com/garagehq/Minus-chrome-extension): the same idea for your browser, as a Chrome extension.
- [garagehq/ustreamer](https://github.com/garagehq/ustreamer): our ustreamer fork with RK3588 MPP hardware encoding, NV12/NV24/BGR24 capture, and the 60fps blocking-overlay compositor.
- [garagehq/Minus-v0.3](https://huggingface.co/garagehq/Minus-v0.3): the decision model (Minus v0.3), fine-tuned from [LiquidAI d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M).

## Support

Minus is free, open-source, and runs entirely on your own hardware. No ads, no tracking, no server bills passed on to you. If it has saved you from a few unskippable ad breaks, you can buy me a coffee ☕:

<a href="https://buymeacoffee.com/cyrilengmann" target="_blank"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me A Coffee" height="50" width="210"></a>

> **[buymeacoffee.com/cyrilengmann](https://buymeacoffee.com/cyrilengmann)**

## License

- Code: [GPL-3.0](LICENSE)
- Documentation: [CC BY-SA 4.0](LICENSE-DOCS)
- Hardware designs: [CERN-OHL-S-2.0](LICENSE-HARDWARE)
