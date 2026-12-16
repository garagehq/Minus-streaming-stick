# Hardware and OS

What to buy to build a Minus, and what software the board needs to be running.
Everything below is either a vendor specification (linked) or a measurement
from the development unit, which is noted as such.

---

## Bill of materials

### Required

| Part | What to buy | Approx. | Why this part |
|---|---|---|---|
| Single-board computer | [Radxa ROCK 5B+](https://radxa.com/products/rock5/5bp/) (full-size HDMI in) or [ROCK 5B](https://radxa.com/products/rock5/5b/) (micro-HDMI in), **8 GB RAM minimum, 16 GB comfortable** | $130 - $190 | The RK3588 is the only affordable SoC with a **4K@60 HDMI receiver** (`rk_hdmirx`), plus the VPU that encodes 4K JPEG in hardware and the 3-core NPU that runs all three detectors (OCR, ASR and the d1 decision model). The HDMI input is the non-negotiable part: boards without it cannot do passthrough. |
| Storage | 64 GB+ eMMC module or [A2-rated microSD](https://www.amazon.com/s?k=64GB+A2+microSD+card) | $15 - $30 | The OS, plus screenshots collected for training. The dev unit runs a 64 GB card. |
| Power supply | USB-C **PD** adapter, 30 W or better: [Radxa Power PD 30W](https://radxa.com/products/accessories/power-pd-30w/) is a safe default, or any [30 W+ USB-C PD supply](https://www.amazon.com/s?k=30W+USB-C+PD+power+adapter) | ~$20 | The board draws real current under 4K passthrough with the NPU busy. A 5 V/2 A phone charger will brown out and cause random pipeline restarts. |
| Cooling | Heatsink **and** fan: [Radxa Heatsink 6240B](https://radxa.com/products/accessories/heatsink-6240b/) (get **V2.0** for the 5B+; V1.0's fins interfere with it), or a 40 mm fan on the PWM header | $10 - $25 | Not optional. Measured on the dev unit: sustained 4K60 passthrough sits at **80 - 85 °C with the fan at full**, which is where the SoC starts thermal-throttling. Minus has a [thermal governor](../src/thermal.py) that drops to 30 fps when this happens, but passive cooling alone will throttle constantly. |
| HDMI cables | 2x [certified High Speed / 18 Gbps](https://www.amazon.com/s?k=certified+high+speed+HDMI+cable+18Gbps+4K60), as short as practical | $10 | Source → Minus in, Minus out → TV. Marginal cables show up as "No Signal" at 4K60; Minus can fall back to YCbCr 4:2:0 to halve the bandwidth, but a good cable is better. |

Rough total: **$200 - $300** depending on RAM, storage and where you buy. No add-on AI accelerator is needed.

### Optional

| Part | Use | Docs |
|---|---|---|
| IR LED + resistor on GPIO pin 38 | Switches an HDMI switch's input so autonomous mode can rotate between streaming devices | [IR_TRANSMITTER.md](IR_TRANSMITTER.md) |
| WS2812B 8-LED strip on SPI0 MOSI (pin 19) | Status indicator: idle, blocking, no signal, error | [STATUS_LEDS.md](STATUS_LEDS.md) |
| IR receiver (TSOP38238 class) on pin 3 | Bench-tested only, not wired into the app | [IR_RECEIVER.md](IR_RECEIVER.md) |
| HDCP 1.4 sink key | Capturing HDCP-protected sources | [../hdcp/README.md](../hdcp/README.md) |
| USB WiFi adapter with external antenna | The RK3588's internal antenna has short range, which matters if you use the setup hotspot | [../README.md](../README.md) |

### Notes on choosing parts

**RAM: 8 GB minimum, 16 GB comfortable.** The RK3588's NPU has no memory of
its own, so the d1 decision model's weights live in host RAM. Measured on the dev
unit (16 GB) with everything running: the d1 worker holds **2.9 GB** (2.7 GB of
NPU-mapped weights for its three graphs), the ASR worker ~1.1 GB, OCR ~0.25 GB and
the main process ~0.4 GB, about **4.6 GB** for Minus in all, plus ~140 MB for
ustreamer. A known glibc allocator behaviour can add a few hundred MB between
HDMI signal-loss events (see [ENGINEERING_NOTES.md](ENGINEERING_NOTES.md#memory-and-process-lifecycle)). A 4 GB
board cannot hold d1; 8 GB works with ~3 GB to spare.

**M.2 slots.** Minus needs none. The ROCK 5B+ has two M-key slots (PCIe 3.0 x2
each) and the ROCK 5B one, free for an NVMe SSD if you want one.

**ROCK 5B vs ROCK 5B+.** Both carry the RK3588 with the 4K@60 HDMI receiver, so
both work. The 5B+ uses a full-size HDMI input connector instead of micro-HDMI,
adds a second M.2 slot, 2.5 GbE and onboard eMMC. The development unit is a
ROCK 5B+ with 16 GB.

**The 2.5 GbE Realtek NIC (5B+).** It needs the out-of-tree `r8125-dkms`
driver on the Radxa image. If you use Ethernet, do not let package cleanup
remove it: keep `Unattended-Upgrade::Remove-Unused-Dependencies` set to
`"false"`, which is what Minus writes into its
[unattended-upgrades policy](../src/unattended_upgrades.py). WiFi is
unaffected.

---

## Operating system

The development unit runs, and this is the recommended configuration:

| Component | Version | How to check |
|---|---|---|
| Distribution | **Debian 12 (bookworm), arm64** | `cat /etc/os-release` |
| Image | Radxa official `rock-5b-plus_bookworm_*` (rsdk build) | `cat /etc/rsdk/config.yaml` |
| Kernel | **Radxa BSP 6.1.x** (`6.1.84-8-rk2410` here) | `uname -r` |
| Python | 3.11.2 | `python3 --version` |
| GStreamer | 1.22.9 with `gstreamer1.0-rockchip1` | `gst-launch-1.0 --version` |

Download images from [Radxa's docs](https://docs.radxa.com/en/rock5/rock5b/download)
or the [radxa-build releases](https://github.com/radxa-build/rock-5b-plus/releases).
Either the KDE or the CLI image works. Minus needs no desktop, and `install.sh`
disables the display manager because Minus takes the DRM/KMS master lock
directly; the CLI image saves you that step and some RAM.

### You must use the Radxa BSP kernel, not mainline

This is the single most common way a build fails. Four things Minus depends on
exist only in Rockchip's 6.1 BSP tree that Radxa ships:

- **`rk_hdmirx`**, the HDMI receiver driver that presents `/dev/video0`. Mainline has no equivalent.
- **Rockchip MPP**, the hardware JPEG encoder and decoder (`librockchip-mpp`).
- **RGA**, the 2D accelerator used for the zero-copy format conversions in the patched ustreamer.
- **`rknpu2`**, the NPU runtime PaddleOCR runs on.

A mainline or Armbian-mainline kernel will boot the board and give you a
desktop, and then Minus will find no capture device. Ubuntu also works in
principle if it is a Radxa BSP image, but Debian 12 is what everything here is
tested against.

Because of that, Minus's automatic security updates **blacklist** the kernel,
u-boot, Rockchip MPP/RGA, GStreamer, Mesa and RKNN packages. Upgrade those
deliberately, never unattended. See "Automatic security updates" in the
[README](../README.md).

### Third-party runtimes

One piece of the stack is Rockchip's rather than Debian's:

**RKNN runtime** (for OCR, ASR and d1). `rknpu2-rk3588` 2.3.0 from Radxa's
`rk3588-bookworm` repository, with `rknn-toolkit-lite2` (`rknnlite`) 2.3.x on the
Python side. Both are already present on a current Radxa image. d1 is converted
with rknn-toolkit2 2.3.2; the runtime must be 2.3.0 or newer.

---

## Models

Minus uses three models, all on the RK3588's NPU (one core each), and they are distributed differently.

| Model | Where it runs | Where it comes from |
|---|---|---|
| **PaddleOCR PP-OCRv6** (detection + recognition; PP-OCRv3 also ships as a rollback) | NPU core 0 | **In this repository**, at [`models/paddleocr/`](../models/paddleocr/). Nothing to download. |
| **SenseVoice-small** (speech recognition) | NPU core 1 | Hugging Face (`happyme531/SenseVoiceSmall-RKNN2`), ~490 MB → `/home/radxa/asr_models/sensevoice-rknn/`. `install.sh` downloads it. |
| **d1** (model Minus v0.3, `minus-v0.3`: d1-omni-600M fine-tuned for ads + screen state, 320×320, fp16) | NPU core 2 | Three RKNN graphs (~2.7 GB) → `/home/radxa/d1_models/minus-v0.3/`, pinned by sha256 in [`models/d1_model.json`](../models/d1_model.json). Downloaded from [garagehq/Minus-v0.3](https://huggingface.co/garagehq/Minus-v0.3) (`rknn/`) by `install.sh`. |

The OCR models are ~17 MB for both generations and ship with the code, so a fresh clone can read ad
UI text immediately. See [`models/paddleocr/README.md`](../models/paddleocr/README.md)
for what each file does, checksums, and how to re-convert them.

The locations can be overridden: `MINUS_OCR_MODEL_DIR`, `MINUS_D1_MODEL_DIR` (and
`MINUS_D1_INPUT_SIZE` for a d1 built at another input size).

---

## Assembly and first boot

1. Fit the heatsink and fan to the board before anything else.
2. Flash the Radxa Debian 12 image to eMMC or microSD, boot, and finish the usual first-boot setup.
3. Confirm the hardware is seen:
   ```bash
   v4l2-ctl -d /dev/video0 --info      # expect "rk_hdmirx"
   ls -l /dev/dri/by-path/ | grep npu  # expect fdab0000.npu-render (OCR, ASR and d1 run here)
   ```
4. Connect the source device to the HDMI **input** and the TV to the HDMI **output**, then follow [DEPLOYMENT.md](DEPLOYMENT.md).

If `/dev/video0` does not exist, you are almost certainly on a mainline kernel;
see the BSP section above. If it exists but reports no signal, check that the
source is on the input port rather than the output.
