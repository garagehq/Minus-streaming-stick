# Minus Deployment Guide

This guide covers deploying Minus as a systemd service on Radxa/RK3588 hardware.

---

## Prerequisites

### Hardware
- Radxa ROCK 5B+ or ROCK 5B (RK3588 SoC with the 4K@60 HDMI receiver), 8 GB RAM minimum (d1's weights live in host RAM)
- Heatsink and fan, plus a 30 W USB-C PD supply
- Source device on the HDMI **input** (appears as `/dev/video0`), TV on the HDMI **output**

Full bill of materials with part links and sizing notes: [HARDWARE.md](HARDWARE.md).

### Software
- **Debian 12 (bookworm) arm64 from a Radxa official image**, running the **Radxa BSP 6.1 kernel** (`uname -r` should end in `-rk<NNNN>`, e.g. `6.1.84-8-rk2410`). A mainline kernel will not work: `rk_hdmirx`, Rockchip MPP, RGA and the RKNN NPU runtime are all BSP-only, and without them `/dev/video0` never appears. Verify with `v4l2-ctl -d /dev/video0 --info` (expect driver `rk_hdmirx`).
- Python 3.11+
- GStreamer 1.0 with Rockchip plugins (`gstreamer1.0-rockchip1`)
- ustreamer with MPP support (garagehq fork)
- `rknpu2-rk3588` + `rknnlite` for OCR, ASR and d1 (all three on the RK3588 NPU; see steps 5 and 6)

---

## Installation

### Quick install (fresh image)

`install.sh` takes a fresh Radxa Debian 12 image to a running service and is
safe to re-run (it only does what is missing):

```bash
cd /home/radxa
git clone https://github.com/garagehq/Minus-streaming-stick.git Minus
cd Minus && sudo ./install.sh        # MINUS_START=1 to start the service at the end
```

It enables the IR/status-LED overlays, installs the apt and pinned pip
packages (`requirements.txt`), builds ustreamer (garagehq fork, `master`, with
RGA), downloads the d1 model and SenseVoice, adds `fsck.repair=yes` and the
Minus boot screen (Plymouth, initramfs rebuilt), an auto-logged-in shell on
tty2, never sleeps, turns the desktop off, installs the service and caps the
journal. Options are listed at the top of the script (`MINUS_SILENT_BOOT=1`,
`MINUS_KEEP_DESKTOP=1`, `MINUS_SKIP_APT=1`, `MINUS_BOOT_SCREEN=0`, ...). A
reboot is needed when it says so (overlays or kernel command line changed).
The manual steps below do the same by hand.

### 1. Clone Repository

```bash
cd /home/radxa
git clone https://github.com/garagehq/Minus-streaming-stick.git
cd Minus
```

### 2. Install System Dependencies

```bash
# GStreamer and media packages
sudo apt install -y \
  gstreamer1.0-tools \
  gstreamer1.0-plugins-base \
  gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad \
  gstreamer1.0-rockchip1 \
  gir1.2-gst-plugins-base-1.0 \
  libgstreamer1.0-dev

# Build tools for ustreamer
sudo apt install -y \
  librockchip-mpp-dev \
  libfreetype-dev \
  libjpeg-dev \
  libevent-dev

# Fonts for blocking overlay
sudo apt install -y fonts-dejavu-core fonts-ibm-plex

# Other utilities
sudo apt install -y imagemagick ffmpeg curl v4l-utils
```

### 3. Install Python Dependencies

```bash
pip3 install --break-system-packages \
  pyclipper shapely numpy opencv-python \
  pexpect PyGObject flask requests androidtv \
  rknnlite
```

**Note:** `rknnlite` may require Rockchip's custom repository.

### 4. Build ustreamer with MPP Support

```bash
git clone https://github.com/garagehq/ustreamer.git /home/radxa/ustreamer-garagehq
cd /home/radxa/ustreamer-garagehq
make WITH_MPP=1
cp ustreamer /home/radxa/ustreamer-patched
```

### 5. OCR Models (nothing to do)

The PaddleOCR models that read on-screen ad text (PP-OCRv6 by default, with
PP-OCRv3 kept as a rollback via `MINUS_OCR_MODEL_VERSION=v3`) run on the RK3588's
own NPU and **ship inside this repository** at `models/paddleocr/`, so a fresh
clone already has them. `src/config.py` points `OCR_MODEL_DIR` there
automatically, falling back to the legacy `rknn-llm/.../paddleocr` path only if
the repo copy is missing. Override with `MINUS_OCR_MODEL_DIR` if you keep them
elsewhere.

The NPU runtime itself comes from Radxa's `rk3588-bookworm` repository and is
present on a current Radxa image:

```bash
dpkg -l | grep rknpu2-rk3588      # expect 2.3.0 or newer
pip3 show rknnlite                # expect 2.3.0 or newer
```

Confirm OCR works once the service is up:

```bash
curl -s -X POST http://localhost/api/ocr/test | python3 -m json.tool
```

See `models/paddleocr/README.md` for what each file does, checksums, and how to
re-convert them.

### 6. Install d1 (Optional)

d1 (`d1-ads-320`, Liquid's d1-omni-600M fine-tuned for Minus) is the decision model: it says
whether a frame is an ad and, for autonomous mode, what state the screen is in. It runs on the
RK3588's NPU core 2 through `rknnlite`, the same runtime as OCR; there is nothing else to
install. Minus runs without it, in OCR-only mode, but detection quality drops substantially.

d1 is three RKNN graphs (~2.7 GB). It is not on Hugging Face yet, so copy them onto the box:

```bash
mkdir -p /home/radxa/d1_models/d1-ads-320
# from the machine that has them (the training box keeps them in d1-ads/onnx/ft320/):
scp vision_fp16.rknn decide_ad_fp16.rknn decide_screen_fp16.rknn \
    radxa@<box>:/home/radxa/d1_models/d1-ads-320/

# verify against the checksums in models/d1_model.json (prints "already installed" when they match)
sudo python3 tools/minus_update.py --install-model
```

Which files, where, and their sha256: [`models/d1_model.json`](../models/d1_model.json). When the
manifest names a Hugging Face repo, `install.sh` and Settings → Minus Updates download it instead.
d1 maps its weights into host RAM for the NPU, so the d1 worker holds ~2.9 GB.

---

## Configuration

### Environment Variables

All configuration can be done via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `MINUS_USTREAMER_PATH` | `/home/radxa/ustreamer-patched` | Path to ustreamer binary |
| `MINUS_D1_MODEL_DIR` | `/home/radxa/d1_models/d1-ads-320` (from `models/d1_model.json`) | d1 model directory |
| `MINUS_D1_INPUT_SIZE` | `320` (from `models/d1_model.json`) | d1 input size; must match the graphs |
| `MINUS_D1_AD_THRESHOLD` | `0.5` | P(ad) above which d1 says ad |
| `MINUS_OCR_MODEL_DIR` | `models/paddleocr` in the repo | OCR model directory |
| `MINUS_ANIMATION_START` | `0.3` | Blocking animation duration (seconds) |
| `MINUS_ANIMATION_END` | `0.25` | Unblocking animation duration (seconds) |
| `MINUS_FRAME_STALE_THRESHOLD` | `5.0` | Frame freshness threshold for health checks |
| `MINUS_DYNAMIC_COOLDOWN` | `0.5` | Cooldown after screen becomes dynamic |
| `MINUS_SCENE_CHANGE_THRESHOLD` | `0.01` | Scene change detection threshold |
| `MINUS_VLM_ALONE_THRESHOLD` | `5` | Consecutive d1 detections to trigger alone |

### Command Line Options

```bash
python3 minus.py [OPTIONS]

Options:
  --device PATH         Capture device (default: /dev/video0)
  --ocr-timeout SECS    OCR timeout in seconds (default: 1.5)
  --max-screenshots N   Keep N recent screenshots (default: 50, 0=unlimited)
  --check-signal        Check HDMI signal and exit
  --connector-id ID     DRM connector ID (auto-detected)
  --plane-id ID         DRM plane ID (auto-detected)
  --webui-port PORT     Web UI port (default: 80)
```

---

## Systemd Service

### Install Service

```bash
cd /home/radxa/Minus
sudo ./install.sh
```

This creates `/etc/systemd/system/minus.service` and enables it.

### Service File

The service file (`minus.service`) configures:

```ini
[Unit]
Description=Minus Ad Blocker
After=network.target
Conflicts=gdm.service lightdm.service sddm.service

[Service]
Type=simple
User=root
WorkingDirectory=/home/radxa/Minus
ExecStart=/usr/bin/python3 /home/radxa/Minus/minus.py
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

**Note:** Runs as root for DRM/device access. Conflicts with display managers.

### Service Commands

```bash
# Start service
sudo systemctl start minus

# Stop service
sudo systemctl stop minus

# Restart service
sudo systemctl restart minus

# View status
sudo systemctl status minus

# View logs
journalctl -u minus -f

# Enable at boot
sudo systemctl enable minus

# Disable at boot
sudo systemctl disable minus
```

### Uninstall Service

```bash
sudo ./uninstall.sh
```

---

## Verification

### Check HDMI Signal

```bash
python3 minus.py --check-signal
```

### Check ustreamer

```bash
curl -s http://localhost:9090/snapshot -o /tmp/test.jpg && echo "OK"
```

### Check Web UI

Open in browser: `http://<device-ip>:80`

### Check Health

```bash
curl http://localhost:80/api/health
```

### Check Metrics

```bash
curl http://localhost:80/api/metrics
```

---

## Troubleshooting

### Service Won't Start

1. Check logs: `journalctl -u minus -n 50`
2. Check HDMI signal: `v4l2-ctl -d /dev/video0 --query-dv-timings`
3. Check device permissions: `ls -la /dev/video0 /dev/dri/card0`

### No Video Output

1. Check DRM connector: `modetest -M rockchip -c | grep HDMI`
2. Check plane availability: `modetest -M rockchip -p`
3. Restart video: `curl -X POST http://localhost:80/api/video/restart`

### ustreamer Fails

```bash
# Kill orphaned processes
pkill -9 ustreamer
fuser -k /dev/video0

# Restart service
sudo systemctl restart minus
```

### d1 Not Working

1. Check model files: `ls -l /home/radxa/d1_models/d1-ads-320/` (three `.rknn` files)
2. Verify them: `sudo python3 tools/minus_update.py --install-model`
3. Check the load log: `grep -E "\[d1\]|Decider" /tmp/minus.log`
4. Check free RAM: d1 needs ~3 GB

### Audio Issues

1. Check capture device: `aplay -l`
2. Check ALSA: `cat /proc/asound/cards`
3. Test manually:
   ```bash
   gst-launch-1.0 alsasrc device=hw:4,0 ! \
     "audio/x-raw,rate=48000,channels=2,format=S16LE" ! \
     alsasink device=hw:0,0 sync=false
   ```

### Memory Issues

1. Check usage: `curl http://localhost:80/api/health`
2. Check for leaks: Watch memory over time in health endpoint
3. Force cleanup: Service automatically triggers GC at 90% memory

---

## Monitoring

### Prometheus Integration

Add to `prometheus.yml`:

```yaml
scrape_configs:
  - job_name: 'minus'
    static_configs:
      - targets: ['<device-ip>:80']
    metrics_path: '/api/metrics'
    scrape_interval: 15s
```

### Uptime Monitoring

Use the simple health endpoint:

```bash
curl http://localhost:80/api/health?simple=1
# Returns: {"status": "ok", "timestamp": 1234567890}
```

### Log Files

- Location: `/tmp/minus.log`
- Max size: 5MB per file
- Rotation: 3 backup files (minus.log.1, .2, .3)

---

## Security Considerations

1. **Network Access**: Web UI binds to 0.0.0.0 - use firewall or Tailscale
2. **No Authentication**: Relies on network-level security
3. **Root Access**: Runs as root for hardware access
4. **ADB Keys**: Fire TV ADB keys stored in `~/.android/`

### Recommended: Use Tailscale

```bash
# Install Tailscale
curl -fsSL https://tailscale.com/install.sh | sh

# Connect
sudo tailscale up

# Access via Tailscale hostname
http://minus:80
```

---

*Last updated: 2026-04-02*
