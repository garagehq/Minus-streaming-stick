#!/bin/bash
# Minus installer for a ROCK 5B / 5B+ on Radxa Debian 12 (kernel 6.1). Takes
# a fresh image to a running service:
#
#   git clone https://github.com/garagehq/Minus-streaming-stick.git ~/Minus
#   cd ~/Minus && sudo ./install.sh
#
# Idempotent: re-running only does what is missing. Steps:
#   1  device-tree overlays (status LED strip SPI, IR transmitter PWM)
#   2  apt packages (GStreamer + Rockchip plugins, build deps, fonts, tools)
#   3  Python packages (pip --user for the radxa user; the root service
#      reads them through PYTHONPATH in minus.service)
#   4  ustreamer (garagehq fork, MPP JPEG encoder) -> /home/radxa/ustreamer-patched
#   5  d1 model (models/d1_model.json, via tools/minus_update.py)
#   6  SenseVoice speech recognition for the NPU (optional)
#   7  groups (gpio/spi/video/audio) for the radxa user
#   8  hostname + mDNS
#   9  boot: fsck.repair=yes, Minus boot screen (Plymouth), auto-login shell
#      on tty2, never sleep/lock, desktop off
#   10 systemd service
#   11 screenshot dirs, login shell, journald size limits
#
# Environment:
#   MINUS_HOSTNAME=name      set the hostname (default: "minus" on a fresh
#                            image, otherwise keep the current one)
#   MINUS_USTREAMER_BRANCH   ustreamer branch to build (default master)
#   MINUS_SKIP_APT=1         skip apt (offline re-run)
#   MINUS_START=1            start the service at the end
#   MINUS_KEEP_DESKTOP=1     leave the display manager enabled
#   MINUS_SILENT_BOOT=1      kernel/systemd text off the HDMI screen (serial
#                            port only) and no login prompt on tty1
#   MINUS_BOOT_SCREEN=0      keep the image's own boot splash
#   MINUS_STATUS_LEDS=0      skip the WS2812B status strip overlay (SPI0)
#   MINUS_IR=0               skip the IR transmitter overlay (PWM3)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_NAME="minus"
SERVICE_FILE="${SCRIPT_DIR}/minus.service"
RUN_USER="radxa"
RUN_HOME="$(getent passwd "${RUN_USER}" | cut -d: -f6)"
USTREAMER_REPO="https://github.com/garagehq/ustreamer.git"
USTREAMER_BRANCH="${MINUS_USTREAMER_BRANCH:-master}"
USTREAMER_SRC="${RUN_HOME}/ustreamer-garagehq"
USTREAMER_BIN="${RUN_HOME}/ustreamer-patched"
TOTAL=11

step() { echo; echo "[$1/${TOTAL}] $2"; }
as_user() { sudo -u "${RUN_USER}" -H "$@"; }

echo "=== Minus installation ==="

if [ "$EUID" -ne 0 ]; then
    echo "Please run as root: sudo $0"
    exit 1
fi
if [ -z "${RUN_HOME}" ] || [ ! -d "${RUN_HOME}" ]; then
    echo "ERROR: user ${RUN_USER} not found"
    exit 1
fi
if [ ! -f "$SERVICE_FILE" ]; then
    echo "ERROR: Service file not found: $SERVICE_FILE"
    exit 1
fi

REBOOT_NEEDED=0

# ---------------------------------------------------------------------------
step 1 "Enabling hardware device-tree overlays..."
# IR transmitter (PWM3 on pin 38) and the WS2812B status strip (SPI0_MOSI_M2
# on pin 19). Both ship in /boot/dtbo with a .disabled suffix; moving them in
# place and re-running u-boot-update adds them on the next boot.
NEED_UBOOT_UPDATE=0
enable_overlay() {
    local f="/boot/dtbo/$1.dtbo"
    if [ -f "${f}.disabled" ] && [ ! -f "${f}" ]; then
        echo "    Enabling $1 ($2)"
        mv "${f}.disabled" "${f}"
        NEED_UBOOT_UPDATE=1
    elif [ -f "${f}" ]; then
        echo "    $1 already enabled"
    else
        echo "    WARNING: $1 not found in /boot/dtbo ($2 unavailable)"
    fi
}
if [ "${MINUS_STATUS_LEDS:-1}" = "1" ]; then
    enable_overlay rk3588-spi0-m2-cs0-spidev "status LED strip"
else
    echo "    status LED strip: skipped (MINUS_STATUS_LEDS=0)"
fi
if [ "${MINUS_IR:-1}" = "1" ]; then
    enable_overlay rk3588-pwm3-m1 "IR transmitter"
else
    echo "    IR transmitter: skipped (MINUS_IR=0)"
fi
if [ "${NEED_UBOOT_UPDATE}" -eq 1 ]; then
    echo "    Regenerating /boot/extlinux/extlinux.conf..."
    /usr/sbin/u-boot-update
    REBOOT_NEEDED=1
fi

# ---------------------------------------------------------------------------
step 2 "Installing apt packages..."
APT_PACKAGES=(
    # GStreamer video/audio pipelines (+ Rockchip MPP decoder, kmssink)
    gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good
    gstreamer1.0-plugins-bad gstreamer1.0-alsa gstreamer1.0-rockchip1
    gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 python3-gi python3-gst-1.0
    # ustreamer build (MPP JPEG encoder, FreeType overlays)
    # librga-dev: RGA does the 4K BGR24->NV12 conversion in hardware; without
    # it ustreamer converts on the CPU (~280% CPU, 20-30 fps instead of 30)
    build-essential git pkg-config librockchip-mpp-dev librga-dev libfreetype-dev
    libjpeg-dev libevent-dev libbsd-dev
    # Python packages taken from Debian
    python3-pip python3-numpy python3-pil python3-yaml python3-psutil
    python3-spidev python3-requests libsndfile1
    # Tools the service shells out to
    v4l-utils ffmpeg curl imagemagick libdrm-tests alsa-utils adb
    network-manager iw psmisc
    # Overlay fonts; boot screen
    fonts-dejavu-core fonts-ibm-plex plymouth
    # mDNS + unattended security updates
    avahi-daemon unattended-upgrades
)
if [ "${MINUS_SKIP_APT:-0}" = "1" ]; then
    echo "    skipped (MINUS_SKIP_APT=1)"
else
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    # Radxa images ship android-libcutils from bookworm-backports, and the
    # bookworm adb pins an older one ("held broken packages"): take adb from
    # backports too. Done first, so the bulk install below finds it present.
    if ! dpkg -s adb >/dev/null 2>&1 && ! apt-get install -s adb >/dev/null 2>&1; then
        apt-get install -y -qq -t bookworm-backports adb || echo "    WARNING: could not install adb"
    fi
    # One package missing from a mirror shouldn't stop the rest.
    if ! apt-get install -y -qq "${APT_PACKAGES[@]}"; then
        echo "    Bulk install failed; retrying one by one..."
        for p in "${APT_PACKAGES[@]}"; do
            apt-get install -y -qq "$p" >/dev/null 2>&1 || echo "    WARNING: could not install $p"
        done
    fi
fi
if [ ! -e /usr/lib/librknnrt.so ]; then
    echo "    WARNING: /usr/lib/librknnrt.so missing (rknpu2 runtime); OCR/ASR/d1 on the NPU will not load."
    echo "             Install Radxa's rknpu2 package: sudo apt-get install rknpu2-rk3588"
fi

# ---------------------------------------------------------------------------
step 3 "Installing Python packages for ${RUN_USER}..."
as_user pip3 install --user --break-system-packages --no-warn-script-location -q -r "${SCRIPT_DIR}/requirements.txt"
as_user python3 -c "import cv2, numpy, flask, androidtv, pyclipper, shapely, rknnlite, kaldi_native_fbank, sentencepiece, soundfile, onnxruntime, yaml" \
    && echo "    Python imports OK"

# ---------------------------------------------------------------------------
step 4 "Building ustreamer (${USTREAMER_BRANCH})..."
if [ ! -d "${USTREAMER_SRC}/.git" ]; then
    as_user git clone -q -b "${USTREAMER_BRANCH}" "${USTREAMER_REPO}" "${USTREAMER_SRC}"
else
    as_user git -C "${USTREAMER_SRC}" fetch -q origin "${USTREAMER_BRANCH}"
    as_user git -C "${USTREAMER_SRC}" checkout -q "${USTREAMER_BRANCH}"
    as_user git -C "${USTREAMER_SRC}" merge -q --ff-only "origin/${USTREAMER_BRANCH}" || true
fi
# Build from clean: the Makefile picks up RGA only when librga-dev is
# present, and make would otherwise keep objects built without it.
as_user make -s -C "${USTREAMER_SRC}" clean >/dev/null
as_user make -s -C "${USTREAMER_SRC}" WITH_MPP=1 -j"$(nproc)"
if ldd "${USTREAMER_SRC}/ustreamer" | grep -q librga; then
    echo "    RGA hardware colour conversion: on"
else
    echo "    WARNING: ustreamer built without RGA (is librga-dev installed?)"
fi
install -o "${RUN_USER}" -g "${RUN_USER}" -m 755 "${USTREAMER_SRC}/ustreamer" "${USTREAMER_BIN}"
echo "    ${USTREAMER_BIN} ($(${USTREAMER_BIN} --version 2>/dev/null || echo '?'))"

# ---------------------------------------------------------------------------
D1_FROM="$(python3 - "${SCRIPT_DIR}/models/d1_model.json" 2>/dev/null <<'PYEOF' || echo 'd1 model'
import json, sys
m = json.load(open(sys.argv[1]))
print(f"{m['name']} from huggingface.co/{m['hf_repo']}" if m.get('hf_repo') else m['name'])
PYEOF
)"
step 5 "Installing the d1 model (${D1_FROM}, ~2.7 GB)..."
# Which model and where it goes is models/d1_model.json (Minus v0.3:
# https://huggingface.co/TheGarageDev/Minus-v0.3, rknn/); the same code
# downloads model updates from Settings -> Minus Updates. Files already
# present are verified by checksum, not downloaded again.
mkdir -p /var/lib/minus
if ! python3 "${SCRIPT_DIR}/tools/minus_update.py" --install-model; then
    echo "    WARNING: d1 model download failed; retry later with:"
    echo "      sudo python3 ${SCRIPT_DIR}/tools/minus_update.py --install-model"
    echo "    (or Settings -> Minus Updates -> Update now)"
fi

# ---------------------------------------------------------------------------
step 6 "Installing speech recognition for the NPU (SenseVoice)..."
# SenseVoice-small, ~490 MB, NPU core 1 (OCR uses core 0). It lets ASR
# confirm/veto ads at ~0.4 s per window and a few degrees of heat; without it
# ASR falls back to the CPU (moonshine), which runs the box hotter. Optional:
# a failure here never fails the install.
SV_DIR="${RUN_HOME}/asr_models/sensevoice-rknn"
if [ -f "${SV_DIR}/sense-voice-encoder.rknn" ]; then
    echo "    already installed (${SV_DIR})"
else
    as_user python3 - "${SV_DIR}" <<'PYEOF' || echo "    WARNING: SenseVoice download failed (ASR will use the CPU engine)"
import sys
from huggingface_hub import snapshot_download
snapshot_download('happyme531/SenseVoiceSmall-RKNN2', local_dir=sys.argv[1],
                  allow_patterns=['sense-voice-encoder.rknn', 'sensevoice_rknn.py', 'am.mvn',
                                  'embedding.npy', 'chn_jpn_yue_eng_ko_spectok.bpe.model'])
print('    installed to', sys.argv[1])
PYEOF
fi

# ---------------------------------------------------------------------------
step 7 "Adding ${RUN_USER} to hardware groups..."
# The spi group appears once the SPI overlay has loaded (after a reboot), so
# on a fresh install it may be missing the first time; re-run to add it.
for g in gpio spi spidev video audio render; do
    if getent group "$g" >/dev/null; then
        id -nG "${RUN_USER}" | tr ' ' '\n' | grep -qx "$g" || usermod -aG "$g" "${RUN_USER}"
    fi
done
echo "    $(id -nG "${RUN_USER}")"

# ---------------------------------------------------------------------------
step 8 "Hostname and mDNS..."
NEW_HOSTNAME="${MINUS_HOSTNAME:-}"
# A fresh Radxa image is called rock-5b(-plus); name it "minus". A box that
# already has its own name (minus-2, ...) keeps it.
case "$(hostname)" in rock-*) NEW_HOSTNAME="${NEW_HOSTNAME:-minus}" ;; esac
if [ -n "${NEW_HOSTNAME}" ] && [ "${NEW_HOSTNAME}" != "$(hostname)" ]; then
    hostnamectl set-hostname "${NEW_HOSTNAME}"
fi
if grep -q "^127.0.1.1" /etc/hosts; then
    sed -i "s/^127.0.1.1.*/127.0.1.1\t$(hostname)/" /etc/hosts
else
    echo -e "127.0.1.1\t$(hostname)" >> /etc/hosts
fi
systemctl enable -q avahi-daemon 2>/dev/null || true
systemctl restart avahi-daemon 2>/dev/null || true
echo "    Hostname: $(hostname)  ->  http://$(hostname).local"

# ---------------------------------------------------------------------------
step 9 "Boot: filesystem repair, boot screen, auto-login, no sleep..."
# The box runs unattended: it must never suspend, lock or sit at a login
# prompt, and a power cut must not stop it booting.

# Never suspend/hibernate; logind never idles out or kills the session.
systemctl mask -q sleep.target suspend.target hibernate.target hybrid-sleep.target
install -d /etc/systemd/logind.conf.d
cat > /etc/systemd/logind.conf.d/minus.conf <<'EOF2'
[Login]
IdleAction=ignore
HandleSuspendKey=ignore
HandleHibernateKey=ignore
HandleLidSwitch=ignore
HandleLidSwitchExternalPower=ignore
KillUserProcesses=no
EOF2

# Repair the root filesystem at boot without asking. Boxes get unplugged
# without a shutdown; one power cut (kingblocker9000, 2026-11-18) left an
# orphan-file block and four unattached inodes that the initramfs fsck (-a)
# would not fix on its own, so every boot stopped in its recovery shell
# (black screen, no network). fsck.repair=yes makes it run fsck -y and boot.
if [ -f /etc/kernel/cmdline ] && ! grep -qw 'fsck.repair=yes' /etc/kernel/cmdline; then
    [ -f /etc/kernel/cmdline.bak-minus ] || cp /etc/kernel/cmdline /etc/kernel/cmdline.bak-minus
    sed -i -E 's/(^| )fsck\.repair=[a-z]+//g; s/$/ fsck.repair=yes/; s/  +/ /g' /etc/kernel/cmdline
    /usr/sbin/u-boot-update >/dev/null
    REBOOT_NEEDED=1
    echo "    boot: root filesystem repaired automatically (fsck.repair=yes)"
fi

# Optional silent boot: kernel and systemd messages go to the serial debug
# port only (ttyFIQ0 stays in the cmdline), no cursor, no Tux logo, and no
# login prompt on tty1 (the screen Minus takes over).
CONSOLE_TTY=tty2
if [ "${MINUS_SILENT_BOOT:-0}" = "1" ] && [ -f /etc/kernel/cmdline ]; then
    CMDLINE="$(cat /etc/kernel/cmdline)"
    NEW="$(echo "${CMDLINE}" | sed -E 's/(^| )console=tty[0-9]+( |$)/ /g; s/(^| )loglevel=[0-9]+( |$)/ /g; s/  +/ /g; s/^ //; s/ $//')"
    for opt in quiet loglevel=0 vt.global_cursor_default=0 logo.nologo \
               systemd.show_status=false rd.systemd.show_status=false \
               udev.log_level=3 rd.udev.log_level=3; do
        case " ${NEW} " in *" ${opt} "*) ;; *) NEW="${NEW} ${opt}" ;; esac
    done
    if [ "${NEW}" != "${CMDLINE}" ]; then
        [ -f /etc/kernel/cmdline.bak-minus ] || cp /etc/kernel/cmdline /etc/kernel/cmdline.bak-minus
        echo "${NEW}" > /etc/kernel/cmdline
        /usr/sbin/u-boot-update >/dev/null
        REBOOT_NEEDED=1
        echo "    silent boot: kernel/systemd text off the screen (backup: /etc/kernel/cmdline.bak-minus)"
    fi
    rm -rf /etc/systemd/system/getty@tty1.service.d
    systemctl mask -q getty@tty1.service autovt@tty1.service
fi

# Boot screen: the Minus logo with a loading bar from early boot until Minus
# draws (Plymouth theme; rebuilds the initramfs, keeps a backup).
if [ "${MINUS_BOOT_SCREEN:-1}" = "1" ]; then
    MINUS_SCREEN_THEME="${MINUS_SCREEN_THEME:-minus}" bash "${SCRIPT_DIR}/tools/install_boot_screen.sh" ||
        echo "    boot screen: install failed (the previous splash stays)"
fi

# A keyboard user gets an auto-logged-in shell on tty2 (Ctrl+Alt+F2); tty1
# is the screen Minus draws on.
install -d /etc/systemd/system/getty@${CONSOLE_TTY}.service.d
cat > /etc/systemd/system/getty@${CONSOLE_TTY}.service.d/autologin.conf <<EOF2
[Service]
ExecStart=
ExecStart=-/sbin/agetty --autologin ${RUN_USER} --noclear %I \$TERM
EOF2
systemctl enable -q getty@${CONSOLE_TTY}.service

# Desktop login managers: auto-login, so the desktop (if used) never asks.
if [ -f /etc/gdm3/daemon.conf ]; then
    sed -i '/^AutomaticLoginEnable\s*=/d; /^AutomaticLogin\s*=/d' /etc/gdm3/daemon.conf
    sed -i "/^\[daemon\]/a AutomaticLoginEnable=true\nAutomaticLogin=${RUN_USER}" /etc/gdm3/daemon.conf
fi
if [ -d /usr/share/xsessions ] && [ -e /usr/share/xsessions/plasma.desktop ] && command -v sddm >/dev/null; then
    install -d /etc/sddm.conf.d
    printf '[Autologin]\nUser=%s\nSession=plasma\n' "${RUN_USER}" > /etc/sddm.conf.d/autologin.conf
fi
# KDE: no screen lock, no screen-off/suspend on idle.
if command -v kwriteconfig5 >/dev/null; then
    KW() { as_user kwriteconfig5 "$@"; }
    KW --file kscreenlockerrc --group Daemon --key Autolock false
    KW --file kscreenlockerrc --group Daemon --key LockOnResume false
    KW --file kscreenlockerrc --group Daemon --key Timeout 0
    for prof in AC Battery LowBattery; do
        KW --file powermanagementprofilesrc --group "${prof}" --group DPMSControl --key idleTime --delete
        KW --file powermanagementprofilesrc --group "${prof}" --group DimDisplay --key idleTime --delete
        KW --file powermanagementprofilesrc --group "${prof}" --group SuspendSession --key idleTime --delete
    done
fi
# GNOME (older images): same, through dconf defaults.
if [ -d /etc/dconf/db ] && command -v dconf >/dev/null; then
    install -d /etc/dconf/db/local.d
    cat > /etc/dconf/db/local.d/00-minus <<'EOF2'
[org/gnome/desktop/screensaver]
lock-enabled=false
idle-activation-enabled=false
[org/gnome/desktop/session]
idle-delay=uint32 0
[org/gnome/settings-daemon/plugins/power]
sleep-inactive-ac-type='nothing'
EOF2
    dconf update 2>/dev/null || true
fi

# The service takes over HDMI-out, so boot straight to the console.
# MINUS_KEEP_DESKTOP=1 keeps the desktop for development.
if [ "${MINUS_KEEP_DESKTOP:-0}" = "1" ]; then
    echo "    keeping the desktop (MINUS_KEEP_DESKTOP=1)"
else
    for dm in sddm gdm3 gdm lightdm; do
        if systemctl list-unit-files "${dm}.service" 2>/dev/null | grep -q "^${dm}.service"; then
            systemctl stop "${dm}" 2>/dev/null || true
            systemctl disable -q "${dm}" 2>/dev/null || true
            echo "    disabled ${dm}"
        fi
    done
    systemctl set-default -q multi-user.target
fi
systemctl daemon-reload
echo "    console auto-login on ${CONSOLE_TTY} as ${RUN_USER}; sleep/suspend masked"

# ---------------------------------------------------------------------------
step 10 "Installing the systemd service..."
systemctl stop ${SERVICE_NAME} 2>/dev/null || true
install -m 644 "$SERVICE_FILE" /etc/systemd/system/${SERVICE_NAME}.service
systemctl daemon-reload
systemctl enable -q ${SERVICE_NAME}

# ---------------------------------------------------------------------------
step 11 "Screenshot dirs, login shell, journal limits..."
# Bounded system journal (200 MB on disk, 32 MB in RAM; journald/90-minus.conf).
install -d /etc/systemd/journald.conf.d
install -m 644 "${SCRIPT_DIR}/journald/90-minus.conf" /etc/systemd/journald.conf.d/
systemctl restart systemd-journald
journalctl --vacuum-size=200M --vacuum-time=1month >/dev/null 2>&1 || true
echo "    journal: $(journalctl --disk-usage 2>/dev/null | grep -o '[0-9.]*[KMG]' | head -1) (max 200M)"
for d in ads non_ads vlm_spastic static; do
    mkdir -p "${SCRIPT_DIR}/screenshots/${d}"
done
chown -R "${RUN_USER}:${RUN_USER}" "${SCRIPT_DIR}/screenshots" 2>/dev/null || true
# Login shells (tmux, ssh) source ~/.bashrc so ~/.local/bin is on PATH.
BASH_PROFILE="${RUN_HOME}/.bash_profile"
if [ ! -f "$BASH_PROFILE" ] || ! grep -q "\.bashrc" "$BASH_PROFILE"; then
    printf 'if [ -f ~/.bashrc ]; then\n    . ~/.bashrc\nfi\n' >> "$BASH_PROFILE"
    chown "${RUN_USER}:${RUN_USER}" "$BASH_PROFILE"
fi
# The unattended-upgrades policy (no auto-reboot; kernel, u-boot, Rockchip,
# GStreamer, Mesa, RKNN, Tailscale held back) is written by the service at
# startup from src/unattended_upgrades.py; toggle it in Settings -> System
# Updates.

if [ "${MINUS_START:-0}" = "1" ]; then
    systemctl start ${SERVICE_NAME}
fi

echo
echo "=== Installation complete ==="
echo
echo "  Web UI:  http://$(hostname).local   (or http://<ip>)"
echo "  Stream:  http://$(hostname).local:9090/stream"
echo "  Start:   sudo systemctl start ${SERVICE_NAME}"
echo "  Logs:    sudo journalctl -u ${SERVICE_NAME} -f"
if [ "${REBOOT_NEEDED}" -eq 1 ]; then
    echo
    echo "*** REBOOT REQUIRED: boot settings changed (overlays or kernel command line). ***"
fi
