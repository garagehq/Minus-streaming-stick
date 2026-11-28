#!/bin/bash
# Install the Minus boot splash (Plymouth theme plymouth/<theme>, default
# "minus"; MINUS_SCREEN_THEME picks another one that has plymouth/<theme>/ and
# assets/screens/<theme>/plymouth/).
#
#   sudo tools/install_boot_screen.sh
#
# Plymouth draws the boot screen from early boot (it runs from the initramfs,
# so the initramfs is rebuilt; the previous one is kept as
# /boot/initrd.img-<kernel>.bak-bootscreen) and stays up until Minus draws its
# first screen, so there is no black gap in between. install.sh runs this.
# Idempotent: does nothing if already current.
#
# Undo: sudo rm /etc/systemd/system/plymouth-quit{,-wait}.service.d/minus.conf
#       sudo rm /etc/initramfs-tools/hooks/minus-plymouth-fonts
#       sudo plymouth-set-default-theme spinner && sudo update-initramfs -u

set -euo pipefail
if [ "$EUID" -ne 0 ]; then echo "Run as root: sudo $0"; exit 1; fi
MINUS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THEME="${MINUS_SCREEN_THEME:-minus}"
SRC="$MINUS_DIR/plymouth/$THEME"
IMAGES="$MINUS_DIR/assets/screens/$THEME/plymouth"
DST="/usr/share/plymouth/themes/$THEME"
KVER="$(uname -r)"
PATH="$PATH:/usr/sbin:/sbin"

if ! command -v plymouth-set-default-theme >/dev/null; then
    echo "    boot screen: plymouth not installed; skipped"
    exit 0
fi
if [ ! -f "$SRC/$THEME.script" ] || [ ! -d "$IMAGES" ]; then
    echo "    boot screen: theme '$THEME' not found ($SRC, $IMAGES)"
    exit 1
fi

CHANGED=0

# Theme files: the script, its .plymouth and the rendered images.
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
cp "$SRC/$THEME.plymouth" "$SRC/$THEME.script" "$STAGE/"
cp "$IMAGES"/*.png "$STAGE/"
if ! diff -qr "$STAGE" "$DST" >/dev/null 2>&1; then
    install -d "$DST"
    rm -f "$DST"/*
    install -m 644 "$STAGE"/* "$DST/"
    CHANGED=1
fi

# The status line is drawn in IBM Plex Mono. The initramfs only gets the
# fonts Debian's plymouth hook copies (DejaVu), so a hook of ours adds it.
FONT_DIR=/usr/share/fonts/truetype/minus
FONT="$MINUS_DIR/assets/fonts/IBMPlexMono-Regular.ttf"
if [ -f "$FONT" ] && ! cmp -s "$FONT" "$FONT_DIR/IBMPlexMono-Regular.ttf"; then
    install -d "$FONT_DIR"
    install -m 644 "$FONT" "$FONT_DIR/"
    fc-cache -f "$FONT_DIR" >/dev/null 2>&1 || true
    CHANGED=1
fi
HOOK=/etc/initramfs-tools/hooks/minus-plymouth-fonts
WANT_HOOK="$(cat <<'HOOKEOF'
#!/bin/sh
# Installed by Minus (tools/install_boot_screen.sh): the boot splash draws its
# status line in IBM Plex Mono; Debian's plymouth hook only copies DejaVu.
PREREQ="plymouth"
prereqs() { echo "$PREREQ"; }
case "$1" in prereqs) prereqs; exit 0 ;; esac
F=/usr/share/fonts/truetype/minus/IBMPlexMono-Regular.ttf
[ -e "$F" ] || exit 0
[ -d "${DESTDIR}/etc/fonts" ] || exit 0          # no fontconfig: text theme
mkdir -p "${DESTDIR}/usr/share/fonts/truetype/minus"
cp -a "$F" "${DESTDIR}/usr/share/fonts/truetype/minus/"
fc-cache -s -y "${DESTDIR}" >/dev/null 2>&1 || true
HOOKEOF
)"
if [ "$(cat "$HOOK" 2>/dev/null)" != "$WANT_HOOK" ]; then
    install -d "$(dirname "$HOOK")"
    echo "$WANT_HOOK" > "$HOOK"
    chmod 755 "$HOOK"
    CHANGED=1
fi

# Show it at once (no delay) and make it the default theme.
CONF=/etc/plymouth/plymouthd.conf
WANT="$(printf '# Installed by Minus (tools/install_boot_screen.sh)\n[Daemon]\nTheme=%s\nShowDelay=0\n' "$THEME")"
if [ "$(cat "$CONF" 2>/dev/null)" != "$WANT" ]; then
    [ -f "$CONF.bak-minus" ] || cp "$CONF" "$CONF.bak-minus" 2>/dev/null || true
    echo "$WANT" > "$CONF"
    CHANGED=1
fi

# Keep the splash up until Minus draws. Normally Plymouth quits when boot
# finishes (~9 s) and Minus draws at ~25-30 s: a black TV in between. Both
# quit services run before multi-user.target, which minus.service starts
# after, so they can't wait for Minus; they become no-ops instead and Minus
# quits Plymouth itself just before its first screen
# (src/boot_screen.py release_plymouth). If Minus never draws, a timer quits
# it 3 minutes after boot.
RELOAD=0
dropin() {   # $1 = unit, $2 = ExecStart
    local f="/etc/systemd/system/$1.d/minus.conf" want
    want="$(printf '# Installed by Minus (tools/install_boot_screen.sh)\n[Service]\nExecStart=\nExecStart=%s\n' "$2")"
    if [ "$(cat "$f" 2>/dev/null)" != "$want" ]; then
        install -d "$(dirname "$f")"
        echo "$want" > "$f"
        RELOAD=1
    fi
}
dropin plymouth-quit.service \
    "-/usr/bin/systemd-run --no-block --on-active=180 --unit=minus-plymouth-failsafe /usr/bin/plymouth quit --retain-splash"
dropin plymouth-quit-wait.service "-/bin/true"
[ "$RELOAD" = 1 ] && systemctl daemon-reload

# With a serial console last on the kernel command line (silent boot),
# Plymouth shows plain text there instead of the splash on HDMI ("serial
# consoles detected, managing them with details forced"). Kernel messages and
# the recovery shell still go to the serial port.
if [ -f /etc/kernel/cmdline ] && ! grep -qw 'plymouth.ignore-serial-consoles' /etc/kernel/cmdline; then
    [ -f /etc/kernel/cmdline.bak-minus ] || cp /etc/kernel/cmdline /etc/kernel/cmdline.bak-minus
    sed -i -E 's/$/ plymouth.ignore-serial-consoles/; s/  +/ /g' /etc/kernel/cmdline
    /usr/sbin/u-boot-update >/dev/null
    echo "    boot screen: kernel cmdline plymouth.ignore-serial-consoles (reboot to apply)"
fi

INITRD="/boot/initrd.img-$KVER"
in_initrd() { lsinitramfs "$INITRD" 2>/dev/null | grep -q "$1"; }
if [ "$CHANGED" = 1 ] || ! in_initrd "themes/$THEME/$THEME.script" \
        || ! in_initrd "fonts/truetype/minus/IBMPlexMono-Regular.ttf"; then
    [ -f "$INITRD.bak-bootscreen" ] || cp -p "$INITRD" "$INITRD.bak-bootscreen"
    plymouth-set-default-theme "$THEME"
    update-initramfs -u -k "$KVER" >/dev/null
    sync
    if ! in_initrd "themes/$THEME/$THEME.script"; then
        echo "    boot screen: WARNING theme not found in the new initramfs"
        exit 1
    fi
    echo "    boot screen: '$THEME' installed (initramfs rebuilt; previous: $INITRD.bak-bootscreen)"
else
    echo "    boot screen: '$THEME' up to date"
fi
