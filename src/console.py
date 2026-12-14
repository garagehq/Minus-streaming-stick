"""
Console blanking utilities for Minus.

Hides dmesg/login screen before GStreamer takes over the display,
ensuring the user never sees the underlying Linux console during
startup or transitions.
"""

import glob
import os
import subprocess

_FB_DEV = '/dev/fb0'


def _fbcon_vtconsoles():
    """sysfs vtconsole dirs that are the framebuffer console (fbcon)."""
    out = []
    for d in sorted(glob.glob('/sys/class/vtconsole/vtcon*')):
        try:
            with open(os.path.join(d, 'name')) as f:
                if 'frame buffer' in f.read():
                    out.append(d)
        except OSError:
            pass
    return out


def _set_fbcon_bound(bound: bool) -> int:
    n = 0
    for d in _fbcon_vtconsoles():
        try:
            with open(os.path.join(d, 'bind'), 'w') as f:
                f.write('1' if bound else '0')
            n += 1
        except OSError:
            pass
    return n


def _fb_size(fb_name='fb0'):
    base = f'/sys/class/graphics/{fb_name}'
    with open(f'{base}/virtual_size') as f:
        w, h = (int(x) for x in f.read().strip().split(','))
    with open(f'{base}/stride') as f:
        stride = int(f.read().strip())
    return stride * h


def hide_console() -> bool:
    """Keep the Linux text console off the TV for good.

    The console lives on the primary DRM plane (fbcon on /dev/fb0) under the
    plane Minus draws on. Every screen switch -- NO SIGNAL -> INITIALIZING ->
    video -- tears one pipeline down before the next is up, and for that gap
    (seen live: 3 s, twice per source wake) the TV showed the boot log in
    gray text. Clearing tty1 with escape codes didn't help: fbcon redraws
    its text whenever DRM master is dropped.

    So unbind fbcon from the framebuffer (nothing draws text on it any more)
    and paint the framebuffer black: a gap between pipelines is now black.
    It stays unbound when Minus stops (restore_console explains why).
    """
    unbound = _set_fbcon_bound(False)
    try:
        size = _fb_size()
        chunk = bytes(1 << 20)
        with open(_FB_DEV, 'r+b', buffering=0) as fb:
            left = size
            while left > 0:
                left -= fb.write(chunk[:min(left, len(chunk))])
        return True
    except (OSError, ValueError):
        return unbound > 0


def blank_console():
    """Blank the console/VT to hide dmesg and login prompts.

    This ensures the user never sees the underlying Linux console during
    startup or transitions. The GStreamer kmssink will take over the display.
    """
    hide_console()
    try:
        # Clear the current terminal
        os.system('clear')

        # Suppress kernel messages from appearing on console (only critical errors)
        # This prevents dmesg from cluttering the screen
        subprocess.run(['dmesg', '-n', '1'], capture_output=True)

        # Blank VT1 (main console) - write escape codes to clear and hide cursor
        # \033[2J = clear screen, \033[H = cursor home, \033[?25l = hide cursor
        try:
            with open('/dev/tty1', 'w') as tty:
                tty.write('\033[2J\033[H\033[?25l')
                tty.flush()
        except (PermissionError, FileNotFoundError):
            # Try with subprocess if direct write fails
            subprocess.run(
                ['sh', '-c', 'echo -e "\\033[2J\\033[H\\033[?25l" > /dev/tty1'],
                capture_output=True
            )

        # Set console to black background using setterm
        subprocess.run(
            ['setterm', '--blank', 'force', '--term', 'linux'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )

    except Exception:
        pass  # Best effort - don't fail startup if blanking fails


def restore_console():
    """Restore console settings on exit."""
    # fbcon stays unbound (see hide_console): rebinding here put the boot
    # log on the TV for every service restart. To get a text console back
    # with Minus stopped: echo 1 | sudo tee /sys/class/vtconsole/vtcon1/bind
    try:
        # Restore kernel log level to default
        subprocess.run(['dmesg', '-n', '7'], capture_output=True)

        # Show cursor and unblank
        try:
            with open('/dev/tty1', 'w') as tty:
                tty.write('\033[?25h')  # Show cursor
                tty.flush()
        except (PermissionError, FileNotFoundError):
            pass

        # Unblank console
        subprocess.run(
            ['setterm', '--blank', 'poke', '--term', 'linux'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )

    except Exception:
        pass
