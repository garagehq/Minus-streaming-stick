"""Minus's boot splash hand-off and its INITIALIZING / NO SIGNAL screens.

  boot splash   Plymouth (plymouth/minus, tools/install_boot_screen.sh): the
                MINUS logo and a 40-segment loading bar from early boot until
                Minus draws. release_plymouth() runs the bar to 100% and quits
                Plymouth right before Minus's first screen.
  INITIALIZING  while Minus starts with an input (DRMAdBlocker.
                start_loading_mode): the logo, INITIALIZING with a blinking
                cursor, and live status lines (HDMI input, ustreamer, audio,
                OCR, VLM, ASR) from Minus.
  NO SIGNAL     no input (start_no_signal_mode): the NO SIGNAL block bounces
                around the screen like the old DVD-style screen (which also
                keeps it from burning into an OLED), with a blinking cursor, a
                CRT roll bar and a glitch when it hits a corner.

The art is rendered once by tools/render_screens.py into
assets/screens/<theme>/ (layout.json + PNGs; MINUS_SCREEN_THEME, default
"minus"). At runtime frames are built straight in NV12 (BT.601 limited, what
the kmssink plane expects) with numpy, so no per-frame colour conversion
runs: only the regions that move are redrawn, then the frame is pushed to an
appsrc. These screens go straight to kmssink (the TV), never through
ustreamer, so OCR never reads them.

If an asset or a library is missing, available() is False and the callers
keep their old text screens; MINUS_BOOT_SCREEN=0 forces that.
"""
import json
import logging
import os
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parent.parent
THEME = os.environ.get('MINUS_SCREEN_THEME', 'minus')
ASSET_DIR = Path(os.environ.get('MINUS_SCREENS_DIR', str(REPO / 'assets' / 'screens' / THEME)))
FONT_DIR = REPO / 'assets' / 'fonts'
W, H = 1920, 1080

# Status the splash script (plymouth/minus/minus.script) reacts to (bar runs
# to 100%), and how long that takes before Plymouth is told to quit.
PLYMOUTH_FINISH = 'minus-finish'
PLYMOUTH_END_ANIM_S = 0.6

NO_SIGNAL_FPS = 20
INITIALIZING_FPS = 5

_plymouth_released = False


def release_plymouth():
    """Run the boot splash's bar to 100% and quit Plymouth, once, right
    before Minus's first screen.

    tools/install_boot_screen.sh turns plymouth-quit.service into a no-op, so
    the splash stays up past the end of boot (~9 s) until Minus is ready to
    draw (~25-30 s) instead of leaving the TV black in between. Plymouth holds
    DRM master while it runs, so this must happen before any kmssink or
    modetest -w. A no-op when Plymouth isn't running.
    """
    global _plymouth_released
    if _plymouth_released:
        return
    _plymouth_released = True
    import shutil
    import subprocess
    plymouth = shutil.which('plymouth')
    if not plymouth:
        return
    try:
        if subprocess.run([plymouth, '--ping'], timeout=3).returncode != 0:
            return
        subprocess.run([plymouth, 'update', f'--status={PLYMOUTH_FINISH}'], timeout=3)
        time.sleep(PLYMOUTH_END_ANIM_S)
        subprocess.run([plymouth, 'quit', '--retain-splash'], timeout=10)
        logger.info("[BootScreen] Plymouth splash released")
    except Exception as e:
        logger.warning(f"[BootScreen] Could not quit Plymouth: {e}")


def available() -> bool:
    """True when the animated screens can be used on this unit."""
    if os.environ.get('MINUS_BOOT_SCREEN', '1') == '0':
        return False
    if not (ASSET_DIR / 'layout.json').exists():
        return False
    try:
        import numpy  # noqa: F401
        from PIL import Image  # noqa: F401
    except Exception:
        return False
    return True


def pipeline_head(fps: int) -> str:
    """GStreamer source for a screen: NV12 frames pushed by the caller."""
    return (f"appsrc name=screen_src is-live=true do-timestamp=true format=time "
            f"block=false max-bytes={W * H * 3} "
            f"caps=video/x-raw,format=NV12,width={W},height={H},"
            f"framerate={fps}/1,colorimetry=bt601 ! ")


# ---------------------------------------------------------------- NV12 helpers

def _rgb_to_yuv(rgb):
    """float32 RGB (..., 3) 0..255 -> Y, U, V float32 (BT.601, limited range)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 16 + (65.481 * r + 128.553 * g + 24.966 * b) / 255
    u = 128 + (-37.797 * r - 74.203 * g + 112.0 * b) / 255
    v = 128 + (112.0 * r - 93.786 * g - 18.214 * b) / 255
    return y, u, v


def _even_pad(img):
    """Pad a PIL image to even width/height (NV12 chroma is 2x2)."""
    from PIL import Image
    w, h = img.size
    if w % 2 == 0 and h % 2 == 0:
        return img
    out = Image.new(img.mode, (w + w % 2, h + h % 2))
    out.paste(img, (0, 0))
    return out


class Plane:
    """An image as NV12 planes: y (h, w) uint8 and uv (h/2, w/2, 2) uint8."""

    def __init__(self, rgb_image):
        import numpy as np
        img = _even_pad(rgb_image.convert('RGB'))
        rgb = np.asarray(img, dtype=np.float32)
        y, u, v = _rgb_to_yuv(rgb)
        self.y = np.clip(y + 0.5, 0, 255).astype(np.uint8)
        uv = np.stack([u, v], axis=-1)
        uv = uv.reshape(uv.shape[0] // 2, 2, uv.shape[1] // 2, 2, 2).mean(axis=(1, 3))
        self.uv = np.clip(uv + 0.5, 0, 255).astype(np.uint8)
        self.h, self.w = self.y.shape


class Sprite:
    """An RGBA image ready to blend onto NV12: premultiplied planes and
    alpha at luma and chroma resolution. `scan_phase` variants darken every
    third row (the scanlines), counted from the frame row the sprite lands
    on, so a moving sprite keeps the background's scanline pattern."""

    SCANLINE = 0.35

    def __init__(self, rgba_image, scanlines=False):
        import numpy as np
        img = _even_pad(rgba_image.convert('RGBA'))
        arr = np.asarray(img, dtype=np.float32)
        a = arr[..., 3] / 255.0
        y, u, v = _rgb_to_yuv(arr[..., :3])
        self.h, self.w = a.shape
        a_uv = a.reshape(self.h // 2, 2, self.w // 2, 2).mean(axis=(1, 3))
        u2 = u.reshape(self.h // 2, 2, self.w // 2, 2).mean(axis=(1, 3))
        v2 = v.reshape(self.h // 2, 2, self.w // 2, 2).mean(axis=(1, 3))
        # 8-bit fixed point: out = (dst * (256 - A) + premult) >> 8, with
        # A in 0..256 and premult = src * A (<= 255 * 256: no uint16 overflow).
        self.a16 = np.rint(a * 256).astype(np.uint16)
        self.inv16 = (256 - self.a16).astype(np.uint16)
        a2 = np.rint(a_uv * 256).astype(np.uint16)[..., None]
        self.inv2_16 = (256 - a2).astype(np.uint16)
        self.uv_pm16 = np.rint(np.stack([u2, v2], axis=-1) * a2).astype(np.uint16)
        self.y_pm16 = {}
        rows = np.arange(self.h)
        for phase in (0, 1, 2) if scanlines else (0,):
            dark = ((rows + phase) % 3 == 0)[:, None]
            ys = np.where(dark, 16 + (1 - self.SCANLINE) * (y - 16), y)
            self.y_pm16[phase] = np.rint(np.clip(ys, 0, 255) * self.a16).astype(np.uint16)
        self.scanlines = scanlines

    def blend(self, frame_y, frame_uv, x, y):
        """Blend onto the frame planes at even (x, y); clipped to the frame."""
        import numpy as np
        x, y = int(x) // 2 * 2, int(y) // 2 * 2
        fh, fw = frame_y.shape
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + self.w, fw), min(y + self.h, fh)
        if x0 >= x1 or y0 >= y1:
            return
        sx0, sy0 = x0 - x, y0 - y
        sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)
        phase = (y % 3) if self.scanlines else 0
        region = frame_y[y0:y1, x0:x1]
        t = region.astype(np.uint16)
        t *= self.inv16[sy0:sy1, sx0:sx1]
        t += self.y_pm16[phase][sy0:sy1, sx0:sx1]
        t >>= 8
        region[...] = t
        uvr = frame_uv[y0 // 2:y1 // 2, x0 // 2:x1 // 2]
        t = uvr.astype(np.uint16)
        t *= self.inv2_16[sy0 // 2:sy1 // 2, sx0 // 2:sx1 // 2]
        t += self.uv_pm16[sy0 // 2:sy1 // 2, sx0 // 2:sx1 // 2]
        t >>= 8
        uvr[...] = t


class Frame:
    """One reusable NV12 frame buffer over a background, with dirty-rect
    restore so each update only touches what moved."""

    def __init__(self, base: Plane):
        import numpy as np
        self.base = base
        self.buf = np.empty(W * H * 3 // 2, dtype=np.uint8)
        self.y = self.buf[:W * H].reshape(H, W)
        self.uv = self.buf[W * H:].reshape(H // 2, W // 2, 2)
        self.y[...] = base.y
        self.uv[...] = base.uv

    def restore(self, x, y, w, h):
        x0, y0 = max(int(x) // 2 * 2, 0), max(int(y) // 2 * 2, 0)
        x1, y1 = min(x0 + w + 2, W), min(y0 + h + 2, H)
        self.y[y0:y1, x0:x1] = self.base.y[y0:y1, x0:x1]
        self.uv[y0 // 2:(y1 + 1) // 2, x0 // 2:(x1 + 1) // 2] = \
            self.base.uv[y0 // 2:(y1 + 1) // 2, x0 // 2:(x1 + 1) // 2]

    def bytes(self) -> bytes:
        return self.buf.tobytes()


def _load(name):
    from PIL import Image
    return Image.open(ASSET_DIR / name)


_cache = {}
_cache_lock = threading.Lock()


def _layout():
    with _cache_lock:
        if 'layout' not in _cache:
            _cache['layout'] = json.loads((ASSET_DIR / 'layout.json').read_text())
        return _cache['layout']


def _cached(key, build):
    with _cache_lock:
        if key not in _cache:
            _cache[key] = build()
        return _cache[key]


# ---------------------------------------------------------------- NO SIGNAL

class NoSignalScreen:
    """The bouncing NO SIGNAL block (DVD-style), 20 fps."""

    fps = NO_SIGNAL_FPS
    SPEED = (6.0, 4.0)        # px per frame: 120 / 80 px per second
    MARGIN = 24
    ROLL_PERIOD_S = 8.0       # CRT roll bar: top to bottom
    ROLL_HALF = 60            # rows either side of its centre
    ROLL_GAIN = 16.0          # added luma at its centre
    CORNER_S = 1.0            # glitch after a corner hit
    BLINK_S = 0.5

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        assets = _cached('no_signal', lambda: {
            'base': Plane(_load('no_signal_background.png')),
            'on': Sprite(_load('no_signal_block.png'), scanlines=True),
            'off': Sprite(_load('no_signal_block_nocursor.png'), scanlines=True),
            'glitch': Sprite(_load('no_signal_block_glitch.png'), scanlines=True),
        })
        self._sprites = assets
        self.frame_buf = Frame(assets['base'])
        bw, bh = assets['on'].w, assets['on'].h
        self.bw, self.bh = bw, bh
        self.min_x, self.min_y = self.MARGIN, self.MARGIN + 100   # below the wordmark
        self.max_x, self.max_y = W - bw - self.MARGIN, H - bh - self.MARGIN
        self.x = (W - bw) / 2
        self.y = (H - bh) / 2
        self.vx, self.vy = self.SPEED
        self._t0 = clock()
        self._corner_until = 0.0
        self._prev = None          # last block rect drawn
        self._prev_roll = None     # last roll band rows
        self.corner_hits = 0
        import numpy as np
        d = (np.arange(-self.ROLL_HALF, self.ROLL_HALF) / self.ROLL_HALF)
        self._roll_gain = np.rint(self.ROLL_GAIN * np.exp(-4 * d * d)).astype(np.uint16)[:, None]

    def _step(self):
        self.x += self.vx
        self.y += self.vy
        hit_x = hit_y = False
        if self.x <= self.min_x or self.x >= self.max_x:
            self.vx = -self.vx
            self.x = max(self.min_x, min(self.max_x, self.x))
            hit_x = True
        if self.y <= self.min_y or self.y >= self.max_y:
            self.vy = -self.vy
            self.y = max(self.min_y, min(self.max_y, self.y))
            hit_y = True
        return hit_x and hit_y

    def frame(self) -> bytes:
        import numpy as np
        now = self._clock()
        if self._step():
            self.corner_hits += 1
            self._corner_until = now + self.CORNER_S
            logger.info("[BootScreen] NO SIGNAL hit a corner")
        fb = self.frame_buf
        if self._prev:
            fb.restore(*self._prev)
        if self._prev_roll:
            r0, r1 = self._prev_roll
            fb.y[r0:r1] = fb.base.y[r0:r1]

        t = now - self._t0
        if now < self._corner_until:
            spr = self._sprites['glitch'] if int(t * 10) % 2 == 0 else self._sprites['on']
        else:
            spr = self._sprites['on'] if int(t / self.BLINK_S) % 2 == 0 else self._sprites['off']
        x, y = int(self.x) // 2 * 2, int(self.y) // 2 * 2
        spr.blend(fb.y, fb.uv, x, y)
        self._prev = (x, y, spr.w, spr.h)

        # Roll bar: a soft brightening band sliding down the screen.
        span = H + 2 * self.ROLL_HALF
        cy = int((t % self.ROLL_PERIOD_S) / self.ROLL_PERIOD_S * span) - self.ROLL_HALF
        r0, r1 = max(cy - self.ROLL_HALF, 0), min(cy + self.ROLL_HALF, H)
        if r0 < r1:
            band = fb.y[r0:r1].astype(np.uint16)
            band += self._roll_gain[r0 - cy + self.ROLL_HALF:r1 - cy + self.ROLL_HALF]
            np.minimum(band, 235, out=band)
            fb.y[r0:r1] = band
            self._prev_roll = (r0, r1)
        else:
            self._prev_roll = None
        return fb.bytes()


# ---------------------------------------------------------------- INITIALIZING

STATE_STYLE = {
    # state: (label in the brackets, label colour, text colour)
    'ok': ('OK', 'green', 'text'),
    'wait': ('..', 'yellow', 'gray'),
    'off': ('OFF', 'dim', 'dim'),
    'fail': ('FAIL', 'red', 'gray'),
    'pending': ('', 'dim', 'dim'),
}
COLORS = {'green': (0, 255, 65), 'yellow': (255, 204, 0), 'red': (255, 0, 64),
          'gray': (112, 112, 112), 'dim': (80, 80, 80), 'text': (200, 200, 200)}


class InitializingScreen:
    """INITIALIZING with a blinking cursor and live status lines, 5 fps.

    `lines` passed to frame(): a list of (state, name, detail) with state one
    of STATE_STYLE; redrawn only when it changes."""

    fps = INITIALIZING_FPS
    BLINK_S = 0.5

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        lay = _layout()['initializing']
        assets = _cached('initializing', lambda: {
            'bg_rgb': _load('initializing_background.png').convert('RGB'),
            'cursor': Sprite(_load('initializing_cursor.png')),
        })
        self._bg_rgb = assets['bg_rgb']
        self._cursor = assets['cursor']
        self._cxy = (lay['cursor']['x'], lay['cursor']['y'])
        self._lines_cfg = lay['lines']
        self._base = Plane(self._bg_rgb)
        self.frame_buf = Frame(self._base)
        self._lines = None
        self._t0 = clock()
        self._font = self._bold = None

    def _fonts(self):
        if self._font is None:
            from PIL import ImageFont
            size = self._lines_cfg['size']
            self._font = ImageFont.truetype(str(FONT_DIR / 'IBMPlexMono-Regular.ttf'), size)
            self._bold = ImageFont.truetype(str(FONT_DIR / 'IBMPlexMono-SemiBold.ttf'), size)
        return self._font, self._bold

    def _draw_lines(self, lines):
        """Render the status lines into the base, then the frame."""
        from PIL import ImageDraw
        cfg = self._lines_cfg
        x, y0, step = cfg['x'], cfg['y'], cfg['step']
        top, bottom = y0 - 8, min(H, y0 + step * cfg['max'] + 8)
        img = self._bg_rgb.crop((0, top, W, bottom))
        d = ImageDraw.Draw(img)
        font, bold = self._fonts()
        for i, (state, name, detail) in enumerate(lines[:cfg['max']]):
            label, lc, tc = STATE_STYLE.get(state, STATE_STYLE['pending'])
            yy = y0 - top + i * step
            d.text((x, yy), '[', font=font, fill=COLORS['gray'])
            lw = d.textlength(label, font=bold)
            d.text((x + 25 + (72 - lw) / 2, yy), label, font=bold, fill=COLORS[lc])
            d.text((x + 100, yy), ']', font=font, fill=COLORS['gray'])
            d.text((x + 140, yy), str(name)[:16], font=font, fill=COLORS[tc])
            d.text((x + 428, yy), str(detail)[:34], font=font, fill=COLORS[tc])
        p = Plane(img)
        self._base.y[top:bottom] = p.y[:bottom - top]
        self._base.uv[top // 2:bottom // 2] = p.uv[:(bottom - top) // 2]
        self.frame_buf.y[top:bottom] = self._base.y[top:bottom]
        self.frame_buf.uv[top // 2:bottom // 2] = self._base.uv[top // 2:bottom // 2]

    def frame(self, lines=None) -> bytes:
        lines = list(lines or [])
        if lines != self._lines:
            self._draw_lines(lines)
            self._lines = lines
        fb = self.frame_buf
        cx, cy = self._cxy
        fb.restore(cx, cy, self._cursor.w, self._cursor.h)
        if int((self._clock() - self._t0) / self.BLINK_S) % 2 == 0:
            self._cursor.blend(fb.y, fb.uv, cx, cy)
        return fb.bytes()
