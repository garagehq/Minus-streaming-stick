#!/usr/bin/env python3
"""Render the Minus boot splash, INITIALIZING and NO SIGNAL screen images.

The look follows docs/AESTHETICS.md: black, a faint matrix-green 20 px grid,
scanlines and a vignette; VT323 for display type and IBM Plex Mono for body
text (both SIL OFL, bundled in assets/fonts/); the web UI's white-to-red
MINUS logo with a blinking green block cursor.

Run on a development machine (Pillow + numpy) after changing the design;
the PNGs and layout.json it writes are committed and used by:
  - the Plymouth boot splash (plymouth/minus/, installed by
    tools/install_boot_screen.sh; images under plymouth/)
  - Minus's INITIALIZING and NO SIGNAL displays (src/boot_screen.py)

    python3 tools/render_screens.py            # -> assets/screens/minus/

Positions are in a 1920x1080 frame. plymouth/minus/minus.script repeats the
splash numbers (it cannot read JSON); tests/test_boot_screen.py checks they
match layout.json.
"""
import json
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

REPO = Path(__file__).resolve().parent.parent
FONTS = REPO / 'assets' / 'fonts'
OUT = REPO / 'assets' / 'screens' / 'minus'

W, H = 1920, 1080
GREEN = (0, 255, 65)
RED = (255, 0, 64)
GRAY = (112, 112, 112)
DIM = (80, 80, 80)
SCANLINE = 0.35          # darkening of every third row


def vt(size):
    return ImageFont.truetype(str(FONTS / 'VT323-Regular.ttf'), size)


def plex(size, bold=False):
    name = 'IBMPlexMono-SemiBold.ttf' if bold else 'IBMPlexMono-Regular.ttf'
    return ImageFont.truetype(str(FONTS / name), size)


# ---------------------------------------------------------------- building blocks

def background():
    """Black, faint 20 px matrix grid, vignette (no scanlines)."""
    img = Image.new('RGB', (W, H), (0, 0, 0))
    d = ImageDraw.Draw(img)
    g = (0, 22, 8)
    for x in range(0, W, 20):
        d.line([(x, 0), (x, H)], fill=g)
    for y in range(0, H, 20):
        d.line([(0, y), (W, y)], fill=g)
    vig = Image.new('L', (W, H), 0)
    ImageDraw.Draw(vig).ellipse((-W * 0.25, -H * 0.35, W * 1.25, H * 1.35), fill=255)
    vig = vig.filter(ImageFilter.GaussianBlur(160))
    return Image.composite(img, Image.new('RGB', (W, H)), vig)


def scanlines(img, y0=0):
    """Darken every third row (counted in frame coordinates from y0)."""
    w, h = img.size
    sl = Image.new('L', (w, h), 255)
    d = ImageDraw.Draw(sl)
    for y in range(h):
        if (y0 + y) % 3 == 0:
            d.line([(0, y), (w, y)], fill=int(255 * (1 - SCANLINE)))
    if img.mode == 'RGBA':
        r, g, b, a = img.split()
        rgb = ImageChops.multiply(Image.merge('RGB', (r, g, b)), Image.merge('RGB', (sl, sl, sl)))
        return Image.merge('RGBA', (*rgb.split(), a))
    return ImageChops.multiply(img, Image.merge('RGB', (sl, sl, sl)))


def text_mask(text, font, pad=40):
    l, t, r, b = font.getbbox(text)
    m = Image.new('L', (r - l + 2 * pad, b - t + 2 * pad), 0)
    ImageDraw.Draw(m).text((pad - l, pad - t), text, font=font, fill=255)
    return m


def gradient(size, bbox, top, bottom):
    w, h = size
    g = Image.new('RGB', (w, h))
    d = ImageDraw.Draw(g)
    y0, y1 = bbox[1], bbox[3]
    for y in range(h):
        f = min(1, max(0, (y - y0) / max(1, y1 - y0))) ** 1.4
        d.line([(0, y), (w, y)], fill=tuple(int(top[i] + (bottom[i] - top[i]) * f) for i in range(3)))
    return g


def glow_sprite(mask, fill, glow_color, radius, glow_alpha):
    """RGBA sprite: `fill` (colour or image) through `mask`, over a blurred
    glow of `glow_color`."""
    w, h = mask.size
    glow = mask.filter(ImageFilter.GaussianBlur(radius)).point(lambda v: int(v * glow_alpha))
    out = Image.new('RGBA', (w, h), glow_color + (0,))
    out.putalpha(glow)
    body = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    src = fill if isinstance(fill, Image.Image) else Image.new('RGB', (w, h), fill)
    body.paste(src, (0, 0), mask)
    body.putalpha(mask)
    return Image.alpha_composite(out, body)


def crop_alpha(img, pad=2):
    bb = img.getchannel('A').getbbox()
    bb = (max(0, bb[0] - pad), max(0, bb[1] - pad), min(img.width, bb[2] + pad), min(img.height, bb[3] + pad))
    return img.crop(bb), bb


def even(v):
    return int(v) // 2 * 2


def logo_sprite(size, cursor=False):
    """MINUS in VT323, white->red, red glow. Returns (sprite, text bbox in sprite)."""
    m = text_mask('MINUS', vt(size), pad=60)
    bb = m.getbbox()
    spr = glow_sprite(m, gradient(m.size, bb, (255, 255, 255), RED), RED, size * 0.09, 0.45)
    return spr, bb


def cursor_sprite(w, h, radius=14):
    pad = radius * 2
    m = Image.new('L', (w + 2 * pad, h + 2 * pad), 0)
    ImageDraw.Draw(m).rectangle((pad, pad, pad + w - 1, pad + h - 1), fill=255)
    return glow_sprite(m, GREEN, GREEN, radius, 0.6), pad


def glitch(img, slices, shift_r=9, shift_b=-7):
    """Glitch frame: red/blue channels split, horizontal slices shifted."""
    r, g, b, a = img.split()
    r = ImageChops.offset(r, shift_r, 0)
    b = ImageChops.offset(b, shift_b, 0)
    a2 = ImageChops.lighter(a, ImageChops.lighter(ImageChops.offset(a, shift_r, 0), ImageChops.offset(a, shift_b, 0)))
    out = Image.merge('RGBA', (r, g, b, a2))
    for y_frac, h_frac, dx in slices:
        y0 = int(out.height * y_frac)
        hh = max(2, int(out.height * h_frac))
        band = out.crop((0, y0, out.width, y0 + hh))
        out.paste(ImageChops.offset(band, dx, 0), (0, y0))
    return out


def save(img, name):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)


# ---------------------------------------------------------------- boot splash

def render_splash(layout):
    P = 'plymouth/'
    bg = background()
    d = ImageDraw.Draw(bg)

    # Segmented bar track (unlit segments + brackets) is part of the background.
    bar = layout['splash']['bar']
    x0, cy, width, n = bar['x'], bar['cy'], bar['width'], bar['segments']
    seg_w = width / n
    f = vt(64)
    d.text((x0 - 34, cy - 36), '[', font=f, fill=GRAY)
    d.text((x0 + width + 10, cy - 36), ']', font=f, fill=GRAY)
    for i in range(n):
        sx, ex = int(x0 + i * seg_w + 3), int(x0 + (i + 1) * seg_w - 3)
        d.rectangle((sx, cy - 14, ex, cy + 14), fill=(0, 46, 14))
    save(scanlines(bg), P + 'background.png')

    # Lit segment with its glow.
    sw, sh = int(seg_w) - 6, 28
    seg, pad = cursor_sprite(sw, sh, radius=10)
    save(seg, P + 'segment.png')
    bar['segment_w'] = round(seg_w, 3)
    bar['segment_pad'] = pad

    # Logo + glitch frames.
    lg = layout['splash']['logo']
    logo, bb = logo_sprite(lg['size'])
    lx = (W - logo.width) // 2
    ly = lg['cy'] - (bb[1] + bb[3]) // 2
    save(scanlines(logo, ly), P + 'logo.png')
    lg.update(x=lx, y=ly)
    for i, sl in enumerate(([(0.30, 0.10, 38), (0.52, 0.05, -52)],
                            [(0.40, 0.14, -30), (0.70, 0.06, 44)],
                            [(0.25, 0.06, 60), (0.60, 0.12, -24), (0.80, 0.04, 18)]), 1):
        save(scanlines(glitch(logo, sl), ly), P + f'logo_glitch{i}.png')

    # Blinking cursor right of the logo.
    cw, ch = int(lg['size'] * 0.32), int(lg['size'] * 0.62)
    cur, cpad = cursor_sprite(cw, ch)
    cx = lx + bb[2] + int(lg['size'] * 0.08) - cpad
    cyy = ly + bb[3] - ch - cpad
    save(cur, P + 'cursor.png')
    layout['splash']['cursor'] = {'x': cx, 'y': cyy}

    # Percentage digits (VT323 is monospaced).
    pct = layout['splash']['percent']
    f = vt(64)
    for ch_ in '0123456789%':
        m = Image.new('L', (40, 80), 0)
        ImageDraw.Draw(m).text((0, 0), ch_, font=f, fill=255)
        spr = Image.new('RGBA', m.size, GREEN + (0,))
        spr.putalpha(m)
        save(spr, P + ('digit_pct.png' if ch_ == '%' else f'digit_{ch_}.png'))
    pct['advance'] = int(round(f.getlength('0')))
    pct.update(x=x0 + width + 50, y=cy - 36)


# ---------------------------------------------------------------- NO SIGNAL

def render_no_signal(layout):
    ns = layout['no_signal']
    base = background()
    wm, wbb = logo_sprite(64)
    wm = wm.crop((wbb[0] - 6, wbb[1] - 6, wbb[2] + 6, wbb[3] + 6))
    base.paste(wm, (70, 40), wm)
    save(scanlines(base), 'no_signal_background.png')

    # The bouncing block: NO SIGNAL, the waiting line with its cursor, a hint.
    big = text_mask('NO SIGNAL', vt(ns['title_size']), pad=60)
    title = glow_sprite(big, (245, 245, 245), RED, 30, 0.55)
    sub_f, hint_f = plex(34), plex(24)
    sub, hint = 'waiting for HDMI input', 'check the source is on  ·  try another HDMI cable'
    tmp = ImageDraw.Draw(Image.new('L', (1, 1)))
    sub_w = 40 + tmp.textlength(sub, font=sub_f) + 12 + 20
    hint_w = tmp.textlength(hint, font=hint_f)
    bw = even(max(title.width, sub_w + 60, hint_w + 60))
    title_y = 0
    sub_y = title_y + title.height - 40
    hint_y = sub_y + 80
    bh = even(hint_y + 60)

    def block(cursor_on, glitchy=False):
        blk = Image.new('RGBA', (bw, bh), (0, 0, 0, 0))
        t = title
        if glitchy:
            t = glitch(title, [(0.35, 0.12, 40), (0.6, 0.08, -48)], 12, -10)
        blk.alpha_composite(t, ((bw - t.width) // 2, title_y))
        d = ImageDraw.Draw(blk)
        sx = (bw - sub_w) / 2
        d.text((sx, sub_y), '>', font=sub_f, fill=GREEN + (255,))
        d.text((sx + 40, sub_y), sub, font=sub_f, fill=GRAY + (255,))
        if cursor_on:
            cx = sx + 40 + tmp.textlength(sub, font=sub_f) + 12
            d.rectangle((cx, sub_y + 4, cx + 20, sub_y + 44), fill=GREEN + (255,))
        d.text(((bw - hint_w) / 2, hint_y), hint, font=hint_f, fill=DIM + (255,))
        return blk

    save(block(True), 'no_signal_block.png')
    save(block(False), 'no_signal_block_nocursor.png')
    save(block(True, glitchy=True), 'no_signal_block_glitch.png')
    ns.update(block_w=bw, block_h=bh, wordmark={'x': 70, 'y': 40})


# ---------------------------------------------------------------- INITIALIZING

def render_initializing(layout):
    it = layout['initializing']
    base = background()
    logo, bb = logo_sprite(it['logo_size'])
    lx = (W - logo.width) // 2
    ly = it['logo_cy'] - (bb[1] + bb[3]) // 2
    base.paste(logo, (lx, ly), logo)
    big = text_mask('INITIALIZING', vt(it['title_size']), pad=60)
    title = glow_sprite(big, (235, 235, 235), (255, 255, 255), 20, 0.25)
    tbb = big.getbbox()
    tx = (W - title.width) // 2
    ty = it['title_cy'] - (tbb[1] + tbb[3]) // 2
    base.paste(title, (tx, ty), title)
    save(scanlines(base), 'initializing_background.png')
    cw, ch = 52, 104
    cur, cpad = cursor_sprite(cw, ch, radius=12)
    save(cur, 'initializing_cursor.png')
    it['cursor'] = {'x': even(tx + tbb[2] + 18 - cpad), 'y': even(ty + tbb[3] - ch - cpad)}


def main():
    layout = {
        'size': [W, H],
        'splash': {
            'logo': {'size': 300, 'cy': 400},
            'bar': {'x': 580, 'cy': 780, 'width': 760, 'segments': 40},
            'percent': {},
            'status': {'x': 546, 'y': 836, 'size': 26, 'color': [0, 150, 40]},
        },
        'no_signal': {'title_size': 250},
        'initializing': {
            'logo_size': 150, 'logo_cy': 210, 'title_size': 170, 'title_cy': 470,
            'lines': {'x': 560, 'y': 660, 'step': 48, 'size': 30, 'max': 7},
        },
        'colors': {'green': list(GREEN), 'red': list(RED), 'gray': list(GRAY), 'dim': list(DIM)},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    render_splash(layout)
    render_no_signal(layout)
    render_initializing(layout)
    (OUT / 'layout.json').write_text(json.dumps(layout, indent=2) + '\n')
    print('wrote', len(list(OUT.rglob('*.png'))), 'images + layout.json to', OUT.relative_to(REPO))


if __name__ == '__main__':
    main()
