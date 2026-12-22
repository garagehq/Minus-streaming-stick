#!/usr/bin/env python3
"""Measure how the picture on the HDMI input was encoded, to test whether ads
differ from programmes (experiment, Dec 2026).

The source always outputs one fixed mode (3840x2160 on minus), so an ad made
at 1080p or 30 fps is scaled and frame-repeated by the streaming device before
it reaches us. Both leave traces in the picture:

- Cadence. ustreamer captures at a fixed rate (30 fps by default) and sends
  every capture on /stream, repeats included. Comparing consecutive frames
  (decoded at 1/8 scale, which averages out the source's dither) over a
  second or two gives the share of repeats: ~0 for 30/60 fps content, ~0.2 for 24 fps
  (3:2 pulldown sampled at 30), 1.0 for a still screen.
- Detail. A 1080p picture upscaled to 4K has almost no energy in the top
  octave of spatial frequencies. `hf_top` is the power in 0.5-1.0 of Nyquist
  over the power in 0.25-0.5, on a windowed 1024x1024 patch from the middle
  of the frame (away from player UI, which the device draws at full
  resolution). `hf_mid` is 0.25-0.5 over 0.125-0.25 (720p and lower).

Writes one JSON line per sample. Runs beside Minus, read-only; at 4K a
sample costs ~0.3 s of one core.

    python3 tools/encoding_probe.py --interval 3 --out /tmp/enc.jsonl
"""

import argparse
import json
import re
import socket
import sys
import time
import urllib.request
from datetime import datetime, timezone

import numpy as np

BOUNDARY = b'--boundarydonotcross'
HDR_RE = re.compile(rb'(X-UStreamer-[\w-]+): ([^\r\n]+)')


def read_stream(seconds, host='127.0.0.1', port=9090):
    """(thumb, grab_time, width, height) of each frame /stream sends in `seconds`.

    thumb is the frame decoded at 1/8 scale in the JPEG's DCT domain (cheap):
    the source dithers its output, so a repeated picture is not always the
    same bytes, but at 1/8 scale the dither averages out."""
    out = []
    buf = b''
    t0 = time.monotonic()
    with socket.create_connection((host, port), timeout=3) as s:
        s.sendall(b'GET /stream?extra_headers=1 HTTP/1.0\r\n\r\n')
        while time.monotonic() - t0 < seconds:
            c = s.recv(1 << 20)
            if not c:
                break
            buf += c
            # Hash complete parts as they arrive so memory stays bounded.
            parts = buf.split(BOUNDARY)
            buf = BOUNDARY + parts[-1] if len(parts) > 1 else buf
            for part in parts[1:-1]:
                frame = _parse_part(part)
                if frame:
                    out.append(frame)
    return out


def _parse_part(part):
    head, _, body = part.partition(b'\r\n\r\n')
    if not body.startswith(b'\xff\xd8'):
        return None
    end = body.rfind(b'\xff\xd9')
    if end < 0:
        return None
    import cv2
    thumb = cv2.imdecode(np.frombuffer(body[:end + 2], np.uint8),
                         cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if thumb is None:
        return None
    hd = dict(HDR_RE.findall(head))
    try:
        grab = float(hd.get(b'X-UStreamer-Grab-Time', b'0'))
        w = int(hd.get(b'X-UStreamer-Width', b'0'))
        h = int(hd.get(b'X-UStreamer-Height', b'0'))
    except ValueError:
        grab, w, h = 0.0, 0, 0
    return thumb.astype(np.int16), grab, w, h


REPEAT_MAD = 0.5     # mean |difference| in grey levels at 1/8 scale


def cadence(frames):
    """Share of captures that repeat the previous one, and the repeat pattern."""
    thumbs = [f[0] for f in frames]
    if len(thumbs) < 3:
        return None
    mad = [float(np.abs(a - b).mean()) for a, b in zip(thumbs, thumbs[1:])]
    rep = [int(m < REPEAT_MAD) for m in mad]
    deltas = [round((b[1] - a[1]) * 1000) for a, b in zip(frames, frames[1:])]
    capture_ms = float(np.median(deltas)) if deltas else None
    ratio = sum(rep) / len(rep)
    return {
        # New pictures per second: the capture rate times the share of
        # captures that are not repeats (24 fps content reads ~24 at either
        # capture rate; 60 fps content reads ~30 at a 30 fps capture).
        'src_fps': round(1000.0 / capture_ms * (1 - ratio), 1) if capture_ms else None,
        'frames': len(thumbs),
        'mad_median': round(float(np.median(mad)), 3),
        'repeat_ratio': round(ratio, 3),
        'pattern': ''.join('r' if r else '.' for r in rep[:40]),
        'capture_ms': capture_ms,
        'width': frames[-1][2], 'height': frames[-1][3],
    }


def _band_power(power, r, lo, hi):
    m = (r >= lo) & (r < hi)
    return float(power[m].mean()) if m.any() else 0.0


def detail(gray, patch=1024):
    """Spatial-frequency band ratios on the middle of a greyscale frame."""
    h, w = gray.shape
    p = min(patch, h // 2 * 2, w // 2 * 2)
    y0, x0 = (h - p) // 2, (w - p) // 2
    a = gray[y0:y0 + p, x0:x0 + p].astype(np.float32)
    if a.std() < 4.0:                       # flat or black: no information
        return {'flat': True, 'std': round(float(a.std()), 2)}
    a -= a.mean()
    win = np.hanning(p).astype(np.float32)
    a *= win[:, None] * win[None, :]
    power = np.abs(np.fft.rfft2(a)) ** 2
    fy = np.fft.fftfreq(p)[:, None] * 2      # in units of Nyquist
    fx = np.fft.rfftfreq(p)[None, :] * 2
    r = np.sqrt(fy ** 2 + fx ** 2)
    b2 = _band_power(power, r, 0.125, 0.25)
    b3 = _band_power(power, r, 0.25, 0.5)
    b4 = _band_power(power, r, 0.5, 1.0)
    return {
        'flat': False,
        'std': round(float(gray.std()), 2),
        'hf_top': round(b4 / b3, 5) if b3 else None,
        'hf_mid': round(b3 / b2, 5) if b2 else None,
        'size': f'{w}x{h}',
    }


def raw_frame_gray(port=9090):
    import cv2
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/snapshot/raw', timeout=5) as r:
        data = np.frombuffer(r.read(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def sample(stream_s=2.0, port=9090):
    rec = {'t': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S.%f')[:-4]}
    try:
        rec['cadence'] = cadence(read_stream(stream_s, port=port))
    except OSError as e:
        rec['cadence_error'] = str(e)
    try:
        g = raw_frame_gray(port)
        if g is not None:
            rec['detail'] = detail(g)
    except Exception as e:                    # noqa: BLE001 - keep sampling
        rec['detail_error'] = str(e)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--interval', type=float, default=3.0)
    ap.add_argument('--stream-seconds', type=float, default=2.0)
    ap.add_argument('--duration', type=float, default=0, help='seconds, 0 = forever')
    ap.add_argument('--out', default='-')
    ap.add_argument('--port', type=int, default=9090)
    args = ap.parse_args()
    out = sys.stdout if args.out == '-' else open(args.out, 'a', buffering=1)
    end = time.monotonic() + args.duration if args.duration else None
    while end is None or time.monotonic() < end:
        t0 = time.monotonic()
        out.write(json.dumps(sample(args.stream_seconds, args.port)) + '\n')
        time.sleep(max(0.0, args.interval - (time.monotonic() - t0)))


if __name__ == '__main__':
    main()
