#!/usr/bin/env python3
"""Label encoding_probe.py samples with what Minus saw, and compare ads with
programmes (experiment, Dec 2026).

Each probe sample is labelled from the journal:
  ad       Minus had a block on (AD BLOCKING STARTED..ENDED; logged even with
           --no-blocking), or d1 said yes with p >= 0.9 within 2 s
  content  no block, and d1 said no with p <= 0.1 within 2 s
  (other samples are left out)

    sudo journalctl -u minus --since "2026-12-21 17:00" -o cat > j.log
    python3 tools/encoding_analyze.py enc.jsonl j.log [--timeline]
"""

import argparse
import bisect
import json
import re
import statistics
from datetime import datetime

TS_RE = re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)')
D1_WORD_RE = re.compile(r'"(Yes|No) \(p=([0-9.]+)\)"')


def _ts(s):
    return datetime.strptime(s[:19], '%Y-%m-%d %H:%M:%S').timestamp()


def read_journal(path):
    d1, blocks, start = [], [], None
    with open(path, errors='replace') as f:
        for line in f:
            m = TS_RE.match(line)
            if not m:
                continue
            t = _ts(m.group(1))
            w = D1_WORD_RE.search(line) if 'd1 #' in line else None
            if w:
                d1.append((t, float(w.group(2))))      # p is P(ad) either way
            elif 'AD BLOCKING STARTED' in line:
                start = t
            elif 'AD BLOCKING ENDED' in line and start is not None:
                blocks.append((start, t))
                start = None
    if start is not None:
        blocks.append((start, float('inf')))
    d1.sort()
    return d1, blocks


def d1_near(d1, t, window=2.0):
    i = bisect.bisect_left(d1, (t - window,))
    near = [p for (tt, p) in d1[i:] if tt <= t + window]
    return max(near) if near else None


def label(t, d1, blocks):
    if any(a <= t <= b for a, b in blocks):
        return 'ad'
    p = d1_near(d1, t)
    if p is None:
        return None
    if p >= 0.9:
        return 'ad'
    if p <= 0.1:
        return 'content'
    return None


def summary(values):
    values = [v for v in values if v is not None]
    if not values:
        return 'n=0'
    q = statistics.quantiles(values, n=4) if len(values) >= 4 else [min(values)] * 3
    return (f'n={len(values):4}  median={statistics.median(values):.3f}  '
            f'IQR={q[0]:.3f}-{q[2]:.3f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('probe')
    ap.add_argument('journal')
    ap.add_argument('--timeline', action='store_true')
    args = ap.parse_args()

    d1, blocks = read_journal(args.journal)
    rows = []
    with open(args.probe) as f:
        for line in f:
            r = json.loads(line)
            t = _ts(r['t'])
            c = r.get('cadence') or {}
            d = r.get('detail') or {}
            rows.append((t, r['t'], label(t, d1, blocks), c.get('repeat_ratio'),
                         c.get('pattern', ''), c.get('mad_median'),
                         None if d.get('flat') else d.get('hf_top'),
                         None if d.get('flat') else d.get('hf_mid'), d1_near(d1, t)))

    if args.timeline:
        for t, ts, lab, rr, pat, mad, top, mid, p in rows:
            ps = f'{p:.2f}' if p is not None else '  - '
            print(f'{ts[11:19]} {lab or "-":8} d1={ps} rep={rr} hf_top={top} '
                  f'hf_mid={mid} mad={mad} {pat[:30]}')
        print()

    # A still screen (repeat ratio ~1) says nothing about the frame rate.
    moving = [r for r in rows if r[3] is not None and r[3] < 0.9]
    for lab in ('content', 'ad'):
        sel = [r for r in rows if r[2] == lab]
        mov = [r for r in moving if r[2] == lab]
        print(f'{lab:8} repeat_ratio (moving)  {summary([r[3] for r in mov])}')
        print(f'{"":8} share ~24fps (0.12-0.28) '
              f'{sum(1 for r in mov if 0.12 <= r[3] <= 0.28)}/{len(mov)}  '
              f'~30/60fps (<0.05) {sum(1 for r in mov if r[3] < 0.05)}/{len(mov)}')
        print(f'{"":8} hf_top                  {summary([r[6] for r in sel])}')
        print(f'{"":8} hf_mid                  {summary([r[7] for r in sel])}')


if __name__ == '__main__':
    main()
