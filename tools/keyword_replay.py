#!/usr/bin/env python3
"""Replay logged OCR frames through two versions of the keyword rules.

Every OCR read Minus logs as "  All texts: [...]". This feeds each logged
frame to PaddleOCR.check_ad_keywords from a base git ref (default main) and
from the working tree, and prints the frames whose matches differ, with
whether the frame was inside a long block (>= 15 s, almost always a real ad)
or not. Use it before changing a keyword rule:

    sudo journalctl -u minus --since -2d -o short-iso > /tmp/j.log   # on the box
    python3 tools/keyword_replay.py /tmp/j.log            # here, or on the box
    python3 tools/keyword_replay.py j.log.gz --base v1.4 --summary

Needs no NPU: rknnlite and cv2 are stubbed, only the text rules run.
"""

import argparse
import ast
import datetime as dt
import gzip
import importlib.util
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINE_RE = re.compile(r'(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \[\w\] (.*)')
LONG_BLOCK_S = 15.0


def _stub_npu_modules():
    for name in ('rknnlite', 'rknnlite.api', 'cv2'):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules['rknnlite.api'].RKNNLite = object


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PaddleOCR


def _read_log(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    frames, blocks, start = [], [], None
    with opener(path, 'rt', errors='replace') as f:
        for line in f:
            m = LINE_RE.search(line)
            if not m:
                continue
            t = dt.datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S')
            msg = m.group(2)
            if msg.startswith('  All texts: '):
                try:
                    frames.append((t, ast.literal_eval(msg[len('  All texts: '):])))
                except (ValueError, SyntaxError):
                    pass
            elif msg.startswith('AD BLOCKING STARTED'):
                start = t
            elif msg.startswith('AD BLOCKING ENDED') and start:
                blocks.append((start, t))
                start = None
    return frames, blocks


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('log', help='journal text (optionally .gz) with the "All texts" lines')
    ap.add_argument('--base', default='main', help='git ref for the old rules (default main)')
    ap.add_argument('--summary', action='store_true', help='counts only')
    args = ap.parse_args()

    _stub_npu_modules()
    with tempfile.TemporaryDirectory() as tmp:
        old_src = Path(tmp) / 'ocr_base.py'
        old_src.write_text(subprocess.run(
            ['git', '-C', str(ROOT), 'show', f'{args.base}:src/ocr.py'],
            check=True, capture_output=True, text=True).stdout)
        old = _load('ocr_base', old_src)
    new = _load('ocr_new', ROOT / 'src' / 'ocr.py')

    frames, blocks = _read_log(args.log)
    long_blocks = [(a, b) for a, b in blocks if (b - a).total_seconds() >= LONG_BLOCK_S]
    counts = {}
    for t, texts in frames:
        res = [{'text': x} for x in texts]
        before = [k for k, _ in old.check_ad_keywords(res)[1]]
        after = [k for k, _ in new.check_ad_keywords(res)[1]]
        if before == after:
            continue
        where = 'in a long block' if any(a <= t <= b for a, b in long_blocks) else 'outside'
        gained = sorted(set(after) - set(before))
        lost = sorted(set(before) - set(after))
        key = (where, tuple(lost), tuple(gained))
        counts[key] = counts.get(key, 0) + 1
        if not args.summary:
            print(f'{t}  {where:15}  -{lost} +{gained}  {texts[:8]}')

    print(f'\n{len(frames)} frames, {sum(counts.values())} changed')
    for (where, lost, gained), n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f'{n:6}  {where:15}  -{list(lost)} +{list(gained)}')


if __name__ == '__main__':
    main()
