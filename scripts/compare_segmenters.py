#!/usr/bin/env python
"""Compare Thai word segmenters with a gold-free error proxy (no labelled data needed).

A segment is DEFINITELY wrong if it starts with a combining vowel/tone mark (those attach to the previous
consonant) or ends with a leading vowel (เ แ โ ใ ไ need the consonant that follows). Counting these gives a lower
bound on errors, comparable across engines. Also reports speed (chars/s) and agreement with newmm.

  python scripts/compare_segmenters.py --docs outputs/tokcand/docs_val_600.jsonl --engines newmm,attacut,deepcut
"""
import argparse
import json
import time
from pathlib import Path

import regex as re

THAI_RUN = re.compile(r"[\u0E01-\u0E4F]+")
COMBINING = set(chr(c) for c in [0x0E31, *range(0x0E34, 0x0E3B), *range(0x0E47, 0x0E4F)])
LEADING = set("เแโใไ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True, help="jsonl with {'t': text}")
    ap.add_argument("--engines", default="newmm")
    ap.add_argument("--max-runs", type=int, default=20000)
    args = ap.parse_args()
    from pythainlp.tokenize import word_tokenize

    runs = []
    for line in Path(args.docs).read_text(encoding="utf-8").splitlines():
        runs += THAI_RUN.findall(json.loads(line)["t"])
        if len(runs) >= args.max_runs:
            break
    runs = runs[: args.max_runs]
    chars = sum(map(len, runs))
    base_cuts = None
    print(f"{len(runs)} Thai runs, {chars} chars")
    for eng in args.engines.split(","):
        try:
            t0 = time.perf_counter()
            segs = [[w for w in word_tokenize(r, engine=eng, keep_whitespace=False) if w] for r in runs]
            dt = time.perf_counter() - t0
        except Exception as e:  # engine not installed here
            print(f"{eng}: unavailable ({type(e).__name__}: {str(e)[:80]})")
            continue
        words = [w for s in segs for w in s]
        bad = sum(1 for w in words if w[0] in COMBINING or w[-1] in LEADING)
        cuts = [set(__import__("itertools").accumulate(len(w) for w in s[:-1])) for s in segs]
        if base_cuts is None:
            base_cuts, agree = cuts, 100.0
        else:
            tot = sum(len(a | b) for a, b in zip(base_cuts, cuts)) or 1
            agree = 100 * sum(len(a & b) for a, b in zip(base_cuts, cuts)) / tot
        print(f"{eng}: words={len(words)} impossible_segments={bad} ({100 * bad / max(len(words), 1):.3f}%) "
              f"chars/s={chars / dt:,.0f} boundary_jaccard_vs_first={agree:.1f}%")


if __name__ == "__main__":
    main()
