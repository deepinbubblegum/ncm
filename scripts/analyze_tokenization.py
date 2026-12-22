#!/usr/bin/env python
"""Measure how well the BPE segmentation lines up with Thai word boundaries (newmm) and how it splits identifiers.

Compares the current BPE (A) against the same merges applied word by word after pythainlp newmm
segmentation (B). B needs no BPE retraining, so its chars/token is a conservative estimate.
newmm itself is not ground truth: treat boundary numbers as approximate.

  python scripts/analyze_tokenization.py --bpe-dir <assembled_dir> --pairs data/.../val_pairs.pt \
      --bench eval_data/humaneval_th/humaneval_th.jsonl --out tok_report.json
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
from pathlib import Path

import regex as re
import torch

from scripts.eval_thai_code import _load_bpe_from_dir

THAI_RUN = re.compile(r"[\u0E01-\u0E4F]+")
# Above/below vowels and tone marks: a token starting with one of these is a fragment.
THAI_COMBINING = set(chr(c) for c in [0x0E31, *range(0x0E34, 0x0E3B), *range(0x0E47, 0x0E4F)])
IDENT = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


def token_bytes(tok, text: str) -> list[bytes]:
    return [tok.vocab[i] for i in tok.encode(text)]


def thai_run_stats(tok, run: str, word_tokenize) -> dict:
    """Stats for one Thai run (all chars are 3 UTF-8 bytes)."""
    toks = token_bytes(tok, run)
    words = [w for w in word_tokenize(run, engine="newmm", keep_whitespace=False) if w]
    bounds, pos = set(), 0
    for w in words[:-1]:
        pos += len(w)
        bounds.add(pos * 3)
    n_cross = n_comb = n_partial = 0
    off = 0
    for b in toks:
        s, e = off, off + len(b)
        if s % 3 or e % 3:
            n_partial += 1
        elif run[s // 3] in THAI_COMBINING:
            n_comb += 1
        if any(s < x < e for x in bounds):
            n_cross += 1
        off = e
    n_b = sum(len(tok.encode(w)) for w in words)
    return {"chars": len(run), "tok_a": len(toks), "tok_b": n_b, "cross": n_cross, "comb": n_comb, "partial": n_partial,
            "words": len(words)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bpe-dir", required=True)
    ap.add_argument("--pairs", required=True, help="val_pairs.pt (prefix_ids/target_ids)")
    ap.add_argument("--bench", default="eval_data/humaneval_th/humaneval_th.jsonl")
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from pythainlp.tokenize import word_tokenize

    tok = _load_bpe_from_dir(Path(args.bpe_dir), args.vocab_size)
    pairs = torch.load(args.pairs, weights_only=False)
    texts = []
    for key in ("prefix_ids", "target_ids"):
        for row in pairs[key].tolist():
            texts.append(tok.decode([i for i in row if i > 7]))
    bench = [json.loads(l) for l in Path(args.bench).read_text(encoding="utf-8").splitlines() if l.strip()]
    texts += [b["prompt"] for b in bench]

    agg = {"chars": 0, "tok_a": 0, "tok_b": 0, "cross": 0, "comb": 0, "partial": 0, "words": 0}
    for t in texts:
        for m in THAI_RUN.finditer(t):
            st = thai_run_stats(tok, m.group(0), word_tokenize)
            for k in agg:
                agg[k] += st[k]
    thai = {
        "thai_chars": agg["chars"],
        "A_chars_per_token": round(agg["chars"] / max(agg["tok_a"], 1), 3),
        "B_chars_per_token": round(agg["chars"] / max(agg["tok_b"], 1), 3),
        "A_tokens_per_word": round(agg["tok_a"] / max(agg["words"], 1), 3),
        "B_tokens_per_word": round(agg["tok_b"] / max(agg["words"], 1), 3),
        "A_pct_cross_word": round(100 * agg["cross"] / max(agg["tok_a"], 1), 2),
        "A_pct_start_combining": round(100 * agg["comb"] / max(agg["tok_a"], 1), 2),
        "A_pct_partial_utf8": round(100 * agg["partial"] / max(agg["tok_a"], 1), 2),
    }

    code_src = [b["prompt"] + b["canonical_solution"] for b in bench]
    snake, plain = [], []
    for src in code_src:
        for ident in set(IDENT.findall(src)):
            n = len(tok.encode(" " + ident))
            (snake if "_" in ident.strip("_") else plain).append(n)
    code = {
        "snake_idents": len(snake),
        "snake_tokens_per_ident": round(sum(snake) / max(len(snake), 1), 3),
        "plain_idents": len(plain),
        "plain_tokens_per_ident": round(sum(plain) / max(len(plain), 1), 3),
    }
    report = {"n_texts": len(texts), "thai": thai, "code": code}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
