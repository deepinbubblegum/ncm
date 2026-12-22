#!/usr/bin/env python
"""Offline analysis of generator token errors saved by diag_generator_levels.py --save-ids.

Q2: are errors concentrated on fragment tokens (Thai pieces that cross or split newmm words, tokens that
    start with a Thai combining mark, partial UTF-8, snake_case pieces) vs whole words?
Q3: is the correct token (or the whole word it belongs to) present in the prompt, i.e. could copying fix it?

  python scripts/analyze_copy_errors.py --diag-json he164_nodoc.json --bpe-dir <assembled_dir> [--sft-pairs train_pairs.pt]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
from collections import Counter
from pathlib import Path

import regex as re

from scripts.eval_thai_code import _load_bpe_from_dir

THAI_RUN = re.compile(r"[\u0E01-\u0E4F]+")
THAI_COMBINING = set(chr(c) for c in [0x0E31, *range(0x0E34, 0x0E3B), *range(0x0E47, 0x0E4F)])
LATIN_WORD = re.compile(r"^[A-Za-z0-9]+$")
FRAGMENT = {"thai_cross", "thai_sub", "thai_comb", "partial_utf8", "snake_piece"}
WHOLE = {"thai_word", "latin_word"}
CONTENT = FRAGMENT | WHOLE


def classify(tok, ids: list[int], word_tokenize) -> tuple[list[str], list[str]]:
    """Per-position class and the surface 'word' each position belongs to (for the copy check)."""
    vb = [tok.vocab[i] for i in ids]
    starts, off = [], 0
    for b in vb:
        starts.append(off)
        off += len(b)
    raw = b"".join(vb)
    text = raw.decode("utf-8", errors="replace")
    # byte offset of every char boundary
    char_byte = [0]
    for ch in text:
        char_byte.append(char_byte[-1] + len(ch.encode("utf-8")))
    valid = char_byte[-1] == len(raw)
    char_bounds = set(char_byte) if valid else set()
    # newmm word spans (byte offsets) inside Thai runs
    word_spans = []
    if valid:
        for m in THAI_RUN.finditer(text):
            c = m.start()
            for w in word_tokenize(m.group(0), engine="newmm", keep_whitespace=False):
                word_spans.append((char_byte[c], char_byte[c + len(w)], w))
                c += len(w)
    bound_set = {s for s, _, _ in word_spans} | {e for _, e, _ in word_spans}

    classes, words = [], []
    for k, i in enumerate(ids):
        b = vb[k]
        s, e = starts[k], starts[k] + len(b)
        st = b.decode("utf-8", errors="replace").strip()
        if i <= 7:
            classes.append("special"); words.append(""); continue
        if valid and (s not in char_bounds or e not in char_bounds):
            classes.append("partial_utf8"); words.append(""); continue
        if st and all(THAI_RUN.fullmatch(ch) for ch in st):
            inner = [x for x in bound_set if s < x < e]
            # first Thai char of the token (skip a leading space)
            lead = st[0]
            w = next((ww for ws, we, ww in word_spans if ws <= s + (len(b) - len(b.lstrip(b" "))) < we), st)
            words.append(w)
            if lead in THAI_COMBINING:
                classes.append("thai_comb")
            elif inner:
                classes.append("thai_cross")
            elif (s + (len(b) - len(b.lstrip(b" "))) in bound_set) and (e in bound_set):
                classes.append("thai_word")
            else:
                classes.append("thai_sub")
            continue
        if st and LATIN_WORD.match(st):
            prev = vb[k - 1].decode("utf-8", "replace") if k > 0 else ""
            nxt = vb[k + 1].decode("utf-8", "replace") if k + 1 < len(vb) else ""
            # whole identifier: extend over neighbours joined without whitespace by letters/digits/_
            a = k
            while a > 0 and not vb[a].startswith(b" ") and re.match(rb"^[A-Za-z0-9_]+$", vb[a - 1].strip()) and not vb[a - 1].endswith(b" "):
                a -= 1
            z = k
            while z + 1 < len(vb) and re.match(rb"^[A-Za-z0-9_]+$", vb[z + 1]):
                z += 1
            words.append(b"".join(vb[a : z + 1]).decode("utf-8", "replace").strip())
            classes.append("snake_piece" if prev.endswith("_") or nxt.startswith("_") else "latin_word")
            continue
        classes.append("syntax_space"); words.append(st)
    return classes, words


def analyze_k(tok, ids_rep: dict, k: str, word_tokenize) -> dict:
    clean_all = ids_rep["clean_ids"]
    clean_fail = set(ids_rep["clean_failures"].keys())
    pred_all = ids_rep["mode_b"][k]["pred_ids"]
    pred_fail = set(ids_rep["mode_b"][k]["failures"].keys())
    probs = ids_rep["probs"]

    tot, err = Counter(), Counter()
    in_tok = in_word = n_content_err = 0
    ceil_lenient = ceil_strict = n_regressed = 0
    for idx, (c_ids, p_ids, pr) in enumerate(zip(clean_all, pred_all, probs)):
        pid = str(pr["id"] if pr["id"] is not None else idx)
        classes, words = classify(tok, c_ids, word_tokenize)
        prompt_toks = {tok.vocab[i].decode("utf-8", "replace").strip() for i in tok.encode(pr["prompt"])}
        prompt_text = pr["prompt"]
        n = min(len(c_ids), len(p_ids))
        item_content_ok = True
        item_noncontent_err = len(c_ids) != len(p_ids)
        for j in range(len(c_ids)):
            cl = classes[j]
            if cl == "special":
                continue
            tot[cl] += 1
            if j < n and c_ids[j] == p_ids[j]:
                continue
            err[cl] += 1
            if cl in CONTENT:
                n_content_err += 1
                st = tok.vocab[c_ids[j]].decode("utf-8", "replace").strip()
                a = st in prompt_toks
                b = bool(words[j]) and words[j] in prompt_text
                in_tok += a
                in_word += a or b
                if not (a or b):
                    item_content_ok = False
            else:
                item_noncontent_err = True
        if pid not in clean_fail and pid in pred_fail:
            n_regressed += 1
            ceil_lenient += item_content_ok
            ceil_strict += item_content_ok and not item_noncontent_err

    rate = {c: round(err[c] / tot[c], 4) if tot[c] else None for c in sorted(tot)}
    frag_t, frag_e = sum(tot[c] for c in FRAGMENT), sum(err[c] for c in FRAGMENT)
    whole_t, whole_e = sum(tot[c] for c in WHOLE), sum(err[c] for c in WHOLE)
    frag_rate = frag_e / max(frag_t, 1)
    whole_rate = whole_e / max(whole_t, 1)
    content_err = frag_e + whole_e
    return {
        "tokens": dict(tot), "errors": dict(err), "error_rate": rate,
        "fragment": {"tokens": frag_t, "errors": frag_e, "rate": round(frag_rate, 4)},
        "whole": {"tokens": whole_t, "errors": whole_e, "rate": round(whole_rate, 4)},
        "fragment_over_whole": round(frag_rate / whole_rate, 3) if whole_rate else None,
        "fragment_share_of_content_errors": round(frag_e / max(content_err, 1), 4),
        "copy": {
            "content_errors": n_content_err,
            "pct_token_in_prompt": round(100 * in_tok / max(n_content_err, 1), 2),
            "pct_token_or_word_in_prompt": round(100 * in_word / max(n_content_err, 1), 2),
            "regressed_items": n_regressed,
            "ceiling_items_content_only": ceil_lenient,
            "ceiling_items_strict": ceil_strict,
        },
    }


def sft_docstring_share(tok, pairs_path: str) -> dict:
    import torch
    pairs = torch.load(pairs_path, weights_only=False)
    n_code = n_doc = 0
    for row in pairs["target_ids"].tolist():
        t = tok.decode([i for i in row if i > 7])
        if "def " in t:
            n_code += 1
            n_doc += ('"""' in t) or ("'''" in t)
    return {"targets_with_def": n_code, "with_docstring": n_doc, "pct": round(100 * n_doc / max(n_code, 1), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag-json", required=True, nargs="+")
    ap.add_argument("--bpe-dir", required=True)
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--sft-pairs", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from pythainlp.tokenize import word_tokenize

    tok = _load_bpe_from_dir(Path(args.bpe_dir), args.vocab_size)
    report = {}
    if args.sft_pairs:
        report["sft_docstring"] = sft_docstring_share(tok, args.sft_pairs)
    for path in args.diag_json:
        rep = json.loads(Path(path).read_text(encoding="utf-8"))["sft_level_ab"]
        ids_rep = rep["ids"]
        report[Path(path).stem] = {
            "all_clean": rep["all_clean"],
            "b_scores": {k: rep["mode_b_eval_matrix"][k] for k in ids_rep["mode_b"]},
            **{f"B{k}": analyze_k(tok, ids_rep, k, word_tokenize) for k in ids_rep["mode_b"]},
        }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
