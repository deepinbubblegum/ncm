#!/usr/bin/env python
"""Train candidate BPE tokenizers on the SAME documents and compare segmentation quality (no model training).

Variants (all vocab 32768, same special tokens, same training docs):
  base      current pre-tokenizer (thai_code_v2), retrained: the control
  ident     identifiers kept whole as one pre-token (snake_case, __init__, x1): `_` no longer splits names
  newmm     base + Thai runs pre-segmented with pythainlp newmm (merges cannot cross a dictionary word)
  both      ident + newmm

Corpus: documents decoded back (losslessly) from train.bin / val.bin of the existing data dir.
Quality is measured on held-out val docs:
  * thai_chars_per_token, thai_tokens_per_word, tokens that cross a newmm word boundary, tokens starting with a Thai
    combining mark, partial-UTF-8 tokens, recall of newmm word boundaries (share that is also a token boundary)
  * code: chars/token on code-like docs, tokens per snake_case identifier / plain identifier
  * tokens per doc (context budget: the VQ-VAE block is 512 tokens)
CAUTION: newmm variants are trained on newmm boundaries, so boundary metrics against newmm are circular for them
(`newmm`, `both`); read those through compression and token-per-word numbers. Only `base`/`ident` are judged
non-circularly by the newmm-boundary metrics.

  python scripts/tokenizer_candidates.py --data-dir data/thai_en_code_mix_32k_v3 --out-dir outputs/tokcand
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import time
from pathlib import Path

import numpy as np
import regex as re

from tokenization.bpe_tokenizer import THAI_CODE_V2_PRETOKENIZE_PATTERN, THAI_CODE_V3_PRETOKENIZE_PATTERN

SEP = "\uE000"  # private-use marker between newmm words (never appears in the corpus; asserted)
THAI_RUN = re.compile(r"[\u0E01-\u0E4F]+")
THAI_COMBINING = set(chr(c) for c in [0x0E31, *range(0x0E34, 0x0E3B), *range(0x0E47, 0x0E4F)])
IDENT = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*")
SPECIALS = ["<|endoftext|>", "<|pad|>", "<|think|>", "<|/think|>", "<|answer|>", "<|/answer|>", "<|user|>", "<|assistant|>"]

IDENT_V2_PATTERN = THAI_CODE_V3_PRETOKENIZE_PATTERN  # identifiers whole, `_` not punctuation


def read_docs(data_dir: Path, which: str, n_docs: int, cache: Path) -> list[str]:
    if cache.exists():
        return [json.loads(l)["t"] for l in cache.read_text(encoding="utf-8").split("\n")]
    from scripts.eval_thai_code import _load_bpe_from_dir
    tok = _load_bpe_from_dir(data_dir, 32768)
    arr = np.memmap(data_dir / f"{which}.bin", dtype=np.uint16, mode="r")
    eos = np.flatnonzero(arr[: min(len(arr), n_docs * 8000)] == 0)
    docs, start = [], 0
    for e in eos:
        if e > start:
            ids = arr[start:e].tolist()
            docs.append(b"".join(tok.vocab[i] for i in ids if i > 7).decode("utf-8", errors="replace"))
        start = int(e) + 1
        if len(docs) >= n_docs:
            break
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(json.dumps({"t": d}, ensure_ascii=False) for d in docs), encoding="utf-8")
    return docs


REF = "newmm"  # segmenter that the boundary metrics are measured against (--ref-engine)


def mark_newmm(text: str, word_tokenize, engine="newmm") -> str:
    def seg(m):
        return SEP.join(w for w in word_tokenize(m.group(0), engine=engine, keep_whitespace=False) if w)
    return THAI_RUN.sub(seg, text)


def train_variant(docs: list[str], pattern: str, newmm: bool, vocab_size: int, word_tokenize):
    from tokenizers import Regex, Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
    from tokenizers.trainers import BpeTrainer

    corpus = [mark_newmm(d, word_tokenize, newmm) for d in docs] if newmm else docs
    pre = [Split(Regex(pattern), behavior="isolated"), ByteLevel(add_prefix_space=False, use_regex=False)]
    if newmm:
        pre.insert(0, Split(Regex(SEP), behavior="removed"))
    tok = Tokenizer(BPE(unk_token=None))
    tok.pre_tokenizer = Sequence(pre)
    trainer = BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIALS,
                         initial_alphabet=ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(corpus, trainer=trainer)
    return tok


def _u2b():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip([chr(c) for c in cs], bs))


U2B = _u2b()


def token_bytes_list(tok, text: str, newmm: bool, word_tokenize) -> list[bytes]:
    enc = tok.encode(mark_newmm(text, word_tokenize, newmm) if newmm else text)
    out = []
    for t in enc.tokens:
        out.append(t.encode("utf-8") if t in SPECIALS else bytes(U2B[c] for c in t))
    return out


def evaluate(tok, docs: list[str], newmm: bool, word_tokenize) -> dict:
    thai_chars = thai_tok = thai_words = cross = comb = partial = 0
    b_total = b_hit = 0
    code_chars = code_tok = 0
    snake_t = snake_n = plain_t = plain_n = 0
    tok_per_doc = []
    for text in docs:
        toks = token_bytes_list(tok, text, newmm, word_tokenize)
        raw = text.encode("utf-8")
        assert b"".join(toks) == raw, "tokenizer is not lossless on this doc"
        ends = np.cumsum([len(t) for t in toks])
        starts = ends - np.array([len(t) for t in toks])
        tok_per_doc.append(len(toks))
        # byte offset of each char
        char_byte = np.concatenate([[0], np.cumsum([len(c.encode("utf-8")) for c in text])])
        bound = set(); thai_spans = []
        for m in THAI_RUN.finditer(text):
            c = m.start(); thai_spans.append((char_byte[m.start()], char_byte[m.end()]))
            for w in word_tokenize(m.group(0), engine=REF, keep_whitespace=False):
                c += len(w)
                bound.add(int(char_byte[c]))
        tok_edges = set(starts.tolist()) | set(ends.tolist())
        run_bounds = {b for b in bound}
        b_total += len(run_bounds); b_hit += sum(1 for b in run_bounds if b in tok_edges)
        char_ok = set(char_byte.tolist())
        for s, e, tb in zip(starts.tolist(), ends.tolist(), toks):
            if not any(a <= s and e <= z for a, z in thai_spans):
                continue
            thai_tok += 1
            if s not in char_ok or e not in char_ok:
                partial += 1; continue
            dec = tb.decode("utf-8", errors="replace").lstrip(" ")
            if dec and dec[0] in THAI_COMBINING:
                comb += 1
            if any(s < b < e for b in run_bounds):
                cross += 1
        n_thai_chars = sum(1 for m in THAI_RUN.finditer(text) for _ in m.group(0))
        thai_chars += n_thai_chars
        thai_words += sum(len(word_tokenize(m.group(0), engine=REF, keep_whitespace=False)) for m in THAI_RUN.finditer(text))
        if ("def " in text or "import " in text or "return " in text) and n_thai_chars < 0.05 * len(text):
            code_chars += len(text); code_tok += len(toks)
            for m in IDENT.finditer(text):
                s, e = int(char_byte[m.start()]), int(char_byte[m.end()])
                n = int(((starts < e) & (ends > s)).sum())
                if "_" in m.group(0).strip("_"):
                    snake_t += n; snake_n += 1
                else:
                    plain_t += n; plain_n += 1
    r = lambda a, b, d=3: round(a / max(b, 1), d)
    return {
        "tokens_per_doc": round(float(np.mean(tok_per_doc)), 1),
        "thai_chars_per_token": r(thai_chars, thai_tok),
        "thai_tokens_per_word": r(thai_tok, thai_words),
        "thai_pct_cross_newmm_word": round(100 * cross / max(thai_tok, 1), 2),
        "thai_pct_start_combining": round(100 * comb / max(thai_tok, 1), 2),
        "thai_pct_partial_utf8": round(100 * partial / max(thai_tok, 1), 2),
        "newmm_boundary_recall_pct": round(100 * b_hit / max(b_total, 1), 2),
        "code_chars_per_token": r(code_chars, code_tok),
        "snake_tokens_per_ident": r(snake_t, snake_n),
        "plain_tokens_per_ident": r(plain_t, plain_n),
        "n_snake": snake_n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="outputs/tokcand")
    ap.add_argument("--train-docs", type=int, default=12000)
    ap.add_argument("--val-docs", type=int, default=600)
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--variants", default="base,ident,newmm,both")
    ap.add_argument("--ref-engine", default="newmm", help="segmenter for boundary metrics (newmm|latte)")
    args = ap.parse_args()
    from functools import lru_cache
    from pythainlp.tokenize import word_tokenize as _wt

    @lru_cache(maxsize=None)
    def _seg(text, engine, keep_whitespace):
        return tuple(_wt(text, engine=engine, keep_whitespace=keep_whitespace))

    from tokenization.bpe_tokenizer import _segment_cached
    global REF
    REF = args.ref_engine
    word_tokenize = lambda text, engine="newmm", keep_whitespace=False: (
        list(_segment_cached(text, "latte")) if engine == "latte" else list(_seg(text, engine, keep_whitespace)))

    data_dir, out = Path(args.data_dir), Path(args.out_dir)
    train = read_docs(data_dir, "train", args.train_docs, out / f"docs_train_{args.train_docs}.jsonl")
    val = read_docs(data_dir, "val", args.val_docs, out / f"docs_val_{args.val_docs}.jsonl")
    assert not any(SEP in d for d in train + val), "separator char appears in corpus"
    print(f"docs: train={len(train)} val={len(val)} ({sum(map(len, train)) / 1e6:.0f}M chars)", flush=True)
    spec = {"base": (THAI_CODE_V2_PRETOKENIZE_PATTERN, None), "ident": (IDENT_V2_PATTERN, None),
            "newmm": (THAI_CODE_V2_PRETOKENIZE_PATTERN, "newmm"), "both": (IDENT_V2_PATTERN, "newmm"),
            "latte": (THAI_CODE_V2_PRETOKENIZE_PATTERN, "latte"), "ident_latte": (IDENT_V2_PATTERN, "latte")}
    report = {}
    for name in args.variants.split(","):
        pat, nm = spec[name]
        t0 = time.perf_counter()
        tok = train_variant(train, pat, nm, args.vocab_size, word_tokenize)
        t1 = time.perf_counter()
        report[name] = evaluate(tok, val, nm, word_tokenize)
        tok.save(str(out / f"tok_{name}.json"))
        print(f"[{name}] train {t1 - t0:.0f}s eval {time.perf_counter() - t1:.0f}s", json.dumps(report[name]), flush=True)
        (out / f"report_ref_{args.ref_engine}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    keys = list(next(iter(report.values())))
    print("\n" + "metric".ljust(30) + "".join(n.rjust(10) for n in report))
    for k in keys:
        print(k.ljust(30) + "".join(str(report[n][k]).rjust(10) for n in report))


if __name__ == "__main__":
    main()
