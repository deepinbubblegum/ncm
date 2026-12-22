"""Prepare plain-text corpora for NCM training.

Outputs:
- <out_dir>/train.bin  (uint16/uint32 token ids)
- <out_dir>/val.bin
- <out_dir>/bpe_vocab_<vocab_size>.pickle
- <out_dir>/bpe_merges_<vocab_size>.pickle
- <out_dir>/meta.json

Supported input modes:
1) --text-file path/to/file.txt
2) --hf-dataset wikimedia/wikipedia --hf-config 20231101.th
3) --manifest sources.jsonl   (mixed sources; recommended for thai+en+code)

Manifest JSONL examples:
{"name":"th","kind":"hf","dataset":"wikimedia/wikipedia","config":"20231101.th","split":"train","text_field":"text","weight":0.4,"max_docs":200000}
{"name":"en","kind":"hf","dataset":"wikimedia/wikipedia","config":"20231101.en","split":"train","text_field":"text","weight":0.3,"max_docs":200000}
{"name":"code","kind":"hf","dataset":"bigcode/the-stack-smol","data_dir":"data/python","split":"train","text_field":"content","weight":0.3,"max_docs":200000}
{"name":"local_code","kind":"text_file","path":"data/mycode.txt","weight":0.1,"split_mode":"file"}
"""

from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import pickle
import random
from collections import Counter
from pathlib import Path

import numpy as np
import regex as re

from tokenization.bpe_tokenizer import (
    BPETokenizer,
    LEGACY_GPT2_PRETOKENIZE_PATTERN,
    THAI_CODE_PRETOKENIZE_PATTERN,
    THAI_CODE_V2_PRETOKENIZE_PATTERN,
    THAI_CODE_V3_PRETOKENIZE_PATTERN,
    PRETOKENIZERS,
    WORD_MARK,
    mark_thai_words,
    split_at_thai_words,
    word_segmenter_version,
)

GPT2_PRETOKENIZE = re.compile(LEGACY_GPT2_PRETOKENIZE_PATTERN)
THAI_CODE_PRETOKENIZE = re.compile(THAI_CODE_PRETOKENIZE_PATTERN)
THAI_CODE_V2_PRETOKENIZE = re.compile(THAI_CODE_V2_PRETOKENIZE_PATTERN)
THINK_SPECIAL_TOKENS = {
    "think_start": "<|think|>",
    "think_end": "<|/think|>",
    "answer_start": "<|answer|>",
    "answer_end": "<|/answer|>",
    "user_token": "<|user|>",
    "assistant_token": "<|assistant|>",
}


def get_pretokenize_pattern(mode: str) -> str:
    if mode == "thai_code_v3":
        return THAI_CODE_V3_PRETOKENIZE_PATTERN
    if mode == "thai_code_v2":
        return THAI_CODE_V2_PRETOKENIZE_PATTERN
    if mode == "thai_code":
        return THAI_CODE_PRETOKENIZE_PATTERN
    if mode == "gpt2":
        return LEGACY_GPT2_PRETOKENIZE_PATTERN
    raise ValueError(f"Unknown pretokenizer mode: {mode!r} (expected 'thai_code_v2', 'thai_code', or 'gpt2')")


def _clean_text(text: str, keep_whitespace: bool = False) -> str:
    if text is None:
        return ""
    text = str(text).replace("\r\n", "\n").replace("\r", "\n").replace(WORD_MARK, "")  # reserved private-use marker
    if keep_whitespace:
        # Preserve code indentation/newlines; only trim outer NUL/empty noise.
        return text.strip("\u0000")
    text = text.strip()
    return text


def iter_hf_texts(spec: dict, max_docs: int | None = None):
    from datasets import load_dataset

    ds = load_dataset(
        spec["dataset"],
        spec.get("config"),
        data_dir=spec.get("data_dir"),
        split=spec.get("split", "train"),
        streaming=bool(spec.get("streaming", True)),
    )
    text_field = spec.get("text_field", "text")
    n = 0
    for row in ds:
        text = row.get(text_field)
        text = _clean_text(text, keep_whitespace=bool(spec.get("keep_whitespace", False)))
        if not text:
            continue
        min_chars = int(spec.get("min_chars", 1))
        if len(text) < min_chars:
            continue
        yield text
        n += 1
        if max_docs and n >= max_docs:
            break


def iter_text_file(spec: dict, max_docs: int | None = None):
    path = Path(spec["path"])
    split_mode = spec.get("split_mode", "line")  # line | paragraph | file
    keep_ws = bool(spec.get("keep_whitespace", split_mode != "line"))
    min_chars = int(spec.get("min_chars", 1))
    n = 0
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        if split_mode == "file":
            text = _clean_text(f.read(), keep_whitespace=True)
            if text and len(text) >= min_chars:
                yield text
            return
        if split_mode == "paragraph":
            buf = []
            def flush_buf():
                nonlocal n
                if not buf:
                    return False
                text = _clean_text("\n".join(buf), keep_whitespace=True)
                buf.clear()
                if text and len(text) >= min_chars:
                    n += 1
                    return text
                return None
            for line in f:
                line = line.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
                if line.strip() == "":
                    out = flush_buf()
                    if out is False:
                        continue
                    if out is not None:
                        yield out
                        if max_docs and n >= max_docs:
                            return
                else:
                    buf.append(line)
            out = flush_buf()
            if out not in (False, None):
                yield out
            return

        # line mode (backward-compatible default)
        for line in f:
            text = _clean_text(line, keep_whitespace=keep_ws)
            if not text or len(text) < min_chars:
                continue
            yield text
            n += 1
            if max_docs and n >= max_docs:
                break


def load_manifest(path: Path):
    specs = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            spec = json.loads(line)
            spec.setdefault("weight", 1.0)
            spec.setdefault("name", spec.get("dataset") or spec.get("path") or f"source_{len(specs)}")
            specs.append(spec)
    if not specs:
        raise ValueError("Manifest is empty")
    return specs


def iter_source(spec: dict, max_docs: int | None = None):
    kind = spec.get("kind")
    if kind == "hf":
        return iter_hf_texts(spec, max_docs=max_docs)
    if kind == "text_file":
        return iter_text_file(spec, max_docs=max_docs)
    raise ValueError(f"Unknown source kind: {kind!r} (expected 'hf' or 'text_file')")


def interleave_sources(specs: list[dict], total_max_docs: int | None = None, seed: int = 1337):
    """Weighted round-robin interleaving across sources (single-pass friendly)."""
    rng = random.Random(seed)
    active = []
    for spec in specs:
        limit = spec.get("max_docs")
        limit = int(limit) if limit else None
        active.append({
            "spec": spec,
            "iter": iter(iter_source(spec, max_docs=limit)),
            "weight": float(spec.get("weight", 1.0)),
            "emitted": 0,
            "limit": limit,
            "score": rng.random() * 0.001,
        })
    active = [s for s in active if s["weight"] > 0]
    if not active:
        raise ValueError("No active sources")

    total = 0
    while active:
        # Smooth weighted selection by deficit/score.
        active.sort(key=lambda s: s["score"], reverse=True)
        chosen = active[0]
        try:
            text = next(chosen["iter"])
        except StopIteration:
            active.pop(0)
            continue
        chosen["emitted"] += 1
        chosen["score"] -= 1.0 / max(chosen["weight"], 1e-9)
        yield chosen["spec"].get("name", "source"), text
        total += 1
        if total_max_docs and total >= total_max_docs:
            break
        if chosen["limit"] and chosen["emitted"] >= chosen["limit"]:
            active.pop(0)


def iter_texts_legacy(args):
    """Backward-compatible single-source iterator."""
    if args.text_file:
        spec = {"kind": "text_file", "path": args.text_file, "split_mode": "line"}
        yield from iter_text_file(spec, max_docs=args.max_docs or None)
        return
    if args.hf_dataset:
        spec = {
            "kind": "hf",
            "dataset": args.hf_dataset,
            "config": args.hf_config,
            "split": args.hf_split,
            "text_field": args.text_field,
            "streaming": bool(args.hf_streaming),
        }
        yield from iter_hf_texts(spec, max_docs=args.max_docs or None)
        return
    raise ValueError("Provide --text-file, --hf-dataset, or --manifest")


def cache_texts(args, out_dir: Path, max_docs: int | None = None):
    """Stream source(s) once and cache selected texts locally for fast repeated passes."""
    cache_path = out_dir / ".text_cache.jsonl"
    domain_counts = Counter()
    n = 0
    with cache_path.open("w", encoding="utf-8") as f:
        if args.manifest:
            specs = load_manifest(Path(args.manifest))
            source_iter = interleave_sources(specs, total_max_docs=max_docs, seed=int(args.seed))
            for domain, text in source_iter:
                f.write(json.dumps({"text": text, "domain": domain}, ensure_ascii=False) + "\n")
                n += 1
                domain_counts[domain] += 1
                if n % 5000 == 0:
                    print(f"  cached {n} docs... ({dict(domain_counts)})", flush=True)
        else:
            for text in iter_texts_legacy(args):
                domain = "default"
                f.write(json.dumps({"text": text, "domain": domain}, ensure_ascii=False) + "\n")
                n += 1
                domain_counts[domain] += 1
                if n % 5000 == 0:
                    print(f"  cached {n} docs...", flush=True)
                if max_docs and n >= max_docs:
                    break
    print(f"cached {n} docs -> {cache_path.name}", flush=True)
    if len(domain_counts) > 1:
        print(f"domain counts: {dict(domain_counts)}", flush=True)
    return cache_path, n, dict(domain_counts)


def segment_cache(cache_path: Path, out_path: Path, segmenter: str, workers: int) -> Path:
    """Write cache_path again with WORD_MARK between Thai words, in parallel and in the original order.

    Every worker runs the segmenter one line at a time (same as BPETokenizer.encode at inference), so the result
    does not depend on the worker count."""
    import functools
    import multiprocessing as mp
    import time

    def lines():
        with cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line).get("text", "")

    t0, n, chars = time.perf_counter(), 0, 0
    mark = functools.partial(mark_thai_words, segmenter=segmenter)
    with mp.get_context("spawn").Pool(workers) as pool, out_path.open("w", encoding="utf-8") as out:
        for marked in pool.imap(mark, lines(), chunksize=32):
            out.write(json.dumps({"text": marked}, ensure_ascii=False) + "\n")
            n += 1
            chars += len(marked)
            if n % 5000 == 0:
                dt = time.perf_counter() - t0
                print(f"  segmented {n} docs ({chars / dt:,.0f} chars/s, {workers} workers)", flush=True)
    print(f"  segmentation done: {n} docs in {time.perf_counter() - t0:.0f}s", flush=True)
    return out_path


def iter_cached_texts(cache_path: Path, max_docs: int | None = None):
    n = 0
    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = str(obj.get("text", "")).strip("\u0000")
            if not text.strip():
                continue
            yield text
            n += 1
            if max_docs and n >= max_docs:
                break


def pretokenize(text: str, pattern: re.Pattern | None = None, word_segmenter: str | None = None):
    pat = pattern or THAI_CODE_PRETOKENIZE
    for piece in split_at_thai_words(text, word_segmenter):
        for m in pat.findall(piece):
            if not m:
                continue
            yield tuple(bytes([b]) for b in m.encode("utf-8"))


def build_vocab_and_merges(
    text_iter,
    vocab_size: int,
    special_tokens: list[str],
    max_docs: int | None = None,
    pretokenize_pattern: str = THAI_CODE_PRETOKENIZE_PATTERN,
    word_segmenter: str | None = None,
):
    if vocab_size < 256 + len(special_tokens):
        raise ValueError("vocab_size too small for bytes + special tokens")

    compiled_pat = re.compile(pretokenize_pattern)
    freq = Counter()
    seen = 0
    report_every = 1000
    for text in text_iter:
        for tok in pretokenize(text, pattern=compiled_pat, word_segmenter=word_segmenter):
            if len(tok) > 1:
                freq[tok] += 1
        seen += 1
        if seen % report_every == 0:
            print(f"  scanned {seen} docs for vocab...", flush=True)
        if max_docs and seen >= max_docs:
            break
    if not freq:
        freq[tuple(bytes([i]) for i in b" ")] = 1
    print(f"  vocab scan done: {seen} docs, {len(freq)} unique token pieces", flush=True)

    # bytes->id during construction
    vocab_b2i = {bytes([i]): i for i in range(256)}
    merges = []
    next_id = 256

    def get_pairs(stats):
        pairs = Counter()
        for word, count in stats.items():
            if len(word) < 2:
                continue
            for i in range(len(word) - 1):
                pairs[(word[i], word[i + 1])] += count
        return pairs

    def merge_pair(word, pair):
        out = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
                out.append(word[i] + word[i + 1])
                i += 2
            else:
                out.append(word[i])
                i += 1
        return tuple(out)

    target_merges = vocab_size - 256 - len(special_tokens)
    while len(merges) < target_merges:
        pairs = get_pairs(freq)
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        if pairs[best] < 2:
            break
        freq = {merge_pair(w, best): c for w, c in freq.items()}
        merges.append(best)
        merged = best[0] + best[1]
        if merged not in vocab_b2i:
            vocab_b2i[merged] = next_id
            next_id += 1
        if len(merges) % 500 == 0 or len(merges) == target_merges:
            print(f"  merges: {len(merges)}/{target_merges}", flush=True)

    for tok in special_tokens:
        b = tok.encode("utf-8")
        if b not in vocab_b2i:
            vocab_b2i[b] = next_id
            next_id += 1

    # Pad to requested vocab_size so model/tokenizer config sizes stay consistent
    # when the corpus is too small to learn enough merges.
    pad_id = 0
    while next_id < vocab_size:
        placeholder = f"<|unused_{pad_id}|>".encode("utf-8")
        if placeholder not in vocab_b2i:
            vocab_b2i[placeholder] = next_id
            next_id += 1
        pad_id += 1

    # BPETokenizer expects vocab as id->bytes
    vocab_id2b = {i: b for b, i in vocab_b2i.items()}
    return vocab_id2b, merges


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip([chr(n) for n in cs], bs))


def train_with_hf_tokenizers(
    text_iter,
    vocab_size: int,
    special_tokens: list[str],
    max_docs: int | None = None,
    pretokenize_pattern: str = THAI_CODE_PRETOKENIZE_PATTERN,
    word_segmenter: str | None = None,
    premarked: bool = False,
):
    """Fast BPE training via HuggingFace tokenizers (Rust). Returns (id->bytes vocab, merges, hf_tok).

    With a word_segmenter the HF tokenizer expects texts already passed through mark_thai_words (WORD_MARK between
    Thai words); its first pre-tokenizer step removes the mark, so merges never cross a segmented word."""
    from tokenizers import Regex, Tokenizer as HFTokenizer
    from tokenizers.models import BPE as HFBPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split

    texts = []
    for i, t in enumerate(text_iter, 1):
        texts.append(t if premarked else mark_thai_words(t, word_segmenter))
        if i % 1000 == 0:
            print(f"  collected {i} docs for vocab...", flush=True)
        if max_docs and i >= max_docs:
            break
    print(f"  training HF BPE on {len(texts)} docs...", flush=True)

    tok = HFTokenizer(HFBPE(unk_token=None))
    # Split with Thai/code-aware regex FIRST, then apply ByteLevel with use_regex=False
    # so HF's built-in GPT-2 regex (\p{L} without \p{M}) never splits Thai tone/vowel marks.
    steps = [
        Split(Regex(pretokenize_pattern), behavior="isolated"),
        ByteLevel(add_prefix_space=False, use_regex=False),
    ]
    if word_segmenter:
        steps.insert(0, Split(Regex(WORD_MARK), behavior="removed"))
    tok.pre_tokenizer = Sequence(steps)
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=special_tokens,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(texts, trainer=trainer)

    u2b = _bytes_to_unicode()
    def token_to_bytes(token: str) -> bytes:
        return bytes(u2b[c] for c in token)

    vocab_tok2id = tok.get_vocab()  # token str -> id
    id2bytes = {}
    for token, idx in vocab_tok2id.items():
        if token in special_tokens:
            id2bytes[idx] = token.encode("utf-8")
        else:
            id2bytes[idx] = token_to_bytes(token)

    # merges from tokenizer json
    import tempfile
    d = tempfile.mkdtemp()
    p = os.path.join(d, "tok.json")
    tok.save(p)
    with open(p, encoding="utf-8") as f:
        model = json.load(f)["model"]
    merges_raw = model.get("merges", [])
    merges = []
    for m in merges_raw:
        if isinstance(m, list):
            a, b = m
        else:
            a, b = m.split(" ", 1)
        merges.append((token_to_bytes(a), token_to_bytes(b)))

    # Ensure requested size by padding unused tokens if needed.
    next_id = max(id2bytes.keys(), default=-1) + 1
    used = set(id2bytes.values())
    pad_id = 0
    while next_id < vocab_size:
        placeholder = f"<|unused_{pad_id}|>".encode("utf-8")
        if placeholder not in used:
            id2bytes[next_id] = placeholder
            used.add(placeholder)
            next_id += 1
        pad_id += 1
    return id2bytes, merges, tok


def write_bin(text_iter, tokenizer: BPETokenizer, out_path: Path, max_docs: int | None, add_eos: bool, label: str = ""):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    total = 0
    max_id = 0
    eos = tokenizer.eos_token_id
    with tmp.open("wb") as f:
        n = 0
        for text in text_iter:
            ids = tokenizer.encode(text)
            if add_eos and eos is not None:
                ids.append(eos)
            if not ids:
                continue
            arr = np.asarray(ids, dtype=np.uint32)
            max_id = max(max_id, int(arr.max())) if arr.size else max_id
            f.write(arr.tobytes())
            total += len(arr)
            n += 1
            if n % 2000 == 0:
                print(f"  {label} encoded {n} docs, {total} tokens...", flush=True)
            if max_docs and n >= max_docs:
                break
    dtype = np.uint16 if max_id < 65536 else np.uint32
    if dtype == np.uint16:
        data = np.fromfile(tmp, dtype=np.uint32)
        data.astype(np.uint16).tofile(out_path)
        tmp.unlink(missing_ok=True)
    else:
        tmp.replace(out_path)
    print(f"  {label} done: {n} docs, {total} tokens, dtype={dtype}", flush=True)
    return total, str(dtype)


def write_bin_hf(text_iter, hf_tok, out_path: Path, max_docs: int | None, add_eos: bool, eos_id: int | None, label: str = "", word_segmenter: str | None = None):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    total = 0
    max_id = 0
    with tmp.open("wb") as f:
        n = 0
        batch = []
        BATCH = 1024
        def flush(batch_texts):
            nonlocal total, max_id
            if not batch_texts:
                return
            encs = hf_tok.encode_batch(batch_texts)
            for enc in encs:
                ids = list(enc.ids)
                if add_eos and eos_id is not None:
                    ids.append(eos_id)
                if not ids:
                    continue
                arr = np.asarray(ids, dtype=np.uint32)
                if arr.size:
                    max_id = max(max_id, int(arr.max()))
                    f.write(arr.tobytes())
                    total += len(arr)
        for text in text_iter:
            batch.append(mark_thai_words(text, word_segmenter))
            n += 1
            if len(batch) >= BATCH:
                flush(batch); batch = []
            if n % 5000 == 0:
                print(f"  {label} encoded {n} docs, {total} tokens...", flush=True)
            if max_docs and n >= max_docs:
                break
        flush(batch)
    dtype = np.uint16 if max_id < 65536 else np.uint32
    if dtype == np.uint16:
        data = np.fromfile(tmp, dtype=np.uint32)
        data.astype(np.uint16).tofile(out_path)
        tmp.unlink(missing_ok=True)
    else:
        tmp.replace(out_path)
    print(f"  {label} done: {n} docs, {total} tokens, dtype={dtype}", flush=True)
    return total, str(dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--manifest", help="JSONL manifest for mixed sources (recommended for thai+en+code)")
    ap.add_argument("--text-file")
    ap.add_argument("--hf-dataset")
    ap.add_argument("--hf-config")
    ap.add_argument("--hf-split", default="train")
    ap.add_argument("--hf-streaming", action="store_true")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--train-max-docs", type=int, default=0)
    ap.add_argument("--val-max-docs", type=int, default=2000)
    ap.add_argument("--vocab-max-docs", type=int, default=0, help="docs used to learn BPE merges (default: min(max_docs, 5000))")
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--val-ratio", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--no-eos", action="store_true")
    ap.add_argument("--pretokenizer", choices=["thai_code_v3", "thai_code_v2", "thai_code", "gpt2"], default="thai_code_v2",
                    help="pre-tokenization regex mode (default: thai_code_v2, isolates Thai script + keeps combining marks + clean code indents + 1-3 digit chunks)")
    ap.add_argument("--include-think-tokens", action="store_true",
                    help="include <|think|>, <|/think|>, <|answer|>, <|/answer|>, <|user|>, <|assistant|> special tokens")
    ap.add_argument("--slow-python-bpe", action="store_true", help="use pure-Python BPE trainer (slow)")
    ap.add_argument("--keep-cache", action="store_true", help="keep .text_cache.jsonl after completion")
    ap.add_argument("--seg-workers", type=int, default=os.cpu_count() or 1,
                    help="processes for Thai word segmentation (thai_code_v3); results do not depend on it")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    special_tokens = {"eos_token": "<|endoftext|>", "pad_token": "<|pad|>"}
    if args.include_think_tokens:
        special_tokens.update(THINK_SPECIAL_TOKENS)
    pretokenize_pattern = get_pretokenize_pattern(args.pretokenizer)
    word_segmenter = PRETOKENIZERS[args.pretokenizer][1]
    if word_segmenter:
        mark_thai_words("ทดสอบ", word_segmenter)  # fail early if the segmenter is not installed

    total_limit = args.max_docs or 0
    build_limit = args.vocab_max_docs or (min(total_limit, 5000) if total_limit else 5000)

    # One-pass source read: stream remote/local source(s) once, then reuse local cache.
    source_max = total_limit if total_limit else None
    print(f"collecting source texts (max_docs={source_max or 'all'})...", flush=True)
    cache_path, cached_docs, domain_counts = cache_texts(args, out_dir, max_docs=source_max)
    try:
        use_hf = not args.slow_python_bpe
        hf_tok = None
        text_path = cache_path  # texts the HF path reads (already word-marked when a segmenter is used)
        if use_hf and word_segmenter:
            print(f"segmenting Thai words with {word_segmenter} ({args.seg_workers} workers)...", flush=True)
            text_path = segment_cache(cache_path, cache_path.with_name(cache_path.stem + "_marked.jsonl"),
                                      word_segmenter, args.seg_workers)
        if use_hf:
            try:
                print(f"building BPE vocab with HF tokenizers (vocab_size={args.vocab_size}, docs={min(build_limit, cached_docs)}, pretokenizer={args.pretokenizer})...", flush=True)
                vocab, merges, hf_tok = train_with_hf_tokenizers(
                    iter_cached_texts(text_path),
                    args.vocab_size,
                    list(special_tokens.values()),
                    max_docs=build_limit,
                    pretokenize_pattern=pretokenize_pattern,
                    word_segmenter=word_segmenter,
                    premarked=text_path != cache_path,
                )
            except Exception as e:
                print(f"HF tokenizer training failed ({e}); falling back to slow Python BPE", flush=True)
                hf_tok = None
                use_hf = False
        if not use_hf:
            print(f"building BPE vocab (vocab_size={args.vocab_size}, docs={min(build_limit, cached_docs)}, pretokenizer={args.pretokenizer})...", flush=True)
            vocab, merges = build_vocab_and_merges(
                iter_cached_texts(cache_path),
                args.vocab_size,
                list(special_tokens.values()),
                max_docs=build_limit,
                pretokenize_pattern=pretokenize_pattern,
                word_segmenter=word_segmenter,
            )
        tok = BPETokenizer(vocab, merges, special_tokens=special_tokens, pretokenize_pattern=pretokenize_pattern,
                           word_segmenter=word_segmenter)
        print(f"vocab ready: {len(vocab)} tokens, {len(merges)} merges", flush=True)

        # Quick script composition diagnostic on a bounded sample.
        sample_chars = 0
        thai_chars = 0
        ascii_alpha = 0
        digits = 0
        for i_s, txt in enumerate(iter_cached_texts(cache_path, max_docs=2000)):
            sample_chars += len(txt)
            for ch in txt:
                cp = ord(ch)
                if 0x0E00 <= cp <= 0x0E7F:
                    thai_chars += 1
                elif ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
                    ascii_alpha += 1
                elif "0" <= ch <= "9":
                    digits += 1
        denom = max(sample_chars, 1)
        script_stats = {
            "sampled_chars": sample_chars,
            "thai_ratio": round(thai_chars / denom, 4),
            "ascii_alpha_ratio": round(ascii_alpha / denom, 4),
            "digit_ratio": round(digits / denom, 4),
        }

        def iter_split(which):
            n = 0
            bucket = 1000
            threshold = int(args.val_ratio * bucket)
            for text in iter_cached_texts(text_path if hf_tok is not None else cache_path, max_docs=source_max):
                is_val = (n % bucket) < threshold
                if (which == "val" and is_val) or (which == "train" and not is_val):
                    yield text
                n += 1
                if args.max_docs and n >= args.max_docs:
                    break

        if hf_tok is not None:
            print("encoding val...", flush=True)
            val_total, val_dtype = write_bin_hf(iter_split("val"), hf_tok, out_dir / "val.bin", args.val_max_docs or None, add_eos=not args.no_eos, eos_id=tok.eos_token_id, label="val", word_segmenter=None if text_path != cache_path else word_segmenter)
            print("encoding train...", flush=True)
            train_total, train_dtype = write_bin_hf(iter_split("train"), hf_tok, out_dir / "train.bin", args.train_max_docs or None, add_eos=not args.no_eos, eos_id=tok.eos_token_id, label="train", word_segmenter=None if text_path != cache_path else word_segmenter)
        else:
            print("encoding val...", flush=True)
            val_total, val_dtype = write_bin(iter_split("val"), tok, out_dir / "val.bin", args.val_max_docs or None, add_eos=not args.no_eos, label="val")
            print("encoding train...", flush=True)
            train_total, train_dtype = write_bin(iter_split("train"), tok, out_dir / "train.bin", args.train_max_docs or None, add_eos=not args.no_eos, label="train")
    finally:
        if not args.keep_cache:
            try:
                cache_path.unlink(missing_ok=True)
                cache_path.with_name(cache_path.stem + "_marked.jsonl").unlink(missing_ok=True)
            except Exception:
                pass

    with (out_dir / f"bpe_vocab_{args.vocab_size}.pickle").open("wb") as f:
        pickle.dump(vocab, f)
    with (out_dir / f"bpe_merges_{args.vocab_size}.pickle").open("wb") as f:
        pickle.dump(merges, f)
    if hf_tok is not None:
        hf_tok.save(str(out_dir / f"tokenizer_hf_{args.vocab_size}.json"))

    meta = {
        "vocab_size": args.vocab_size,
        "pretokenizer": args.pretokenizer,
        "pretokenize_pattern": pretokenize_pattern,
        "word_segmenter": word_segmenter,
        "word_segmenter_version": word_segmenter_version(word_segmenter),
        "word_segmenter_unit": "short" if word_segmenter == "latte" else None,
        "special_tokens": special_tokens,
        "special_token_ids": tok.special_token_ids,
        "eos_token_id": tok.eos_token_id,
        "pad_token_id": tok.pad_token_id,
        "train_tokens": train_total,
        "val_tokens": val_total,
        "train_dtype": str(train_dtype),
        "val_dtype": str(val_dtype),
        "cached_docs": cached_docs,
        "domain_counts": domain_counts,
        "script_stats": script_stats,
        "vocab_max_docs": build_limit,
        "max_docs": total_limit,
        "source": {
            "manifest": args.manifest,
            "text_file": args.text_file,
            "hf_dataset": args.hf_dataset,
            "hf_config": args.hf_config,
            "hf_split": args.hf_split,
            "text_field": args.text_field,
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
