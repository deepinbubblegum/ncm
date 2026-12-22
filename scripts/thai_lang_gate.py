#!/usr/bin/env python
"""Language gate: how well the VQ-VAE (stage 1) and the generator's fine levels (stage 2) handle Thai text.

Tokenizer-neutral, so v3 (thai_code_v2) and v4 (thai_code_v3 + LATTE) are measured on the SAME locked texts:
each window of eval_data/thai_lang_gate.jsonl is encoded with the checkpoint's own BPE, cut to context_length
tokens, and the reference is the decoded text of those clean tokens. Scores are character error rates (edit
distance / reference chars), on all characters and on Thai characters only:

  all_clean   VQ-VAE encode -> decode (no generator)            stage 1
  B(k)        levels < k clean, levels >= k greedy generator      stage 2 (k = 11 last level only, 10 last two, ...)

Token accuracy is reported too but only compares runs that share a BPE.

  # build the locked window file once (from held-out val docs)
  python scripts/thai_lang_gate.py --build-windows outputs/tokcand/docs_val_600.jsonl
  # score a checkpoint (base generator: unconditional, prefix = <eos>)
  python scripts/thai_lang_gate.py --config <generator config.yaml> --tok-ckpt <tokenizer_best.pt> \
      --gen-ckpt <generator_best.pt> --data-dir <bpe data dir> --out-json gate_v3.json
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import regex as re
import torch

WINDOW_SETS = {  # locked text sets (build once with --build-windows <kind>)
    "thai": Path("eval_data/thai_lang_gate.jsonl"),        # Thai-heavy val docs (>=70% Thai letters)
    "code": Path("eval_data/code_lang_gate.jsonl"),        # val docs that are Python code (no Thai in val code)
    "code_th": Path("eval_data/code_th_lang_gate.jsonl"),  # humaneval_th prompt+solution (Thai docstrings), packed
}
CODE_DOC = re.compile(r"^\s*(def |class |import |from \S+ import )", re.M)
SEED = 0
THAI = re.compile(r"[\u0E00-\u0E7F]")
WINDOW_CHARS = 3200  # long enough that both BPEs exceed 512 tokens (Thai ~4.7-5 chars/token)


def _thai_share(d: str) -> float:
    letters = [c for c in d if c.isalpha()]
    return sum(bool(THAI.match(c)) for c in letters) / max(len(letters), 1)


def build_windows(kind: str, source: str, n: int, seed: int = SEED) -> None:
    path = WINDOW_SETS[kind]
    if path.exists():
        raise SystemExit(f"{path} exists: the set is locked (delete it on purpose to rebuild)")
    rng = random.Random(seed)
    out = []
    if kind == "code_th":  # one stream of items separated by <eos>, as pretraining packs documents
        items = [json.loads(l) for l in Path(source).read_text(encoding="utf-8").split("\n") if l.strip()]
        stream = "<|endoftext|>".join(it["prompt"] + it["canonical_solution"] for it in items)
        for s in range(0, len(stream) - WINDOW_CHARS + 1, WINDOW_CHARS):
            out.append({"id": f"c{len(out)}", "text": stream[s:s + WINDOW_CHARS]})
        path.write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n", encoding="utf-8")
        return print(f"wrote {len(out)} windows to {path} (from {len(items)} items, seed n/a)")
    docs = [json.loads(l)["t"] for l in Path(source).read_text(encoding="utf-8").split("\n") if l]
    for d in docs:
        if len(d) < WINDOW_CHARS:
            continue
        if kind == "thai" and _thai_share(d) < 0.7:
            continue
        if kind == "code" and not (CODE_DOC.search(d) and _thai_share(d) < 0.05):
            continue
        s = rng.randrange(0, len(d) - WINDOW_CHARS + 1)
        sp = d.find(" ", s, s + 200)  # start at a word gap, not mid-word
        s = sp + 1 if sp >= 0 else s
        w = d[s:s + WINDOW_CHARS]
        if len(w) == WINDOW_CHARS and "\ufffd" not in w:
            out.append({"id": f"w{len(out)}", "text": w})
    rng.shuffle(out)
    out = out[:n]
    path.write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n", encoding="utf-8")
    print(f"wrote {len(out)} windows to {path} (from {len(docs)} docs, seed {seed})")


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance, one numpy row at a time (insertions via a running minimum)."""
    if not a or not b:
        return max(len(a), len(b))
    x = np.frombuffer(a.encode("utf-32-le"), dtype=np.uint32)
    y = np.frombuffer(b.encode("utf-32-le"), dtype=np.uint32)
    j = np.arange(len(y) + 1)
    prev = j.copy()
    for i in range(1, len(x) + 1):
        cur = np.empty_like(prev)
        cur[0] = i
        cur[1:] = np.minimum(prev[1:] + 1, prev[:-1] + (y != x[i - 1]))
        cur = np.minimum.accumulate(cur - j) + j
        prev = cur
    return int(prev[-1])


def _thai_only(s: str) -> str:
    return "".join(THAI.findall(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-windows", default=None, choices=list(WINDOW_SETS), help="build one locked window set")
    ap.add_argument("--source", default=None, help="docs jsonl ({'t': text}); humaneval_th.jsonl for code_th")
    ap.add_argument("--set", default="thai", choices=list(WINDOW_SETS), help="window set to score")
    ap.add_argument("--n-windows", type=int, default=128)
    ap.add_argument("--config")
    ap.add_argument("--tok-ckpt")
    ap.add_argument("--gen-ckpt", default=None, help="omit for stage 1 (all_clean) only")
    ap.add_argument("--data-dir", help="BPE dir (meta.json + pickles) of this checkpoint")
    ap.add_argument("--ks", default="9,10,11")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out-json")
    ap.add_argument("--device", default=None)
    ap.add_argument("--script-guard", action="store_true", help="v4.1: mask Thai tokens outside strings/comments of Python windows")
    args = ap.parse_args()

    if args.build_windows:
        return build_windows(args.build_windows, args.source, args.n_windows)

    from scripts.diag_generator_levels import _decode_idx_to_tok_ids_and_texts, _load_vqvae_and_gen
    from scripts.cache_generator_codes import rollout_b
    from scripts.eval_thai_code import _load_bpe_from_dir
    from models.vqvae import VQVAE
    from omegaconf import OmegaConf
    from utils.train_utils import get_device, load_checkpoint, load_yaml

    device = get_device(args.device)
    cfg = load_yaml(args.config)
    vq_node = cfg.vqvae if "vqvae" in cfg else cfg.tokenizer.vqvae
    ctx_len = int(vq_node.context_length)
    meta = json.loads((Path(args.data_dir) / "meta.json").read_text(encoding="utf-8"))
    bpe = _load_bpe_from_dir(Path(args.data_dir), int(meta["vocab_size"]))
    eos, pad = int(meta.get("eos_token_id", 0)), int(meta.get("pad_token_id", 1))
    thai_mask = None
    if args.script_guard:
        from utils.code_guards import thai_token_mask
        thai_mask = thai_token_mask(bpe, int(meta["vocab_size"]))
    if args.gen_ckpt:
        _, vqvae, model = _load_vqvae_and_gen(args.config, args.tok_ckpt, args.gen_ckpt, device)
    else:
        vqvae = VQVAE(**OmegaConf.to_container(vq_node, resolve=True)).to(device).eval()
        load_checkpoint(Path(args.tok_ckpt), model=vqvae, map_location=device, strict=True)
        model = None
    ks = [int(k) for k in args.ks.split(",")] if model is not None else []
    offsets, cur = [], 0
    for ll in vqvae.vq.levels:
        offsets.append((cur, cur + int(ll)))
        cur += int(ll)

    wins = [json.loads(l) for l in WINDOW_SETS[args.set].read_text(encoding="utf-8").split("\n") if l]
    ids = []
    for w in wins:
        t = bpe.encode(w["text"])
        assert len(t) >= ctx_len, f"window {w['id']} gives only {len(t)} tokens < {ctx_len}"
        ids.append(t[:ctx_len])
    ids = torch.tensor(ids, dtype=torch.long)
    refs = [bpe.decode(r) for r in ids.tolist()]
    names = ["all_clean"] + [f"B{k}" for k in ks]
    acc = {n: {"tok_ok": 0, "tok_n": 0, "ed": 0, "chars": 0, "ed_th": 0, "chars_th": 0} for n in names}
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, len(ids), args.batch_size):
            tgt = ids[s:s + args.batch_size].to(device)
            idx = vqvae.encode(tgt)
            runs = {"all_clean": idx}
            if model is not None:
                P = int(model.prefix_len)
                pfx = torch.full((tgt.size(0), P), pad, dtype=torch.long, device=device)
                pfx[:, 0] = eos  # unconditional generator: the prefix is <eos>
                for k in ks:
                    runs[f"B{k}"] = rollout_b(model, vqvae, pfx, idx, k, offsets, pad, ctx_len)
            for name, codes in runs.items():
                pred_ids, texts = _decode_idx_to_tok_ids_and_texts(vqvae, codes, bpe, eos_id=-1, ctx_len=ctx_len,
                                                                   thai_mask=thai_mask)
                for r, (p, txt) in enumerate(zip(pred_ids, texts)):
                    ref = refs[s + r]
                    a = acc[name]
                    a["tok_ok"] += int((torch.tensor(p) == tgt[r].cpu()).sum())
                    a["tok_n"] += ctx_len
                    a["ed"] += edit_distance(txt, ref)
                    a["chars"] += len(ref)
                    a["ed_th"] += edit_distance(_thai_only(txt), _thai_only(ref))
                    a["chars_th"] += len(_thai_only(ref))
            print(f"{min(s + args.batch_size, len(ids))}/{len(ids)} windows ({time.perf_counter() - t0:.0f}s)", flush=True)

    report = {"set": args.set, "windows_file": str(WINDOW_SETS[args.set]), "window_seed": SEED, "windows": len(ids), "pretokenizer": meta.get("pretokenizer"), "tok_ckpt": args.tok_ckpt,
              "gen_ckpt": args.gen_ckpt, "script_guard": args.script_guard, "chars_per_window": round(sum(map(len, refs)) / len(refs), 1)}
    for n, a in acc.items():
        report[n] = {"cer_pct": round(100 * a["ed"] / a["chars"], 2),
                     # no Thai in the reference (pure code): report the Thai chars the model invented instead
                     "thai_cer_pct": round(100 * a["ed_th"] / a["chars_th"], 2) if a["chars_th"] else None,
                     "thai_chars_invented": a["ed_th"] if not a["chars_th"] else None,
                     "token_acc_pct": round(100 * a["tok_ok"] / a["tok_n"], 2)}
        print(n, report[n])
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    assert edit_distance("kitten", "sitting") == 3 and edit_distance("", "ab") == 2 and edit_distance("กขค", "กค") == 1
    main()
