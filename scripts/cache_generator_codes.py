#!/usr/bin/env python
"""Cache on-policy generator codes for decoder training (v4 prompt-copy decoder).

For each SFT pair: encode the target with the frozen VQ-VAE (clean codes), then for k in --ks run the
Mode-B rollout of diag_generator_levels (levels < k clean, levels >= k greedy from the generator) and keep
the resulting code matrix. Training the decoder on these codes (clean tokens as labels) teaches it the
generator's real error distribution at the fine levels.

  python scripts/cache_generator_codes.py --sft-config <model.yaml> --tok-ckpt <tokenizer_denoised.pt> \
      --gen-ckpt <generator_best.pt> --pairs data/.../train_pairs.pt --out cache/train_codes.pt
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import time
from pathlib import Path

import torch

from scripts.diag_generator_levels import _build_prefix_and_kv, _load_vqvae_and_gen, _predict_level_greedy
from utils.train_utils import get_device, xla_sync


@torch.no_grad()
def rollout_b(model, vqvae, pfx, idx_clean, k, offsets, pad_id, ctx_len):
    """Mode B on one batch: clean codes for levels < k, greedy generator codes for levels >= k."""
    vq = vqvae.vq
    out = idx_clean.clone()
    prefix_emb, level_pos_embed, pm, pbias, pfx_mask, rope_p, prefix_kv = _build_prefix_and_kv(model, vqvae, pfx, pad_id)
    z_hat = torch.zeros(pfx.size(0), ctx_len, vqvae.embed_dim, device=pfx.device)
    lvl_acum = int(model.levels[0]) if model.query_level0 else 0
    x_in = None
    for i in range(len(offsets)):
        s, e = offsets[i]
        if i < k:
            cur = idx_clean[:, s:e]
        else:
            cur = _predict_level_greedy(model, i, x_in, prefix_emb, level_pos_embed, pm, pbias, pfx_mask, rope_p,
                                        prefix_kv, lvl_acum)
            out[:, s:e] = cur
        z_hat, x_in = vq.get_next_autoregressive_input(i, z_hat, vq.embeddings[i](cur))
        if i > 0:
            lvl_acum += int(model.levels[i])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-config", required=True)
    ap.add_argument("--tok-ckpt", required=True)
    ap.add_argument("--gen-ckpt", required=True)
    ap.add_argument("--pairs", required=True, help="train_pairs.pt / val_pairs.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ks", default="9,10,11")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-pairs", type=int, default=0, help="0 = all (use a small value for a smoke test)")
    ap.add_argument("--pad-id", type=int, default=1)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    ks = [int(x) for x in args.ks.split(",")]
    cfg, vqvae, model = _load_vqvae_and_gen(args.sft_config, args.tok_ckpt, args.gen_ckpt, device)
    assert not getattr(model, "use_unmask", False), "cache must use the plain generator (no unmask pilot)"
    vq = vqvae.vq
    ctx_len = int((cfg.vqvae if "vqvae" in cfg else cfg.tokenizer.vqvae).context_length)
    offsets, cur = [], 0
    for ll in vq.levels:
        offsets.append((cur, cur + int(ll)))
        cur += int(ll)

    pairs = torch.load(args.pairs, weights_only=False)
    pfx_all, tgt_all = pairs["prefix_ids"], pairs["target_ids"]
    n = len(tgt_all) if args.max_pairs <= 0 else min(args.max_pairs, len(tgt_all))
    clean = torch.empty(n, cur, dtype=torch.int16)
    pred = {k: torch.empty(n, cur, dtype=torch.int16) for k in ks}
    t0 = time.perf_counter()
    for s in range(0, n, args.batch_size):
        e = min(s + args.batch_size, n)
        # fixed batch shape (repeat the last row): XLA recompiles for every new shape
        rows = torch.arange(s, s + args.batch_size).clamp_max(e - 1)
        pfx = pfx_all[rows].to(device=device, dtype=torch.long)
        idx = vqvae.encode(tgt_all[rows].to(device=device, dtype=torch.long))
        clean[s:e] = idx.cpu()[: e - s].to(torch.int16)
        for k in ks:
            pred[k][s:e] = rollout_b(model, vqvae, pfx, idx, k, offsets, args.pad_id, ctx_len).cpu()[: e - s].to(torch.int16)
        xla_sync(device)
        if (s // args.batch_size) % 50 == 0:
            print(f"{e}/{n} pairs ({time.perf_counter() - t0:.0f}s)", flush=True)

    # Per-level code mismatch of each rollout vs clean (train rows are optimistic: the generator saw them).
    stats = {}
    for k in ks:
        row = {}
        for li, (a, b) in enumerate(offsets):
            if li >= k:
                row[f"L{li}"] = round((pred[k][:, a:b] != clean[:, a:b]).float().mean().item(), 4)
        stats[f"B{k}"] = row
        print(f"B({k}) code mismatch vs clean:", row)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"clean_idx": clean, "pred_idx": pred, "offsets": offsets, "ks": ks, "stats": stats,
                "meta": {"pairs": args.pairs, "gen_ckpt": args.gen_ckpt, "tok_ckpt": args.tok_ckpt, "n": n}}, out)
    print(f"saved {out} ({n} pairs, {time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
