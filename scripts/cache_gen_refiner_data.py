"""Cache real SFT generator B(11)/B(10) code predictions on train/val pairs for Prompt-Copy Refiner training.

Strictly uses SFT training/validation pairs (NEVER eval_data/) and NEVER caches B(0).
Encodes targets with the exact tokenizer checkpoint used at eval time (e.g. tokenizer_denoised.pt)
and reports the token error rate per mode so we can compare against eval B(11) (~4 tokens/sample).
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.diag_generator_levels import _build_prefix_and_kv, _load_vqvae_and_gen, _predict_level_greedy
from utils.train_utils import get_device, load_conditional_pairs, set_seed


@torch.no_grad()
def _predict_level_sampled(
    model,
    lvl_i: int,
    x_in: torch.Tensor | None,
    prefix_emb: torch.Tensor,
    level_pos_embed: torch.Tensor,
    pm: torch.Tensor,
    pbias: torch.Tensor,
    pfx_mask: torch.Tensor,
    rope_p,
    prefix_kv,
    level_acum: int,
    temperature: float,
) -> torch.Tensor:
    if temperature <= 0.0:
        return _predict_level_greedy(
            model, lvl_i, x_in, prefix_emb, level_pos_embed, pm, pbias, pfx_mask, rope_p, prefix_kv, level_acum
        )
    B, P = prefix_emb.size(0), model.prefix_len
    dev = prefix_emb.device
    prev_idx = lvl_i - 1
    if model.use_post_upsample_conv:
        x_in = model._apply_post_upsample_conv_single(x_in, prev_idx + (1 - model._lvl_first))
    L_cur = model.levels[lvl_i]
    x = model.transformer.wte(x_in) + level_pos_embed[:, level_acum : level_acum + L_cur, :]
    hi = prev_idx + (1 - model._lvl_first)
    rope_k = (getattr(model, f"rope_cos_gen_{hi}"), getattr(model, f"rope_sin_gen_{hi}")) if model.use_rope else None
    lvl_mask = torch.zeros(1, 1, L_cur, P + L_cur, device=dev) + F.pad(pbias, (0, L_cur))
    logits = model._kv_level(x, prefix_kv, lvl_mask, rope_k, hi)
    probs = F.softmax(logits.float() / float(temperature), dim=-1)
    return torch.multinomial(probs.reshape(-1, probs.size(-1)), num_samples=1).reshape(B, L_cur)


@torch.no_grad()
def _run_mode_b(model, vqvae, pfx: torch.Tensor, tgt: torch.Tensor, pad_id: int, start_k: int, sample_temp: float = 0.0):
    vq = vqvae.vq
    ctx_len = int(tgt.size(1))
    n_lvl = len(vq.levels)
    offsets = []
    cur = 0
    for ll in vq.levels:
        offsets.append((cur, cur + int(ll)))
        cur += int(ll)
    idx_clean = vqvae.encode(tgt)
    prefix_emb, level_pos_embed, pm, pbias, pfx_mask, rope_p, prefix_kv = _build_prefix_and_kv(
        model, vqvae, pfx, pad_id
    )
    idx_b = idx_clean.clone()
    z_hat = torch.zeros(pfx.size(0), ctx_len, vqvae.embed_dim, device=pfx.device)
    lvl_acum = int(model.levels[0]) if model.query_level0 else 0
    x_in = None
    for i in range(n_lvl):
        if i < start_k:
            cur_c = idx_clean[:, offsets[i][0] : offsets[i][1]]
        else:
            cur_c = _predict_level_sampled(
                model, i, x_in, prefix_emb, level_pos_embed, pm, pbias, pfx_mask, rope_p, prefix_kv, lvl_acum,
                temperature=sample_temp,
            )
            idx_b[:, offsets[i][0] : offsets[i][1]] = cur_c
        z_hat, x_in = vq.get_next_autoregressive_input(i, z_hat, vq.embeddings[i](cur_c))
        if i > 0:
            lvl_acum += int(model.levels[i])
    return idx_clean, idx_b, pm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-config", required=True)
    ap.add_argument("--tok-ckpt", required=True, help="Eval tokenizer ckpt (e.g. tokenizer_denoised.pt)")
    ap.add_argument("--gen-ckpt", required=True, help="SFT generator ckpt (generator_best.pt)")
    ap.add_argument("--sft-dir", required=True, help="SFT dir containing train_pairs.pt (and val_pairs.pt)")
    ap.add_argument("--out-pt", required=True)
    ap.add_argument("--max-train", type=int, default=1500, help="Max train pairs to cache per mode")
    ap.add_argument("--include-val-pairs", action="store_true", help="Also include val_pairs.pt (separate split tag)")
    ap.add_argument("--include-b10", action="store_true", help="Include Mode B(10) in addition to B(11)")
    ap.add_argument("--sample-temp", type=float, default=0.0, help="Optional extra sampled B(11)/B(10) pass (e.g. 0.55)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--pad-id", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    _, vqvae, model = _load_vqvae_and_gen(args.sft_config, args.tok_ckpt, args.gen_ckpt, device)
    n_lvl = len(vqvae.vq.levels)
    ks = [n_lvl - 1]
    if args.include_b10:
        ks.append(n_lvl - 2)

    sft_dir = Path(args.sft_dir)
    train_pairs = load_conditional_pairs(sft_dir / "train_pairs.pt")
    n_tr = min(int(args.max_train), len(train_pairs["target_ids"]))
    perm = torch.randperm(len(train_pairs["target_ids"]))[:n_tr]
    splits = [("train", train_pairs, perm)]
    if args.include_val_pairs and (sft_dir / "val_pairs.pt").is_file():
        val_pairs = load_conditional_pairs(sft_dir / "val_pairs.pt")
        splits.append(("val", val_pairs, torch.arange(len(val_pairs["target_ids"]))))

    mode_specs = [(f"b{k}_greedy", k, 0.0) for k in ks]
    if args.sample_temp > 0.0:
        mode_specs.extend([(f"b{k}_t{args.sample_temp:.2f}", k, float(args.sample_temp)) for k in ks])

    all_pfx, all_pm, all_tgt, all_pred_idx, all_is_val, all_modes = [], [], [], [], [], []
    stats: dict[str, dict] = {}
    for split_name, pairs, indices in splits:
        p_src = pairs["prefix_ids"]
        t_src = pairs["target_ids"]
        for mode_name, k, temp in mode_specs:
            err_toks = 0
            act_toks = 0
            n_rows = 0
            for start in range(0, len(indices), max(1, args.batch_size)):
                sel = indices[start : start + max(1, args.batch_size)]
                pfx = p_src[sel].to(device=device, dtype=torch.long)
                tgt = t_src[sel].to(device=device, dtype=torch.long)
                idx_clean, idx_b, pm = _run_mode_b(model, vqvae, pfx, tgt, args.pad_id, k, sample_temp=temp)
                with torch.no_grad():
                    clean_toks = vqvae.decode(idx_clean).argmax(dim=-1)
                    pred_toks = vqvae.decode(idx_b).argmax(dim=-1)
                    active = tgt != int(args.pad_id)
                    err_toks += int(((clean_toks != pred_toks) & active).sum().item())
                    act_toks += int(active.sum().item())
                n_rows += int(tgt.size(0))
                all_pfx.append(pfx.cpu().to(torch.int32))
                all_pm.append(pm.cpu())
                all_tgt.append(tgt.cpu().to(torch.int32))
                all_pred_idx.append(idx_b.cpu().to(torch.uint16))
                all_is_val.append(torch.full((tgt.size(0),), split_name == "val", dtype=torch.bool))
                all_modes.extend([f"{split_name}:{mode_name}"] * int(tgt.size(0)))
            avg_err = err_toks / max(n_rows, 1)
            err_rate = err_toks / max(act_toks, 1)
            stats[f"{split_name}:{mode_name}"] = {
                "rows": n_rows,
                "err_tokens_vs_clean": err_toks,
                "avg_err_tokens_per_sample": round(avg_err, 3),
                "active_err_rate": round(err_rate, 5),
            }
            print(f"[{split_name}:{mode_name}] rows={n_rows} avg_err_toks={avg_err:.2f}/sample rate={err_rate:.4f}")

    out_p = Path(args.out_pt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "prefix_ids": torch.cat(all_pfx, dim=0),
        "prefix_pad_mask": torch.cat(all_pm, dim=0),
        "target_ids": torch.cat(all_tgt, dim=0),
        "pred_idx": torch.cat(all_pred_idx, dim=0),
        "is_val": torch.cat(all_is_val, dim=0),
        "modes": all_modes,
        "stats": stats,
        "tok_ckpt": str(args.tok_ckpt),
        "gen_ckpt": str(args.gen_ckpt),
    }
    torch.save(payload, out_p)
    stats_p = out_p.with_suffix(".stats.json")
    stats_p.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"saved {len(all_modes)} cached samples -> {out_p}")
    print(f"saved error-rate stats -> {stats_p}")


if __name__ == "__main__":
    main()
