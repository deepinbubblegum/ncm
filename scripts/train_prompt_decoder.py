#!/usr/bin/env python
"""Train the prompt-copy head (models/prompt_copy.py) on top of a FROZEN VQ-VAE (v4 copy mechanism).

Codes never change (encoder + VQ + decoder are frozen), so generator.pt stays valid.
Inputs to the decoder per sample: on-policy generator codes B(k) (45%), synthetic L9-L11 corruption (45%), clean (10%).
Labels are the real target tokens. --no-prompt trains the same head with the prompt masked (control).

  python scripts/train_prompt_decoder.py --model-config <model.yaml> --tok-ckpt <tokenizer_denoised.pt> \
      --train-pairs .../train_pairs.pt --train-codes cache/train_codes.pt --val-pairs .../val_pairs.pt \
      --val-codes cache/val_codes.pt --out-dir outputs/pcd_run1 [--no-prompt]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from models.prompt_copy import PromptCopyHead
from models.vqvae import VQVAE
from scripts.polish_vqvae_sft import corrupt_fine_codes
from scripts.train_generator import build_codebook_knn_tables

from utils.train_utils import get_autocast, get_device, is_xla, load_checkpoint, load_yaml, xla_sync


def load_vqvae(model_cfg: str, tok_ckpt: str, device):
    cfg = load_yaml(model_cfg)
    node = cfg.vqvae if "vqvae" in cfg else cfg.tokenizer.vqvae
    vq = VQVAE(**OmegaConf.to_container(node, resolve=True)).to(device).eval()
    load_checkpoint(Path(tok_ckpt), model=vq, map_location=device, strict=True)
    for p in vq.parameters():
        p.requires_grad_(False)
    return vq


def head_logits(vq, head, idx, pfx, pad_id, use_prompt):
    with torch.no_grad():
        dec_h = vq.decoder.forward_hidden(vq.vq.idx_to_z_q(idx))
        base = vq.decoder.output_layer(dec_h)
    return head(dec_h, base, vq.decoder.output_layer, vq.encoder.wte, pfx, pfx == pad_id, use_prompt=use_prompt), base


def token_weights(tgt, pfx, pad_id, pad_w=0.1, copy_boost=2.0):
    w = torch.where(tgt == pad_id, torch.full_like(tgt, pad_w, dtype=torch.float32), torch.ones_like(tgt, dtype=torch.float32))
    in_prompt = (tgt.unsqueeze(-1) == pfx.unsqueeze(1)).any(-1) & (tgt > 7) & (tgt != pad_id)
    return w * torch.where(in_prompt, torch.full_like(w, copy_boost), torch.ones_like(w)), in_prompt


@torch.no_grad()
def evaluate(vq, head, pairs, codes, device, pad_id, use_prompt, bs=8, max_n=256):
    n = min(max_n, len(pairs["target_ids"]))
    out = {}
    for name, src in [("clean", codes["clean_idx"])] + [(f"B{k}", codes["pred_idx"][k]) for k in codes["ks"]]:
        agg = {k: torch.zeros((), device=device) for k in ("base_ce", "ce", "base_acc", "acc", "cp_base_acc", "cp_acc", "n", "n_cp")}
        for s in range(0, n, bs):
            e = min(s + bs, n)
            pfx = pairs["prefix_ids"][s:e].to(device).long()
            tgt = pairs["target_ids"][s:e].to(device).long()
            idx = src[s:e].to(device).long()
            with get_autocast(device, True, 'bf16'):
                logits, base = head_logits(vq, head, idx, pfx, pad_id, use_prompt)
            m = tgt != pad_id
            _, in_prompt = token_weights(tgt, pfx, pad_id)
            for key, lg in (("", logits), ("base_", base)):
                ce = F.cross_entropy(lg.float().transpose(1, 2), tgt, reduction="none")
                ok = (lg.argmax(-1) == tgt).float()
                agg[key + "ce"] += (ce * m).sum()
                agg[key + "acc"] += (ok * m).sum()
                agg["cp_" + key + "acc"] += (ok * in_prompt).sum()
            agg["n"] += m.sum()
            agg["n_cp"] += in_prompt.sum()
            xla_sync(device)
        agg = {k: float(v) for k, v in agg.items()}  # single host transfer per source
        out[name] = {k: round(agg[k] / max(agg["n_cp" if k.startswith("cp_") else "n"], 1), 4) for k in agg if k not in ("n", "n_cp")}
        out[name]["n_tokens"] = int(agg["n"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-config", required=True)
    ap.add_argument("--tok-ckpt", required=True)
    ap.add_argument("--train-pairs", required=True)
    ap.add_argument("--train-codes", required=True)
    ap.add_argument("--val-pairs", required=True)
    ap.add_argument("--val-codes", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-prompt", action="store_true", help="control: mask the prompt")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--p-onpolicy", type=float, default=0.45)
    ap.add_argument("--p-synth", type=float, default=0.45)
    ap.add_argument("--synth-max-rate", type=float, default=0.15)
    ap.add_argument("--pad-id", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true", help="one forward+backward on one micro-batch, no optimizer step, then exit")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = get_device(args.device)
    vq = load_vqvae(args.model_config, args.tok_ckpt, device)
    use_prompt = not args.no_prompt
    pad_id = args.pad_id
    head = PromptCopyHead(dim=vq.embed_dim, n_head=8, n_layer=2, prompt_len=256).to(device)
    n_params = sum(p.numel() for p in head.parameters())
    print(f"PromptCopyHead params: {n_params / 1e6:.2f}M  use_prompt={use_prompt}")

    tr_pairs, va_pairs = torch.load(args.train_pairs, weights_only=False), torch.load(args.val_pairs, weights_only=False)
    tr_codes, va_codes = torch.load(args.train_codes, weights_only=False), torch.load(args.val_codes, weights_only=False)
    assert len(tr_codes["clean_idx"]) == len(tr_pairs["target_ids"]), "train cache was made with --max-pairs?"
    ks = tr_codes["ks"]
    knn = build_codebook_knn_tables(vq.vq, k=8)

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    warm = 100

    def lr_at(step):
        if step < warm:
            return args.lr * (step + 1) / warm
        return 0.1 * args.lr + 0.9 * args.lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(args.steps - warm, 1)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_eval = evaluate(vq, head, va_pairs, va_codes, device, pad_id, use_prompt)
    print("step 0 (== plain decoder):", json.dumps({k: {"ce": v["base_ce"], "acc": v["base_acc"], "cp_acc": v["cp_base_acc"]} for k, v in base_eval.items()}))
    N = len(tr_pairs["target_ids"])
    best, history, t0 = float("inf"), [], time.perf_counter()
    head.train()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        run = torch.zeros((), device=device)
        for _ in range(args.grad_accum):
            sel = torch.randint(0, N, (args.batch_size,))
            pfx = tr_pairs["prefix_ids"][sel].to(device).long()
            tgt = tr_pairs["target_ids"][sel].to(device).long()
            clean = tr_codes["clean_idx"][sel].to(device).long()
            k = ks[torch.randint(0, len(ks), ()).item()]
            onp = tr_codes["pred_idx"][k][sel].to(device).long()
            synth = corrupt_fine_codes(clean, vq.vq, {9, 10, 11}, knn, max_rate=args.synth_max_rate, knn_prob=0.8)
            r = torch.rand(args.batch_size, 1, device=device)
            idx = torch.where(r < args.p_onpolicy, onp, torch.where(r < args.p_onpolicy + args.p_synth, synth, clean))
            with get_autocast(device, True, 'bf16'):
                logits, _ = head_logits(vq, head, idx, pfx, pad_id, use_prompt)
            w, _ = token_weights(tgt, pfx, pad_id)
            ce = F.cross_entropy(logits.float().transpose(1, 2), tgt, reduction="none")
            loss = (ce * w).sum() / w.sum() / args.grad_accum
            loss.backward()
            run += loss.detach()
            if args.dry_run:
                gn = torch.nn.utils.clip_grad_norm_(head.parameters(), 1e9)
                print(f"dry-run ok: loss={loss.item() * args.grad_accum:.4f} grad_norm={float(gn):.4f} "
                      f"peak_mem={torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else 0:.2f}GB")
                return
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        xla_sync(device)
        if (step + 1) % 50 == 0:
            print(f"step {step + 1}/{args.steps} loss={run.item():.4f} lr={lr_at(step):.2e} ({time.perf_counter() - t0:.0f}s)", flush=True)
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            head.eval()
            ev = evaluate(vq, head, va_pairs, va_codes, device, pad_id, use_prompt)
            head.train()
            score = sum(ev[f"B{k}"]["ce"] for k in ks if k >= 10)  # select on val fine-level CE, never on humaneval
            print(f"eval {step + 1}: " + json.dumps({k: {"ce": v["ce"], "acc": v["acc"], "cp_acc": v["cp_acc"]} for k, v in ev.items()}))
            history.append({"step": step + 1, "eval": ev})
            if score < best:
                best = score
                torch.save({"head": head.state_dict(), "step": step + 1, "use_prompt": use_prompt, "dim": vq.embed_dim,
                            "args": vars(args)}, out_dir / "prompt_head_best.pt")
    (out_dir / "history.json").write_text(json.dumps({"base": base_eval, "history": history}, indent=2), encoding="utf-8")
    print(f"done; best val fine-level CE sum {best:.4f} -> {out_dir / 'prompt_head_best.pt'}")


if __name__ == "__main__":
    main()
