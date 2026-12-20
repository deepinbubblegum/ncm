"""Train VQ-VAE tokenizer stage for NCM (minimal from-scratch pipeline)."""

from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from models.vqvae import VQVAE
from utils.train_utils import (
    compute_level0_unigram,
    cosine_lr,
    get_autocast,
    get_device,
    load_bin,
    load_checkpoint,
    load_yaml,
    resolve_path,
    sample_batch,
    save_checkpoint,
    set_lr,
    set_seed,
    validate_tokenizer_config,
)


@torch.no_grad()
def estimate_loss(model, data, cfg, device):
    model.eval()
    losses = []
    for _ in range(int(cfg.train.eval_batches)):
        x = sample_batch(data, int(cfg.train.batch_size), int(cfg.model.context_length), device)
        with get_autocast(device, bool(cfg.train.amp), str(cfg.train.amp_dtype)):
            logits, vq_loss, _, _, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1)) + vq_loss
        losses.append(loss.item())
    model.train()
    return float(sum(losses) / max(len(losses), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = load_yaml(args.config)
    validate_tokenizer_config(cfg)
    out_dir = resolve_path(root, cfg.train.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / "config.yaml")

    seed = int(cfg.train.get("seed", 1337))
    set_seed(seed)
    device = get_device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"device={device}")

    data_dir = resolve_path(root, cfg.data.dir)
    train_data = load_bin(data_dir / cfg.data.train_bin, str(cfg.data.dtype))
    val_data = load_bin(data_dir / cfg.data.val_bin, str(cfg.data.dtype))

    model = VQVAE(**OmegaConf.to_container(cfg.model, resolve=True)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.train.lr), betas=(0.9, 0.95), weight_decay=float(cfg.train.weight_decay))
    use_scaler = device.type == "cuda" and bool(cfg.train.amp) and str(cfg.train.amp_dtype) == "fp16"
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

    start_step = 0
    history = []
    best_val = float("inf")
    if args.resume:
        ckpt = load_checkpoint(resolve_path(root, args.resume), model=model, optimizer=optimizer, map_location=device, scaler=scaler)
        start_step = int(ckpt.get("step", 0)) + 1
        history = list(ckpt.get("history", [])) if isinstance(ckpt, dict) else []
        best_val = float(ckpt.get("best_val_loss", best_val)) if isinstance(ckpt, dict) else best_val
        print(f"resumed from {args.resume} at step {start_step}")

    grad_accum = int(cfg.train.grad_accum)
    total_steps = int(cfg.train.max_steps)
    log_every = int(cfg.train.log_every)
    eval_every = int(cfg.train.eval_every)
    save_every = int(cfg.train.save_every)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    running = 0.0
    history = []
    for step in range(start_step, total_steps):
        lr = cosine_lr(step, total_steps, float(cfg.train.lr), float(cfg.train.min_lr), int(cfg.train.warmup_steps))
        set_lr(optimizer, lr)

        for _ in range(grad_accum):
            x = sample_batch(train_data, int(cfg.train.batch_size), int(cfg.model.context_length), device)
            with get_autocast(device, bool(cfg.train.amp), str(cfg.train.amp_dtype)):
                logits, vq_loss, _, global_util, _ = model(x)
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1))
                loss = (ce + vq_loss) / grad_accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running += loss.item()

        if float(cfg.train.grad_clip) > 0:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))

        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if (step + 1) % log_every == 0:
            avg = running / log_every
            rec = {"step": step + 1, "lr": lr, "train_loss": avg, "codebook_util": float(global_util)}
            print(f"step {step+1}/{total_steps} lr={lr:.6g} loss={avg:.4f} codebook_util~={float(global_util):.3f}")
            history.append(rec)
            running = 0.0

        if (step + 1) % eval_every == 0 or step + 1 == total_steps:
            val_loss = estimate_loss(model, val_data, cfg, device)
            print(f"eval step {step+1}: val_loss={val_loss:.4f}")
            history.append({"step": step + 1, "val_loss": val_loss})
            if val_loss < best_val:
                best_val = val_loss
                payload_extra = {"config": OmegaConf.to_container(cfg, resolve=True), "history": history, "best_val_loss": best_val}
                save_checkpoint(out_dir / "tokenizer_best.pt", model, optimizer=optimizer, step=step, extra=payload_extra, scaler=scaler)

        if (step + 1) % save_every == 0 or step + 1 == total_steps:
            ckpt_path = out_dir / f"tokenizer_step_{step+1}.pt"
            payload_extra = {"config": OmegaConf.to_container(cfg, resolve=True), "history": history, "best_val_loss": best_val}
            save_checkpoint(ckpt_path, model, optimizer=optimizer, step=step, extra=payload_extra, scaler=scaler)
            save_checkpoint(out_dir / "tokenizer.pt", model, optimizer=optimizer, step=step, extra=payload_extra, scaler=scaler)
            print(f"saved {ckpt_path}")

    try:
        unigram = compute_level0_unigram(model, train_data, int(cfg.train.batch_size), int(cfg.model.context_length), device, num_batches=min(64, max(8, int(cfg.train.eval_batches))))
        torch.save({"level0_unigram": unigram.cpu(), "config": OmegaConf.to_container(cfg, resolve=True)}, out_dir / "level0_unigram.pt")
        print(f"saved {out_dir / 'level0_unigram.pt'}")
    except Exception as e:
        print(f"warning: could not compute level0 unigram: {e}")

    (out_dir / "metrics.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done. tokenizer saved to {out_dir / 'tokenizer.pt'}")


if __name__ == "__main__":
    main()

