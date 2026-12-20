"""Train Next-Concept generator on top of a trained/frozen VQ-VAE tokenizer."""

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

from models.next_concept import NextConceptTransformer
from models.vqvae import VQVAE
from utils.train_utils import (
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
    validate_generator_config,
)


def build_model(cfg, device, root: Path):
    vqvae = VQVAE(**OmegaConf.to_container(cfg.vqvae, resolve=True)).to(device)
    tok_ckpt = resolve_path(root, cfg.tokenizer.checkpoint_path)
    load_checkpoint(tok_ckpt, model=vqvae, map_location=device, strict=True)
    vqvae.eval()
    for p in vqvae.parameters():
        p.requires_grad = False

    model = NextConceptTransformer(vqvae_local=vqvae, config=OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))).to(device)
    return model, vqvae


def build_target_layout(model, cfg):
    vocab_sizes = []
    if bool(getattr(cfg.model, "predict_level0", False)):
        l0_vocab = int(model.vqvae_local[0].vq.vqvae_vocab_sizes[0])
        vocab_sizes.extend([l0_vocab] * int(model.levels[0]))
    for i, l in enumerate(model.levels[model._lvl_first:]):
        vocab_sizes.extend([int(model.vocab_sizes[i])] * int(l))
    return vocab_sizes


def compute_loss(model, x, cfg, layout=None, return_per_position=False):
    # x: [B, seq_len] pre-tokenizer ids
    vqvae = model.vqvae_local[0]
    with torch.no_grad():
        idx = vqvae.encode(x)  # [B, total_levels_len]
        ncm_in, _ = vqvae.get_ncm_inputs(x)

        prefix = torch.full((x.shape[0], int(cfg.model.prefix_len)), int(cfg.model.prefix_pad_token_id), device=x.device)
        z_prefix = vqvae.encoder.wte(prefix)

        # targets: next-level codes; for query_level0=true, predict_level0=false this excludes level0
        if bool(getattr(cfg.model, "query_level0", False)) and not bool(getattr(cfg.model, "predict_level0", False)):
            targets = idx[:, model.levels[0]:]
        elif bool(getattr(cfg.model, "predict_level0", False)) and not bool(getattr(cfg.model, "query_level0", False)):
            targets = idx
        else:
            targets = idx

    inp = torch.cat([z_prefix, ncm_in], dim=1)
    logits = model(inp)  # [B, T, max_vocab]

    vocab_sizes = layout or build_target_layout(model, cfg)
    if logits.shape[1] != len(vocab_sizes):
        raise RuntimeError(f"Logit positions ({logits.shape[1]}) != expected ({len(vocab_sizes)}). Check model config.")
    if targets.shape[1] != len(vocab_sizes):
        if targets.shape[1] > len(vocab_sizes):
            targets = targets[:, :len(vocab_sizes)]
        else:
            raise RuntimeError(f"Target positions ({targets.shape[1]}) < expected ({len(vocab_sizes)}). Check config alignment.")

    # Fast path when all target vocabs are same size (common case).
    if len(set(vocab_sizes)) == 1:
        vs = vocab_sizes[0]
        if not return_per_position:
            return F.cross_entropy(logits[:, :, :vs].reshape(-1, vs), targets.reshape(-1))
        per_pos = [F.cross_entropy(logits[:, i, :vs], targets[:, i]).detach() for i in range(len(vocab_sizes))]
        loss = torch.stack(per_pos).mean()
        return loss, [float(v.item()) for v in per_pos]

    per_pos = []
    total = logits.new_zeros(())
    for i, vs in enumerate(vocab_sizes):
        li = F.cross_entropy(logits[:, i, :vs], targets[:, i])
        per_pos.append(li)
        total = total + li
    loss = total / max(len(vocab_sizes), 1)
    if return_per_position:
        return loss, [float(v.item()) for v in per_pos]
    return loss


@torch.no_grad()
def estimate_loss(model, data, cfg, device, layout=None):
    model.eval()
    losses = []
    per_pos = None
    for _ in range(int(cfg.train.eval_batches)):
        x = sample_batch(data, int(cfg.train.batch_size), int(cfg.vqvae.context_length), device)
        with get_autocast(device, bool(cfg.train.amp), str(cfg.train.amp_dtype)):
            loss, pos_losses = compute_loss(model, x, cfg, layout=layout, return_per_position=True)
        losses.append(float(loss.item()))
        per_pos = pos_losses if per_pos is None else [a + b for a, b in zip(per_pos, pos_losses)]
    model.train()
    out = {"val_loss": float(sum(losses) / max(len(losses), 1))}
    if per_pos:
        denom = max(len(losses), 1)
        out["val_loss_per_position"] = [v / denom for v in per_pos]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = load_yaml(args.config)
    validate_generator_config(cfg)
    out_dir = resolve_path(root, cfg.train.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / "config.yaml")

    set_seed(int(cfg.train.get("seed", 1337)))
    device = get_device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"device={device}")

    data_dir = resolve_path(root, cfg.data.dir)
    train_data = load_bin(data_dir / cfg.data.train_bin, str(cfg.data.dtype))
    val_data = load_bin(data_dir / cfg.data.val_bin, str(cfg.data.dtype))

    model, _ = build_model(cfg, device, root)
    layout = build_target_layout(model, cfg)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=float(cfg.train.lr), betas=(0.9, 0.95), weight_decay=float(cfg.train.weight_decay))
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
    for step in range(start_step, total_steps):
        lr = cosine_lr(step, total_steps, float(cfg.train.lr), float(cfg.train.min_lr), int(cfg.train.warmup_steps))
        set_lr(optimizer, lr)

        for _ in range(grad_accum):
            x = sample_batch(train_data, int(cfg.train.batch_size), int(cfg.vqvae.context_length), device)
            with get_autocast(device, bool(cfg.train.amp), str(cfg.train.amp_dtype)):
                loss = compute_loss(model, x, cfg, layout=layout) / grad_accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running += loss.item()

        if float(cfg.train.grad_clip) > 0:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), float(cfg.train.grad_clip))
        if scaler.is_enabled():
            scaler.step(optimizer); scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if (step + 1) % log_every == 0:
            avg = running / log_every
            print(f"step {step+1}/{total_steps} lr={lr:.6g} loss={avg:.4f}")
            history.append({"step": step + 1, "lr": lr, "train_loss": avg})
            running = 0.0

        if (step + 1) % eval_every == 0 or step + 1 == total_steps:
            metrics = estimate_loss(model, val_data, cfg, device, layout=layout)
            val_loss = float(metrics["val_loss"])
            print(f"eval step {step+1}: val_loss={val_loss:.4f}")
            history.append({"step": step + 1, **metrics})
            if val_loss < best_val:
                best_val = val_loss
                extra = {"config": OmegaConf.to_container(cfg, resolve=True), "history": history, "best_val_loss": best_val}
                save_checkpoint(out_dir / "generator_best.pt", model, optimizer=optimizer, step=step, extra=extra, scaler=scaler)

        if (step + 1) % save_every == 0 or step + 1 == total_steps:
            ckpt_path = out_dir / f"generator_step_{step+1}.pt"
            extra = {"config": OmegaConf.to_container(cfg, resolve=True), "history": history, "best_val_loss": best_val}
            save_checkpoint(ckpt_path, model, optimizer=optimizer, step=step, extra=extra, scaler=scaler)
            save_checkpoint(out_dir / "generator.pt", model, optimizer=optimizer, step=step, extra=extra, scaler=scaler)
            print(f"saved {ckpt_path}")

    (out_dir / "metrics.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done. generator saved to {out_dir / 'generator.pt'}")


if __name__ == "__main__":
    main()


