"""Train VQ-VAE tokenizer stage for NCM (minimal from-scratch pipeline)."""

from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from models.vqvae import VQVAE
from utils.train_utils import (
    compute_level0_unigram,
    compute_token_unigram,
    cosine_lr,
    get_autocast,
    get_device,
    load_bin,
    load_checkpoint,
    load_yaml,
    resolve_path,
    resolve_special_token_ids,
    sample_batch,
    save_checkpoint,
    prune_step_checkpoints,
    set_lr,
    set_seed,
    validate_tokenizer_config,
)


import re

_CODE_SYNTAX_CHARS = set("{}()[]:;.,=+-*/<>\"'\n\t ")
_IDENT_TOKEN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def build_code_syntax_weights(data_dir: Path, vocab_size: int, weight: float, device, ident_weight: float = 1.0):
    """Build per-token CE weight tensor boosting code syntax/indent tokens and optionally ASCII identifiers."""
    if weight <= 1.0 and ident_weight <= 1.0:
        return None
    import pickle
    vocab_path = data_dir / f"bpe_vocab_{vocab_size}.pickle"
    if not vocab_path.is_file():
        print(f"warning: {vocab_path} not found; disabling code_syntax_loss_weight / code_ident_loss_weight")
        return None
    vocab = pickle.loads(vocab_path.read_bytes())
    w = torch.ones(int(vocab_size), dtype=torch.float32, device=device)
    boosted_syn = 0
    boosted_id = 0
    for tid, raw in vocab.items():
        if not (0 <= int(tid) < int(vocab_size)):
            continue
        try:
            s = raw.decode("utf-8", errors="ignore")
        except Exception:
            continue
        if not s:
            continue
        if weight > 1.0 and all(ch in _CODE_SYNTAX_CHARS for ch in s):
            w[int(tid)] = float(weight)
            boosted_syn += 1
        elif ident_weight > 1.0 and _IDENT_TOKEN_RE.match(s.strip()):
            w[int(tid)] = float(ident_weight)
            boosted_id += 1
    msg = f"code_syntax_loss_weight={weight}: boosted {boosted_syn}/{vocab_size} syntax/indent tokens"
    if ident_weight > 1.0:
        msg += f" | code_ident_loss_weight={ident_weight}: boosted {boosted_id}/{vocab_size} ASCII identifier tokens"
    print(msg)
    return w


@torch.no_grad()
def estimate_loss(model, data, cfg, device, ce_weight=None):
    model.eval()
    ce_losses = []
    vq_losses = []
    total_losses = []
    last_per_lvl = []
    for _ in range(int(cfg.train.eval_batches)):
        x = sample_batch(data, int(cfg.train.batch_size), int(cfg.model.context_length), device)
        with get_autocast(device, bool(cfg.train.amp), str(cfg.train.amp_dtype)):
            logits, vq_loss, per_lvl_util, _, _ = model(x)
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1), weight=ce_weight)
            loss = ce + vq_loss
        ce_losses.append(float(ce.item()))
        vq_losses.append(float(vq_loss.item()))
        total_losses.append(float(loss.item()))
        last_per_lvl = [float(u) for u in per_lvl_util]
    model.train()
    n = max(len(total_losses), 1)
    return {
        "val_loss": float(sum(total_losses) / n),
        "val_ce_loss": float(sum(ce_losses) / n),
        "val_vq_loss": float(sum(vq_losses) / n),
        "per_level_util": last_per_lvl,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--stop-after-hours", type=float, default=0.0,
                    help="save a resumable tokenizer_step_<N>.pt and exit after this many hours (Kaggle 12h sessions); 0 = off")
    args = ap.parse_args()
    deadline = time.monotonic() + args.stop_after_hours * 3600 if args.stop_after_hours > 0 else None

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
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    print(f"device={device}")

    data_dir = resolve_path(root, cfg.data.dir)
    train_data = load_bin(data_dir / cfg.data.train_bin, str(cfg.data.dtype), device=device)
    val_data = load_bin(data_dir / cfg.data.val_bin, str(cfg.data.dtype), device=device)
    if isinstance(train_data, torch.Tensor):
        print(f"preloaded train_data ({len(train_data):,} tok) on {train_data.device}, val_data on {val_data.device}")

    model = VQVAE(**OmegaConf.to_container(cfg.model, resolve=True)).to(device)
    syntax_w = float(cfg.train.get("code_syntax_loss_weight", 1.0) or 1.0)
    ident_w = float(cfg.train.get("code_ident_loss_weight", 1.0) or 1.0)
    ce_weight = build_code_syntax_weights(data_dir, int(cfg.model.in_vocab_size), syntax_w, device, ident_weight=ident_w)
    use_scaler = device.type == "cuda" and bool(cfg.train.amp) and str(cfg.train.amp_dtype) == "fp16"
    adamw_kwargs = dict(lr=float(cfg.train.lr), betas=(0.9, 0.95), weight_decay=float(cfg.train.weight_decay))
    if device.type == "cuda" and not use_scaler:
        adamw_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(model.parameters(), **adamw_kwargs)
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
    running_ce = 0.0
    running_vq = 0.0
    for step in range(start_step, total_steps):
        lr = cosine_lr(step, total_steps, float(cfg.train.lr), float(cfg.train.min_lr), int(cfg.train.warmup_steps))
        set_lr(optimizer, lr)
        # Keep fine_drop annealing keyed to optimizer step (not micro-batch count) so L4/A100/G4 match.
        if hasattr(model.vq, "_fd_step"):
            model.vq._fd_step.fill_(step)

        per_level_util = []
        global_util = 0.0
        for _ in range(grad_accum):
            x = sample_batch(train_data, int(cfg.train.batch_size), int(cfg.model.context_length), device)
            with get_autocast(device, bool(cfg.train.amp), str(cfg.train.amp_dtype)):
                logits, vq_loss, per_level_util, global_util, _ = model(x)
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1), weight=ce_weight)
                loss = (ce + vq_loss) / grad_accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running += float(loss.item())
            running_ce += float(ce.item()) / grad_accum
            running_vq += float(vq_loss.item()) / grad_accum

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
            avg_ce = running_ce / log_every
            avg_vq = running_vq / log_every
            min_lvl_u = min(per_level_util) if per_level_util else 0.0
            rec = {
                "step": step + 1,
                "lr": lr,
                "train_loss": avg,
                "ce_loss": avg_ce,
                "vq_loss": avg_vq,
                "codebook_util": float(global_util),
                "min_level_util": float(min_lvl_u),
            }
            print(
                f"step {step+1}/{total_steps} lr={lr:.6g} loss={avg:.4f} "
                f"(ce={avg_ce:.4f} vq={avg_vq:.4f}) util={float(global_util):.3f} min_lvl={min_lvl_u:.3f}"
            )
            history.append(rec)
            running = 0.0
            running_ce = 0.0
            running_vq = 0.0

        if (step + 1) % eval_every == 0 or step + 1 == total_steps:
            val_metrics = estimate_loss(model, val_data, cfg, device, ce_weight=ce_weight)
            val_loss = val_metrics["val_loss"]
            lvl_str = ",".join(f"{u:.2f}" for u in val_metrics["per_level_util"])
            print(
                f"eval step {step+1}: val_loss={val_loss:.4f} "
                f"(ce={val_metrics['val_ce_loss']:.4f} vq={val_metrics['val_vq_loss']:.4f}) "
                f"per_lvl_util=[{lvl_str}]"
            )
            history.append({"step": step + 1, **val_metrics})
            if val_loss < best_val:
                best_val = val_loss
                payload_extra = {"config": OmegaConf.to_container(cfg, resolve=True), "history": history, "best_val_loss": best_val}
                save_checkpoint(out_dir / "tokenizer_best.pt", model, optimizer=optimizer, step=step, extra=payload_extra, scaler=scaler)

        out_of_time = deadline is not None and step + 1 < total_steps and time.monotonic() >= deadline
        if (step + 1) % save_every == 0 or step + 1 == total_steps or out_of_time:
            ckpt_path = out_dir / f"tokenizer_step_{step+1}.pt"
            payload_extra = {"config": OmegaConf.to_container(cfg, resolve=True), "history": history, "best_val_loss": best_val}
            save_checkpoint(ckpt_path, model, optimizer=optimizer, step=step, extra=payload_extra, scaler=scaler)
            save_checkpoint(out_dir / "tokenizer.pt", model, optimizer=optimizer, step=step, extra=payload_extra, scaler=scaler)
            keep_k = int(cfg.train.get("keep_last_k", 2))
            prune_step_checkpoints(out_dir, "tokenizer", keep_last_k=keep_k)
            print(f"saved {ckpt_path}")
        if out_of_time:
            print(f"stopped at step {step+1}/{total_steps} (--stop-after-hours {args.stop_after_hours}); resume with --resume {ckpt_path}")
            return

    try:
        _, pad_id = resolve_special_token_ids(data_dir, cfg)
        unigram = compute_level0_unigram(model, train_data, int(cfg.train.batch_size), int(cfg.model.context_length), device, num_batches=min(64, max(8, int(cfg.train.eval_batches))))
        token_unigram = compute_token_unigram(train_data, int(cfg.model.in_vocab_size), ignore_ids=(int(pad_id),))
        torch.save(
            {
                "level0_unigram": unigram.cpu(),
                "token_unigram": token_unigram.cpu(),
                "config": OmegaConf.to_container(cfg, resolve=True),
            },
            out_dir / "level0_unigram.pt",
        )
        print(f"saved {out_dir / 'level0_unigram.pt'} (with token_unigram)")
    except Exception as e:
        print(f"warning: could not compute level0/token unigram: {e}")

    (out_dir / "metrics.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done. tokenizer saved to {out_dir / 'tokenizer.pt'}")


if __name__ == "__main__":
    main()

