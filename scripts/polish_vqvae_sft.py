"""Stage 1.5: Micro-polish a trained VQ-VAE tokenizer on SFT targets + general mix.

Fixes the Round-1 discovery where Stage 1 VQ-VAE had never seen `<|think|>`, `<|/think|>`,
`<|answer|>`, `<|/answer|>` during Wikipedia+Code pretraining, causing it to map all four
tags to random tokens (`Raises`, `hidden`, spaces, newline).

Example:
  python scripts/polish_vqvae_sft.py \
      --config configs/train/thai_en_code_med512_tok_polish.yaml \
      --init-ckpt outputs/train/thai_en_code_med512/tokenizer/tokenizer_best.pt \
      --device cuda
"""

from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import pickle
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from models.vqvae import VQVAE
from scripts.train_generator import build_codebook_knn_tables
from tokenization.bpe_tokenizer import (
    BPETokenizer,
    LEGACY_GPT2_PRETOKENIZE_PATTERN,
    THAI_CODE_PRETOKENIZE_PATTERN,
    THAI_CODE_V2_PRETOKENIZE_PATTERN,
)
from utils.train_utils import (
    cosine_lr,
    get_autocast,
    get_device,
    load_bin,
    load_checkpoint,
    load_conditional_pairs,
    load_yaml,
    resolve_path,
    sample_batch,
    save_checkpoint,
    set_lr,
    set_seed,
)

PROBE_TEXT = (
    "<|think|>\nก่อนอื่น ฉันต้องคำนวณ 80 * 4 = 320\n<|/think|>\n"
    "<|answer|>\n```python\ndef add(a, b):\n    return a + b\n```\n<|/answer|>"
)


def _load_bpe(data_dir: Path, vocab_size: int) -> tuple[BPETokenizer, dict]:
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    vocab = pickle.loads((data_dir / f"bpe_vocab_{vocab_size}.pickle").read_bytes())
    merges = pickle.loads((data_dir / f"bpe_merges_{vocab_size}.pickle").read_bytes())
    pat_name = meta.get("pretokenizer", "thai_code_v2")
    pat = meta.get("pretokenize_pattern") or {
        "thai_code_v2": THAI_CODE_V2_PRETOKENIZE_PATTERN,
        "thai_code": THAI_CODE_PRETOKENIZE_PATTERN,
    }.get(pat_name, LEGACY_GPT2_PRETOKENIZE_PATTERN)
    return BPETokenizer(vocab, merges, special_tokens=meta["special_tokens"], pretokenize_pattern=pat), meta


def build_special_tag_weights(
    tok: BPETokenizer,
    vocab_size: int,
    boost: float,
    device,
    pad_weight: float = 1.0,
    think_start_boost: float | None = None,
    think_end_boost: float | None = None,
):
    w = torch.ones(int(vocab_size), dtype=torch.float32, device=device)
    boosted_ids = []
    for key, token_str in tok.special_tokens.items():
        tid = tok.special_token_ids.get(token_str)
        if tid is None or not (0 <= int(tid) < int(vocab_size)):
            continue
        if key == "pad_token":
            w[int(tid)] = float(pad_weight)
            continue
        mult = float(boost)
        if key == "think_start" and think_start_boost is not None:
            mult = float(think_start_boost)
        elif key == "think_end" and think_end_boost is not None:
            mult = float(think_end_boost)
        w[int(tid)] = mult
        boosted_ids.append((key, int(tid), mult))
    return w, boosted_ids


@torch.no_grad()
def eval_general_ce(
    model: VQVAE,
    val_bin,
    ctx_len: int,
    device,
    *,
    batch_size: int = 8,
    n_batches: int = 4,
    amp: bool = False,
    amp_dtype: str = "bf16",
    corrupt_levels: set[int] | None = None,
    knn_tables: list[torch.Tensor] | None = None,
    corrupt_rate: float = 0.0,
    knn_prob: float = 0.8,
    corrupt_seed: int = 12345,
) -> float | None:
    """Measure deterministic reconstruction CE on fixed general val.bin windows (clean or L9-L11 corrupted)."""
    if val_bin is None or len(val_bin) < ctx_len:
        return None
    n_windows = len(val_bin) // ctx_len
    total_windows = min(n_windows, max(1, int(batch_size) * int(n_batches)))
    if total_windows <= 0:
        return None
    was_training = model.training
    vq_was_training = model.vq.training
    model.eval()
    losses = []
    # Spread indices evenly across val.bin so every gate step compares the exact same windows.
    step_stride = max(1, n_windows // total_windows)
    indices = [min(i * step_stride, n_windows - 1) for i in range(total_windows)]
    do_corrupt = bool(corrupt_levels and corrupt_rate > 0.0)
    if do_corrupt:
        rng_state = torch.random.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
        torch.manual_seed(int(corrupt_seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(corrupt_seed))
    try:
        for start in range(0, len(indices), max(1, int(batch_size))):
            chunk = indices[start : start + max(1, int(batch_size))]
            rows = [val_bin[idx * ctx_len : (idx + 1) * ctx_len] for idx in chunk]
            if isinstance(rows[0], torch.Tensor):
                x = torch.stack(rows, dim=0).to(device=device, dtype=torch.long)
            else:
                import numpy as np
                x = torch.from_numpy(np.stack(rows, axis=0).astype("int64")).to(device=device, dtype=torch.long)
            with get_autocast(device, amp, amp_dtype):
                if do_corrupt:
                    idx_c = model.encode(x)
                    idx_c = corrupt_fine_codes(
                        idx_c, model.vq, corrupt_levels, knn_tables,
                        max_rate=corrupt_rate, knn_prob=knn_prob,
                    )
                    logits = model.decoder(model.vq.idx_to_z_q(idx_c))
                else:
                    logits, _, _, _, _ = model(x)
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1))
            losses.append(float(ce.item()) * len(chunk))
    finally:
        if do_corrupt:
            torch.random.set_rng_state(rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(cuda_rng_state)
    if was_training:
        model.train()
        if not vq_was_training:
            model.vq.eval()
    return round(sum(losses) / max(len(indices), 1), 4)


def is_better_polish_candidate(
    cand: dict,
    best: dict,
    before_val_ce: float | None,
    max_val_ce_drift: float,
    *,
    prefer_corrupt_ce: bool = False,
) -> bool:
    """Accept a candidate if it improves target metric without drifting general val_ce beyond limit."""
    cand_tags = int(cand["special_tags_exact"])
    best_tags = int(best["special_tags_exact"])
    cand_acc = float(cand["probe_token_accuracy"])
    best_acc = float(best["probe_token_accuracy"])
    cand_ce = cand.get("val_ce")
    best_ce = best.get("val_ce")

    # Never stay trapped at incomplete special tags just because val_ce drifted slightly.
    if cand_tags > best_tags:
        return True
    if cand_tags < best_tags:
        return False

    cand_drifted = before_val_ce is not None and cand_ce is not None and float(cand_ce) > float(before_val_ce) + float(max_val_ce_drift)
    best_drifted = before_val_ce is not None and best_ce is not None and float(best_ce) > float(before_val_ce) + float(max_val_ce_drift)
    if cand_drifted and not best_drifted:
        return False
    if best_drifted and not cand_drifted:
        return True

    if prefer_corrupt_ce:
        c_corr = cand.get("corrupt_val_ce")
        b_corr = best.get("corrupt_val_ce")
        if c_corr is not None and b_corr is not None:
            return float(c_corr) < float(b_corr)

    if cand_acc != best_acc:
        return cand_acc > best_acc
    if cand_ce is not None and best_ce is not None:
        return float(cand_ce) < float(best_ce)
    return False


@torch.no_grad()
def verify_special_tag_recon(model: VQVAE, tok: BPETokenizer, ctx_len: int, device, probe_text: str = PROBE_TEXT, freeze_vq: bool = False) -> dict:
    model.eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 1
    ids = tok.encode(probe_text)
    eff = min(len(ids), ctx_len)
    padded = ids[:ctx_len] + [pad_id] * max(0, ctx_len - len(ids))
    x = torch.tensor([padded], dtype=torch.long, device=device)
    pred = model.reconstruct(x)[0, :eff].argmax(dim=-1).tolist()
    gold = ids[:eff]
    target_tags = {
        tok.special_token_ids[t]: t
        for t in ("<|think|>", "<|/think|>", "<|answer|>", "<|/answer|>")
        if t in tok.special_token_ids
    }
    tag_results = {}
    tag_ok = 0
    tag_total = 0
    for g, p in zip(gold, pred):
        if g in target_tags:
            name = target_tags[g]
            ok = (g == p)
            tag_results[name] = {
                "gold_id": int(g),
                "pred_id": int(p),
                "pred_text": tok.decode([p], skip_special_tokens=False),
                "exact": ok,
            }
            tag_total += 1
            if ok:
                tag_ok += 1
    overall_acc = sum(1 for g, p in zip(gold, pred) if g == p) / max(eff, 1)
    model.train()
    if freeze_vq:
        model.vq.eval()
    return {
        "special_tags_exact": tag_ok,
        "special_tags_total": tag_total,
        "special_tag_accuracy": round(tag_ok / max(tag_total, 1), 4),
        "probe_token_accuracy": round(overall_acc, 4),
        "details": tag_results,
        "recon_preview": tok.decode(pred, skip_special_tokens=False),
    }


@torch.no_grad()
def corrupt_fine_codes(
    idx: torch.Tensor,
    vq,
    levels_to_corrupt: set[int],
    knn_tables: list[torch.Tensor] | None,
    *,
    max_rate: float = 0.15,
    knn_prob: float = 0.8,
) -> torch.Tensor:
    """Replace random code indices at fine levels with kNN codebook neighbors or uniform random codes.

    Each sample draws its own corruption rate uniformly from [0, max_rate]. Operates strictly in
    discrete idx space (no Gaussian noise on z) to match real generator argmax errors.
    """
    out = idx.clone()
    B = out.size(0)
    dev = out.device
    if B == 0 or max_rate <= 0.0 or not levels_to_corrupt:
        return out
    rates = torch.rand((B, 1), device=dev) * float(max_rate)
    offset = 0
    for lvl_i, lvl_len in enumerate(vq.levels):
        li = int(lvl_len)
        end = offset + li
        if lvl_i in levels_to_corrupt:
            mask = torch.rand((B, li), device=dev) < rates
            if mask.any():
                cur = out[:, offset:end]
                vocab_sz = int(vq.vqvae_vocab_sizes[lvl_i])
                rand_codes = torch.randint(0, vocab_sz, (B, li), device=dev)
                if knn_tables is not None and lvl_i < len(knn_tables) and knn_prob > 0.0:
                    tbl = knn_tables[lvl_i].to(dev)
                    nb_pick = torch.randint(0, tbl.size(1), (B, li), device=dev)
                    knn_codes = tbl[cur, nb_pick]
                    use_knn = torch.rand((B, li), device=dev) < float(knn_prob)
                    repl = torch.where(use_knn, knn_codes, rand_codes)
                else:
                    repl = rand_codes
                out[:, offset:end] = torch.where(mask, repl, cur)
        offset = end
    return out


def _parse_denoise_levels(val, n_levels: int) -> set[int]:
    if val is None:
        return set()
    if isinstance(val, str):
        raw = [int(p.strip()) for p in val.split(",") if p.strip()]
    else:
        raw = [int(p) for p in val]
    return {lv for lv in raw if 0 <= lv < n_levels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--init-ckpt", required=True, help="Stage 1 tokenizer_best.pt (or Stage 1.5 tokenizer_polished.pt)")
    ap.add_argument("--out-ckpt", default=None, help="Override output checkpoint path")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--freeze-vq", action="store_true", help="Freeze VQ codebook & EMA buffers (keeps Stage 2 generator aligned and prevents val_ce drift)")
    ap.add_argument("--freeze-encoder", action="store_true", help="Also freeze encoder so vq loss stays locked and decoder learns special tags without hurting code recon")
    ap.add_argument("--denoise-decoder", action="store_true", help="Train decoder only on idx-corrupted fine levels (forces freeze_vq + freeze_encoder)")
    ap.add_argument("--denoise-clean-prob", type=float, default=None, help="Fraction of batches kept 100%% clean (default 0.4)")
    ap.add_argument("--denoise-max-rate", type=float, default=None, help="Max per-sample corruption rate sampled from [0, max_rate] (default 0.15)")
    ap.add_argument("--denoise-levels", default=None, help="Comma-separated level indices to corrupt (default 9,10,11)")
    ap.add_argument("--denoise-knn-prob", type=float, default=None, help="Probability of replacing with kNN codebook neighbor vs uniform random (default 0.8)")
    ap.add_argument("--denoise-knn-k", type=int, default=None, help="Number of nearest codebook neighbors (default 8)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = load_yaml(args.config)
    set_seed(int(cfg.train.get("seed", 1337)))
    device = get_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_dir = resolve_path(root, cfg.data.dir)
    sft_dir = resolve_path(root, cfg.data.sft_dir)
    tok, _ = _load_bpe(data_dir, int(cfg.model.in_vocab_size))
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 1

    # Always disable fine_drop during Stage 1.5 polish for crisp special-tag & Thai/number reconstruction.
    vq_dict = OmegaConf.to_container(cfg.model, resolve=True)
    fd_cfg = vq_dict.get("vector_quantizer_config", {}).get("aux", {}).get("fine_drop")
    if isinstance(fd_cfg, dict):
        fd_cfg["prob_start"] = 0.0
        fd_cfg["prob"] = 0.0
        fd_cfg["anneal_steps"] = 0

    model = VQVAE(**vq_dict).to(device)
    load_checkpoint(resolve_path(root, args.init_ckpt), model=model, map_location=device, strict=True)
    denoise_decoder = bool(args.denoise_decoder or cfg.train.get("denoise_decoder", False))
    freeze_vq = bool(denoise_decoder or args.freeze_vq or cfg.train.get("freeze_vq", False))
    if freeze_vq:
        for p in model.vq.parameters():
            p.requires_grad = False
        model.vq.eval()
        print("Stage 1.5 VQ-VAE polish: freeze_vq=True (VQ codebook & EMA buffers frozen for Stage 2 alignment)")
    freeze_encoder = bool(denoise_decoder or args.freeze_encoder or cfg.train.get("freeze_encoder", False))
    if freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False
        model.encoder.eval()
        print("Stage 1.5 VQ-VAE polish: freeze_encoder=True (encoder frozen; vq stays locked to Stage 2 codebook)")

    denoise_clean_prob = float(args.denoise_clean_prob if args.denoise_clean_prob is not None else cfg.train.get("denoise_clean_prob", 0.4))
    denoise_max_rate = float(args.denoise_max_rate if args.denoise_max_rate is not None else cfg.train.get("denoise_max_rate", 0.15))
    denoise_levels_raw = args.denoise_levels if args.denoise_levels is not None else cfg.train.get("denoise_levels", [9, 10, 11])
    denoise_levels = _parse_denoise_levels(denoise_levels_raw, len(model.vq.levels))
    denoise_knn_prob = float(args.denoise_knn_prob if args.denoise_knn_prob is not None else cfg.train.get("denoise_knn_prob", 0.8))
    denoise_knn_k = int(args.denoise_knn_k if args.denoise_knn_k is not None else cfg.train.get("denoise_knn_k", 8))
    denoise_knn_tables = None
    if denoise_decoder:
        if not denoise_levels:
            raise ValueError("--denoise-decoder requires at least one valid level in --denoise-levels")
        if denoise_knn_prob > 0.0:
            denoise_knn_tables = build_codebook_knn_tables(model.vq, k=denoise_knn_k)
        print(
            f"Stage 1.5 decoder denoising ENABLED: clean_prob={denoise_clean_prob} "
            f"max_rate={denoise_max_rate} levels={sorted(denoise_levels)} "
            f"knn_prob={denoise_knn_prob} knn_k={denoise_knn_k}"
        )

    train_bin = load_bin(data_dir / cfg.data.train_bin, str(cfg.data.dtype), device=device)
    val_bin_name = cfg.data.get("val_bin", "val.bin")
    val_bin_path = data_dir / val_bin_name if val_bin_name else None
    val_bin = (
        load_bin(val_bin_path, str(cfg.data.dtype), device=device)
        if (val_bin_path is not None and val_bin_path.is_file())
        else None
    )
    val_eval_batches = int(cfg.train.get("val_eval_batches", 4))
    val_eval_bs = int(cfg.train.get("val_eval_batch_size", 8))
    max_val_ce_drift = float(cfg.train.get("max_val_ce_drift", 0.15))

    sft_train = load_conditional_pairs(sft_dir / cfg.data.get("train_pairs", "train_pairs.pt"))
    sft_targets = sft_train["target_ids"]
    ctx_len = int(cfg.model.context_length)
    if sft_targets.shape[1] != ctx_len:
        raise ValueError(f"SFT target length ({sft_targets.shape[1]}) != VQ-VAE context_length ({ctx_len})")

    boost = float(cfg.train.get("special_tag_loss_weight", 6.0))
    think_s_boost = float(cfg.train.get("think_start_loss_weight", 24.0))
    think_e_boost = float(cfg.train.get("think_end_loss_weight", 16.0))
    pad_w = float(cfg.train.get("pad_loss_weight", 0.05))
    ce_weight, boosted = build_special_tag_weights(
        tok, int(cfg.model.in_vocab_size), boost, device,
        pad_weight=pad_w, think_start_boost=think_s_boost, think_end_boost=think_e_boost,
    )
    print(f"Stage 1.5 VQ-VAE polish: boosted {boosted} (pad_loss_weight={pad_w}, max_val_ce_drift={max_val_ce_drift})")

    # Separate think-containing SFT rows so non-think <|answer|> rows never drown out <|think|>.
    think_tid = tok.special_token_ids.get("<|think|>")
    think_targets = sft_targets[(sft_targets == int(think_tid)).any(dim=1)] if think_tid is not None else sft_targets[:0]
    if len(think_targets) > 0:
        print(f"Stage 1.5 VQ-VAE polish: think-balanced SFT pool {len(think_targets)}/{len(sft_targets)} rows contain <|think|>")

    before = verify_special_tag_recon(model, tok, ctx_len, device, freeze_vq=freeze_vq)
    if freeze_encoder:
        model.encoder.eval()
    # Snapshot discrete codes on a fixed batch so we can prove encoder+VQ remained bit-identical.
    check_n = min(4, len(sft_targets))
    check_x = sft_targets[:check_n].to(device=device, dtype=torch.long)
    with torch.no_grad():
        code_snapshot_before = model.encode(check_x).detach().clone()
    before_val_ce = eval_general_ce(
        model, val_bin, ctx_len, device,
        batch_size=val_eval_bs, n_batches=val_eval_batches,
        amp=bool(cfg.train.amp), amp_dtype=str(cfg.train.amp_dtype),
    )
    before_corrupt_ce = (
        eval_general_ce(
            model, val_bin, ctx_len, device,
            batch_size=val_eval_bs, n_batches=val_eval_batches,
            amp=bool(cfg.train.amp), amp_dtype=str(cfg.train.amp_dtype),
            corrupt_levels=denoise_levels, knn_tables=denoise_knn_tables,
            corrupt_rate=denoise_max_rate, knn_prob=denoise_knn_prob,
        )
        if denoise_decoder
        else None
    )
    before["val_ce"] = before_val_ce
    if before_corrupt_ce is not None:
        before["corrupt_val_ce"] = before_corrupt_ce
    val_ce_msg = f" val_ce={before_val_ce:.4f}" if before_val_ce is not None else ""
    corr_ce_msg = f" corrupt_val_ce={before_corrupt_ce:.4f}" if before_corrupt_ce is not None else ""
    print(f"BEFORE polish: special_tags={before['special_tags_exact']}/{before['special_tags_total']} probe_acc={before['probe_token_accuracy']:.4f}{val_ce_msg}{corr_ce_msg}")
    best_entry = {"step": 0, **before}
    out_path = resolve_path(root, args.out_ckpt or cfg.train.out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        out_path, model, optimizer=None, step=0,
        extra={"config": OmegaConf.to_container(cfg, resolve=True), "polish_eval": [best_entry]},
    )

    adamw_kwargs = dict(lr=float(cfg.train.lr), betas=(0.9, 0.95), weight_decay=float(cfg.train.weight_decay))
    if device.type == "cuda":
        adamw_kwargs["fused"] = True
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], **adamw_kwargs)

    total_steps = int(args.steps or cfg.train.max_steps)
    batch_size = int(cfg.train.batch_size)
    grad_accum = int(cfg.train.grad_accum)
    sft_prob = float(cfg.train.get("sft_mix_ratio", 0.5))
    log_every = int(cfg.train.get("log_every", 50))
    eval_every = int(cfg.train.get("eval_every", 250))

    n_sft = sft_targets.shape[0]
    bs_sft = max(1, min(batch_size - 1, int(round(batch_size * sft_prob)))) if batch_size > 1 else 1
    bs_gen = max(0, batch_size - bs_sft)

    model.train()
    if freeze_vq:
        model.vq.eval()
    if freeze_encoder:
        model.encoder.eval()
    optimizer.zero_grad(set_to_none=True)
    running_ce = running_vq = 0.0
    history = []

    for step in range(total_steps):
        lr = cosine_lr(step, total_steps, float(cfg.train.lr), float(cfg.train.min_lr), int(cfg.train.warmup_steps))
        set_lr(optimizer, lr)
        for _ in range(grad_accum):
            parts = []
            if bs_sft > 0:
                if len(think_targets) > 0 and bs_sft >= 2:
                    bs_think = bs_sft // 2
                    bs_any = bs_sft - bs_think
                    idx_t = torch.randint(0, len(think_targets), (bs_think,))
                    idx_a = torch.randint(0, n_sft, (bs_any,))
                    parts.append(think_targets[idx_t].to(device=device, dtype=torch.long))
                    parts.append(sft_targets[idx_a].to(device=device, dtype=torch.long))
                elif len(think_targets) > 0:
                    idx_t = torch.randint(0, len(think_targets), (bs_sft,))
                    parts.append(think_targets[idx_t].to(device=device, dtype=torch.long))
                else:
                    idx = torch.randint(0, n_sft, (bs_sft,))
                    parts.append(sft_targets[idx].to(device=device, dtype=torch.long))
            if bs_gen > 0:
                parts.append(sample_batch(train_bin, bs_gen, ctx_len, device))
            x = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
            with get_autocast(device, bool(cfg.train.amp), str(cfg.train.amp_dtype)):
                if denoise_decoder:
                    with torch.no_grad():
                        idx_codes = model.encode(x)
                        use_clean = torch.rand((), device=device).item() < denoise_clean_prob
                        if not use_clean:
                            idx_codes = corrupt_fine_codes(
                                idx_codes,
                                model.vq,
                                denoise_levels,
                                denoise_knn_tables,
                                max_rate=denoise_max_rate,
                                knn_prob=denoise_knn_prob,
                            )
                        z_q = model.vq.idx_to_z_q(idx_codes)
                    logits = model.decoder(z_q)
                    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1), weight=ce_weight)
                    vq_loss = ce.new_zeros(())
                    per_lvl_util = [1.0] * len(model.vq.levels)
                    global_util = 1.0
                    loss = ce / grad_accum
                else:
                    logits, vq_loss, per_lvl_util, global_util, _ = model(x)
                    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1), weight=ce_weight)
                    loss = (ce + vq_loss) / grad_accum
            loss.backward()
            running_ce += float(ce.item()) / grad_accum
            running_vq += float(vq_loss.item()) / grad_accum
        if float(cfg.train.grad_clip) > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if (step + 1) % log_every == 0 or step == 0:
            denom = log_every if (step + 1) % log_every == 0 else 1
            print(
                f"polish {step+1}/{total_steps} lr={lr:.6g} "
                f"ce={running_ce/denom:.4f} vq={running_vq/denom:.4f} "
                f"util={float(global_util):.3f} min_lvl={min(per_lvl_util):.3f}"
            )
            running_ce = running_vq = 0.0

        if (step + 1) % eval_every == 0 or step + 1 == total_steps:
            rep = verify_special_tag_recon(model, tok, ctx_len, device, freeze_vq=freeze_vq)
            if freeze_encoder:
                model.encoder.eval()
            val_ce = eval_general_ce(
                model, val_bin, ctx_len, device,
                batch_size=val_eval_bs, n_batches=val_eval_batches,
                amp=bool(cfg.train.amp), amp_dtype=str(cfg.train.amp_dtype),
            )
            corrupt_ce = (
                eval_general_ce(
                    model, val_bin, ctx_len, device,
                    batch_size=val_eval_bs, n_batches=val_eval_batches,
                    amp=bool(cfg.train.amp), amp_dtype=str(cfg.train.amp_dtype),
                    corrupt_levels=denoise_levels, knn_tables=denoise_knn_tables,
                    corrupt_rate=denoise_max_rate, knn_prob=denoise_knn_prob,
                )
                if denoise_decoder
                else None
            )
            rep["val_ce"] = val_ce
            if corrupt_ce is not None:
                rep["corrupt_val_ce"] = corrupt_ce
            entry = {"step": step + 1, **rep}
            mark = ""
            if is_better_polish_candidate(
                entry, best_entry, before_val_ce, max_val_ce_drift,
                prefer_corrupt_ce=denoise_decoder,
            ):
                best_entry = entry
                save_checkpoint(
                    out_path, model, optimizer=None, step=step,
                    extra={"config": OmegaConf.to_container(cfg, resolve=True), "polish_eval": history + [entry]},
                )
                mark = " *NEW BEST*"
            elif before_val_ce is not None and val_ce is not None and val_ce > before_val_ce + max_val_ce_drift:
                mark = " [drift guard]"
            vc_msg = f" val_ce={val_ce:.4f}" if val_ce is not None else ""
            cc_msg = f" corrupt_val_ce={corrupt_ce:.4f}" if corrupt_ce is not None else ""
            print(
                f"  gate step {step+1}: special_tags={rep['special_tags_exact']}/{rep['special_tags_total']} "
                f"probe_acc={rep['probe_token_accuracy']:.4f}{vc_msg}{cc_msg}{mark}"
            )
            history.append(entry)

    # Hard proof: encoder+VQ discrete codes must be bit-identical when frozen.
    if freeze_vq and freeze_encoder:
        model.eval()
        with torch.no_grad():
            code_snapshot_after = model.encode(check_x)
        if not torch.equal(code_snapshot_before, code_snapshot_after):
            n_diff = int((code_snapshot_before != code_snapshot_after).sum().item())
            raise RuntimeError(f"Code invariance FAILED after training: {n_diff}/{code_snapshot_before.numel()} codes changed!")
        print(f"SANITY code invariance PASSED: {code_snapshot_before.numel()}/{code_snapshot_before.numel()} codes bit-identical.")

    after = best_entry
    eval_path = out_path.parent / "polish_eval.json"
    eval_path.write_text(json.dumps({"before": before, "best": after, "history": history}, ensure_ascii=False, indent=2), encoding="utf-8")
    after_vc = f" val_ce={after['val_ce']:.4f}" if after.get("val_ce") is not None else ""
    print(f"BEST polish (step {after['step']}): special_tags={after['special_tags_exact']}/{after['special_tags_total']} probe_acc={after['probe_token_accuracy']:.4f}{after_vc}")
    print(f"saved {out_path} and {eval_path}")


if __name__ == "__main__":
    main()
