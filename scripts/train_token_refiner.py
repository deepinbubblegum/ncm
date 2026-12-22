"""Train the lightweight CausalTokenRefiner (~1.8M params) on top of a frozen VQ-VAE.

Fixes NCM's parallel token-doubling artifact (`== ==`, `word word`, `sorted(sortedxs)`)
by training a zero-init causal residual refiner conditioned on preceding tokens (with
explicit self-duplication & neighbor corruption simulating NCM parallel sampling errors)
while reusing frozen `vqvae.encoder.wte` and `vqvae.decoder.output_layer`.

Example (~3-5 min on RTX 3060 or L4/A100):
  python scripts/train_token_refiner.py \
      --tokenizer-config configs/train/thai_en_code_med512_tokenizer.yaml \
      --tokenizer-ckpt outputs/med512_eval_local/tokenizer.pt \
      --data-dir data/thai_en_code_mix_32k \
      --out-ckpt outputs/token_refiner/token_refiner.pt \
      --steps 1000 --device cuda
"""

from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from models.refiner import CausalTokenRefiner, build_ascii_ident_token_mask
from models.vqvae import VQVAE
from scripts.eval_thai_code import _load_bpe_from_dir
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


def corrupt_prev_tokens(
    x: torch.Tensor,
    vocab_size: int,
    *,
    p_dup: float = 0.15,
    p_rand: float = 0.08,
) -> torch.Tensor:
    """Build noisy `prev_ids` (unshifted) simulating NCM parallel doubling & neighbor errors."""
    noisy = x.clone()
    B, T = x.shape
    if p_dup > 0.0 and T > 1:
        # Copy token `t` onto position `t-1` so teacher-forced shifted input sees `prev == gold[t]`!
        dup_mask = torch.rand((B, T - 1), device=x.device) < float(p_dup)
        noisy[:, :-1] = torch.where(dup_mask, x[:, 1:], noisy[:, :-1])
    if p_rand > 0.0:
        rand_mask = torch.rand((B, T), device=x.device) < float(p_rand)
        rand_toks = torch.randint(0, int(vocab_size), (B, T), device=x.device, dtype=x.dtype)
        noisy = torch.where(rand_mask, rand_toks, noisy)
    return noisy


@torch.no_grad()
def evaluate_refiner(
    vqvae: VQVAE,
    refiner: CausalTokenRefiner,
    val_bin,
    ctx_len: int,
    device,
    *,
    batch_size: int = 8,
    n_batches: int = 6,
    amp: bool = True,
    amp_dtype: str = "bf16",
    dup_rate: float = 0.15,
) -> dict:
    """Compare frozen VQ-VAE vs refiner (parallel 1-pass) on fixed general val.bin windows."""
    refiner.eval()
    n_windows = len(val_bin) // ctx_len
    total_windows = min(n_windows, max(1, batch_size * n_batches))
    stride = max(1, n_windows // total_windows)
    indices = [min(i * stride, n_windows - 1) for i in range(total_windows)]

    base_ce_sum = ref_ce_sum = base_ok = ref_ok = dup_base_ok = dup_ref_ok = dup_tot = n_toks = 0
    for start in range(0, len(indices), batch_size):
        chunk = indices[start : start + batch_size]
        rows = [val_bin[idx * ctx_len : (idx + 1) * ctx_len] for idx in chunk]
        if isinstance(rows[0], torch.Tensor):
            x = torch.stack(rows, dim=0).to(device=device, dtype=torch.long)
        else:
            import numpy as np
            x = torch.from_numpy(np.stack(rows, axis=0).astype("int64")).to(device=device, dtype=torch.long)
        with get_autocast(device, amp, amp_dtype):
            z = vqvae._encode_pre_quant(x)
            z_q, *_ = vqvae.vq(z)
            dec_h = vqvae.decoder.forward_hidden(z_q)
            base_logits = vqvae.decoder.output_layer(dec_h)
            base_pred = base_logits.argmax(dim=-1)
            ref_logits = refiner.refine_parallel(
                dec_h, base_logits, vqvae.encoder.wte, vqvae.decoder.output_layer, base_tokens=base_pred
            )
            ref_pred = ref_logits.argmax(dim=-1)
            base_ce = F.cross_entropy(base_logits.reshape(-1, base_logits.size(-1)), x.reshape(-1), reduction="sum")
            ref_ce = F.cross_entropy(ref_logits.reshape(-1, ref_logits.size(-1)), x.reshape(-1), reduction="sum")
        base_ce_sum += float(base_ce.item())
        ref_ce_sum += float(ref_ce.item())
        base_ok += int((base_pred == x).sum().item())
        ref_ok += int((ref_pred == x).sum().item())
        # Track positions where base decoder itself doubled the previous token incorrectly.
        if x.size(1) > 1:
            base_dup_err = (base_pred[:, 1:] == base_pred[:, :-1]) & (x[:, 1:] != x[:, :-1])
            dup_tot += int(base_dup_err.sum().item())
            dup_base_ok += int(((base_pred[:, 1:] == x[:, 1:]) & base_dup_err).sum().item())
            dup_ref_ok += int(((ref_pred[:, 1:] == x[:, 1:]) & base_dup_err).sum().item())
        n_toks += int(x.numel())

    refiner.train()
    return {
        "base_ce": round(base_ce_sum / max(n_toks, 1), 4),
        "ref_ce": round(ref_ce_sum / max(n_toks, 1), 4),
        "base_acc": round(base_ok / max(n_toks, 1), 4),
        "ref_acc": round(ref_ok / max(n_toks, 1), 4),
        "dup_err_count": dup_tot,
        "dup_err_fixed": dup_ref_ok - dup_base_ok,
        "gate": round(float(refiner.gate.item()), 4),
    }


def corrupt_latent(
    z_q: torch.Tensor,
    *,
    noise_std: float = 0.0,
    swap_prob: float = 0.0,
) -> torch.Tensor:
    """Perturb quantized latent states before the decoder so errors appear in BOTH dec_hidden and logits."""
    out = z_q
    if noise_std > 0.0:
        scale = z_q.detach().float().std().clamp_min(1e-4).to(z_q.dtype)
        out = out + torch.randn_like(out) * (float(noise_std) * scale)
    if swap_prob > 0.0 and z_q.size(1) > 1:
        B, T, _ = z_q.shape
        mask = torch.rand((B, T, 1), device=z_q.device) < float(swap_prob)
        rand_pos = torch.randint(0, T, (B, T), device=z_q.device)
        gathered = out.gather(1, rand_pos.unsqueeze(-1).expand(-1, -1, out.size(-1)))
        out = torch.where(mask, gathered, out)
    return out


def corrupt_latent_mixed(
    vqvae: VQVAE,
    x: torch.Tensor,
    z_q: torch.Tensor,
    *,
    noise_std: float = 0.15,
    swap_prob: float = 0.08,
    knn_tables: list[torch.Tensor] | None = None,
    knn_swap_prob: float = 0.15,
    knn_last_levels: int = 2,
    drop_min_keep_frac: float = 0.7,
    mode_pick: int | None = None,
) -> tuple[torch.Tensor, str]:
    """Mixed refiner corruption: 1/3 level-drop truncation, 1/3 fine kNN codebook swap, 1/3 noise+swap."""
    pick_mode = int(mode_pick) if mode_pick is not None else int(torch.randint(0, 3, (1,)).item())
    vq = vqvae.vq
    n_lvl = len(vq.levels)
    if pick_mode == 0 and n_lvl >= 2:
        idx = vqvae.encode(x)
        min_k = max(1, int(round(n_lvl * float(drop_min_keep_frac))))
        max_k = max(min_k, n_lvl - 1)
        keep_k = int(torch.randint(min_k, max_k + 1, (1,)).item())
        B = idx.size(0)
        L_full = int(vq.levels[-1])
        z_hat = torch.zeros((B, L_full, z_q.size(-1)), device=z_q.device, dtype=z_q.dtype)
        offset = 0
        for lvl_i in range(keep_k):
            end = offset + int(vq.levels[lvl_i])
            z_lvl = vq.embeddings[lvl_i](idx[:, offset:end])
            z_hat, _ = vq.get_next_autoregressive_input(lvl_i, z_hat, z_lvl)
            offset = end
        return z_hat, f"drop@{keep_k}"
    if pick_mode == 1 and knn_tables is not None and n_lvl >= 1:
        idx = vqvae.encode(x)
        idx_mut = idx.clone()
        start_lvl = max(0, n_lvl - int(knn_last_levels))
        offset = 0
        for lvl_i, lvl_len in enumerate(vq.levels):
            end = offset + int(lvl_len)
            if lvl_i >= start_lvl and lvl_i < len(knn_tables):
                tbl = knn_tables[lvl_i].to(idx.device)
                mask = torch.rand((idx.size(0), int(lvl_len)), device=idx.device) < float(knn_swap_prob)
                pick = torch.randint(0, tbl.size(1), (idx.size(0), int(lvl_len)), device=idx.device)
                repl = tbl[idx[:, offset:end].clamp(0, tbl.size(0) - 1), pick].to(idx.dtype)
                idx_mut[:, offset:end] = torch.where(mask, repl, idx_mut[:, offset:end])
            offset = end
        B = idx_mut.size(0)
        L_full = int(vq.levels[-1])
        z_hat = torch.zeros((B, L_full, z_q.size(-1)), device=z_q.device, dtype=z_q.dtype)
        offset = 0
        for lvl_i, lvl_len in enumerate(vq.levels):
            end = offset + int(lvl_len)
            z_lvl = vq.embeddings[lvl_i](idx_mut[:, offset:end])
            z_hat, _ = vq.get_next_autoregressive_input(lvl_i, z_hat, z_lvl)
            offset = end
        return z_hat, "knn_swap"
    return corrupt_latent(z_q, noise_std=noise_std, swap_prob=swap_prob), "noise_swap"


def compute_refiner_copy_loss(
    refined_logits: torch.Tensor,
    base_logits: torch.Tensor,
    target_x: torch.Tensor,
    aux: dict | None,
    ce_weight: torch.Tensor,
    *,
    pad_id: int = 1,
    err_ce_weight: float = 4.0,
    keep_kl_weight: float = 2.0,
    copy_loss_weight: float = 1.0,
) -> torch.Tensor:
    """3-part loss: upweighted fix CE on base errors, KL preservation on base-correct tokens, and pointer/copy supervision."""
    B, T, V = refined_logits.shape
    base_pred = base_logits.argmax(dim=-1)
    is_err = (base_pred != target_x)
    active = (target_x != int(pad_id))

    tok_ce = F.cross_entropy(refined_logits.reshape(-1, V), target_x.reshape(-1), weight=ce_weight, reduction="none").reshape(B, T)
    pos_w = torch.where(is_err, float(err_ce_weight), 1.0)
    loss = (tok_ce * pos_w).mean()

    if keep_kl_weight > 0.0:
        keep_mask = active & (~is_err)
        if keep_mask.any():
            base_p = F.softmax(base_logits.detach().float(), dim=-1)
            ref_lp = F.log_softmax(refined_logits.float(), dim=-1)
            kl = (base_p * (base_p.clamp_min(1e-12).log() - ref_lp)).sum(dim=-1)
            loss = loss + float(keep_kl_weight) * (kl * keep_mask.float()).sum() / keep_mask.float().sum().clamp_min(1.0)

    if copy_loss_weight > 0.0 and aux is not None:
        p_ids = aux["p_ids"]        # [B, P]
        ptr_valid = aux["ptr_valid"] # [B, P] bool (non-pad ascii_ident)
        attn_probs = aux["attn_probs"]  # [B, T, P]
        p_copy = aux["p_copy"].squeeze(-1)  # [B, T]

        match = (target_x.unsqueeze(-1) == p_ids.unsqueeze(1)) & ptr_valid.unsqueeze(1)  # [B, T, P]
        can_copy = active & match.any(dim=-1)
        copy_target = (can_copy & is_err).float()
        p_c = p_copy.float().clamp(1e-6, 1.0 - 1e-6)
        ct = copy_target.float()
        bce = -(ct * p_c.log() + (1.0 - ct) * (1.0 - p_c).log())
        bce_loss = (bce * active.float()).sum() / active.float().sum().clamp_min(1.0)

        ptr_loss = refined_logits.new_zeros((), dtype=torch.float32)
        if can_copy.any():
            hit_prob = (attn_probs * match.float()).sum(dim=-1)
            ptr_loss = (-hit_prob.clamp_min(1e-8).log() * can_copy.float()).sum() / can_copy.float().sum().clamp_min(1.0)
        loss = loss + float(copy_loss_weight) * (bce_loss + ptr_loss)
    return loss


@torch.no_grad()
def evaluate_refiner_copy_pairs(
    vqvae: VQVAE,
    refiner: CausalTokenRefiner,
    val_pairs: dict,
    device,
    *,
    pad_id: int = 1,
    batch_size: int = 8,
    max_samples: int = 64,
    amp: bool = True,
    amp_dtype: str = "bf16",
    ident_token_mask: torch.Tensor | None = None,
    conf_threshold: float = 0.0,
) -> dict:
    """Measure copy-head recovery plus help/harm counts on conditional validation pairs."""
    refiner.eval()
    p_all = val_pairs["prefix_ids"]
    t_all = val_pairs["target_ids"]
    m_all = val_pairs.get("prefix_pad_mask")
    pred_idx_all = val_pairs.get("pred_idx")
    n = min(len(t_all), max_samples)
    base_ce_sum = ref_ce_sum = n_toks = copy_err_tot = copy_err_fixed = help_cnt = harm_cnt = 0
    for start in range(0, n, batch_size):
        p = p_all[start : start + batch_size].to(device=device, dtype=torch.long)
        x = t_all[start : start + batch_size].to(device=device, dtype=torch.long)
        pm = m_all[start : start + batch_size].to(device=device, dtype=torch.bool) if m_all is not None else (p == pad_id)
        with get_autocast(device, amp, amp_dtype):
            if pred_idx_all is not None:
                p_idx = pred_idx_all[start : start + batch_size].to(device=device, dtype=torch.long)
                z_q = vqvae.vq.idx_to_z_q(p_idx)
            else:
                z = vqvae._encode_pre_quant(x)
                z_q, *_ = vqvae.vq(z)
            dec_h = vqvae.decoder.forward_hidden(z_q)
            base_logits = vqvae.decoder.output_layer(dec_h)
            base_pred = base_logits.argmax(dim=-1)
            ref_logits = refiner.refine_parallel(
                dec_h, base_logits, vqvae.encoder.wte, vqvae.decoder.output_layer,
                base_tokens=base_pred, prefix_ids=p, prefix_pad_mask=pm,
                ident_token_mask=ident_token_mask, conf_threshold=conf_threshold,
            )
            ref_pred = ref_logits.argmax(dim=-1)
            active = x != pad_id
            base_ce = F.cross_entropy(base_logits.reshape(-1, base_logits.size(-1)), x.reshape(-1), reduction="none").reshape(x.shape)
            ref_ce = F.cross_entropy(ref_logits.reshape(-1, ref_logits.size(-1)), x.reshape(-1), reduction="none").reshape(x.shape)
        base_ce_sum += float((base_ce * active).sum().item())
        ref_ce_sum += float((ref_ce * active).sum().item())
        n_toks += int(active.sum().item())
        help_cnt += int((active & (base_pred != x) & (ref_pred == x)).sum().item())
        harm_cnt += int((active & (base_pred == x) & (ref_pred != x)).sum().item())
        in_pfx = (x.unsqueeze(-1) == p.masked_fill(pm, -1).unsqueeze(1)).any(dim=-1)
        copy_err = active & (base_pred != x) & in_pfx
        copy_err_tot += int(copy_err.sum().item())
        copy_err_fixed += int(((ref_pred == x) & copy_err).sum().item())
    refiner.train()
    return {
        "pair_base_ce": round(base_ce_sum / max(n_toks, 1), 4),
        "pair_ref_ce": round(ref_ce_sum / max(n_toks, 1), 4),
        "copy_err_count": copy_err_tot,
        "copy_err_fixed": copy_err_fixed,
        "help": help_cnt,
        "harm": harm_cnt,
        "net": help_cnt - harm_cnt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-config", required=True)
    ap.add_argument("--tokenizer-ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--sft-dir", default=None, help="Optional SFT dir with train_pairs.pt to mix in")
    ap.add_argument("--gen-errors-pt", default=None, help="Cached real generator B(11)/B(10) .pt from cache_gen_refiner_data.py")
    ap.add_argument("--out-ckpt", default="outputs/token_refiner/token_refiner.pt")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layer", type=int, default=2)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--use-prefix-copy", action="store_true", help="Enable prompt cross-attention + pointer-generator copy gate")
    ap.add_argument("--prefix-context-length", type=int, default=256)
    ap.add_argument("--latent-noise-std", type=float, default=0.15, help="Latent Gaussian noise scale (relative to latent std) for prefix-copy training")
    ap.add_argument("--latent-swap-prob", type=float, default=0.08, help="Latent position swap prob simulating real VQ code swaps")
    ap.add_argument("--mixed-corruption", action="store_true", help="Mix level-drop, codebook kNN swap, and noise+swap")
    ap.add_argument("--knn-k", type=int, default=8)
    ap.add_argument("--knn-swap-prob", type=float, default=0.15)
    ap.add_argument("--err-ce-weight", type=float, default=4.0)
    ap.add_argument("--keep-kl-weight", type=float, default=2.0)
    ap.add_argument("--copy-loss-weight", type=float, default=1.0)
    ap.add_argument("--conf-threshold", type=float, default=0.0, help="Optional inference confidence gate (keep base when max_prob >= tau)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=5.0e-4)
    ap.add_argument("--min-lr", type=float, default=5.0e-5)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--p-dup", type=float, default=0.15)
    ap.add_argument("--p-rand", type=float, default=0.08)
    ap.add_argument("--pad-id", type=int, default=1)
    ap.add_argument("--pad-loss-weight", type=float, default=0.15)
    ap.add_argument("--sft-mix-ratio", type=float, default=0.25)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--amp-dtype", default="bf16")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    set_seed(args.seed)
    device = get_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = load_yaml(args.tokenizer_config)
    model_cfg = cfg.model if "vector_quantizer_config" in cfg.model else cfg.tokenizer.vqvae
    vqvae = VQVAE(**OmegaConf.to_container(model_cfg, resolve=True)).to(device).eval()
    load_checkpoint(resolve_path(root, args.tokenizer_ckpt), model=vqvae, map_location=device, strict=True)
    for p in vqvae.parameters():
        p.requires_grad = False

    ctx_len = int(model_cfg.context_length)
    vocab_size = int(model_cfg.in_vocab_size)
    hidden_dim = int(model_cfg.embed_dim)

    refiner = CausalTokenRefiner(
        hidden_dim=hidden_dim,
        d_model=args.d_model,
        n_layer=args.n_layer,
        n_head=args.n_head,
        context_length=ctx_len,
        dropout=args.dropout,
        use_prefix_copy=bool(args.use_prefix_copy),
        prefix_context_length=int(args.prefix_context_length),
    ).to(device)
    n_params = sum(p.numel() for p in refiner.parameters())
    print(f"CausalTokenRefiner trainable params: {n_params/1e6:.2f}M (prefix_copy={bool(args.use_prefix_copy)}, reuses frozen wte & output_layer)")

    data_dir = resolve_path(root, args.data_dir)
    train_bin = load_bin(data_dir / "train.bin", "uint16", device=device)
    val_bin = load_bin(data_dir / "val.bin", "uint16", device=device)
    ident_token_mask = None
    refiner_knn_tables = None
    if args.mixed_corruption:
        from scripts.train_generator import build_codebook_knn_tables
        refiner_knn_tables = build_codebook_knn_tables(vqvae.vq, k=args.knn_k)
        print(f"Mixed refiner corruption enabled (level-drop + kNN-{args.knn_k} swap p={args.knn_swap_prob} + noise/swap)")
    if args.use_prefix_copy and (data_dir / f"bpe_vocab_{vocab_size}.pickle").is_file():
        pre_tok = _load_bpe_from_dir(data_dir, vocab_size)
        ident_token_mask = build_ascii_ident_token_mask(pre_tok, vocab_size, device=device)
        print(f"ASCII identifier pointer mask: {int(ident_token_mask.sum().item())}/{vocab_size} eligible tokens")
    sft_pairs = None
    sft_targets = None
    val_pairs = None
    if args.sft_dir:
        sft_dir_p = resolve_path(root, args.sft_dir)
        sft_path = sft_dir_p / "train_pairs.pt"
        if sft_path.is_file():
            sft_pairs = load_conditional_pairs(sft_path)
            sft_targets = sft_pairs["target_ids"]
            print(f"Mixing SFT pairs: {len(sft_targets)} rows (ratio={args.sft_mix_ratio})")
        val_p_path = sft_dir_p / "val_pairs.pt"
        if val_p_path.is_file():
            val_pairs = load_conditional_pairs(val_p_path)

    gen_err_train = None
    gen_err_val = None
    if args.gen_errors_pt:
        ge_path = resolve_path(root, args.gen_errors_pt)
        ge = torch.load(ge_path, map_location="cpu", weights_only=False)
        is_val = ge.get("is_val", torch.zeros(ge["target_ids"].size(0), dtype=torch.bool))
        tr_m = ~is_val
        va_m = is_val
        if tr_m.any():
            gen_err_train = {
                "prefix_ids": ge["prefix_ids"][tr_m],
                "prefix_pad_mask": ge["prefix_pad_mask"][tr_m],
                "target_ids": ge["target_ids"][tr_m],
                "pred_idx": ge["pred_idx"][tr_m],
            }
        if va_m.any():
            gen_err_val = {
                "prefix_ids": ge["prefix_ids"][va_m],
                "prefix_pad_mask": ge["prefix_pad_mask"][va_m],
                "target_ids": ge["target_ids"][va_m],
                "pred_idx": ge["pred_idx"][va_m],
            }
            val_pairs = gen_err_val
        print(
            f"Loaded real generator error cache {ge_path}: "
            f"train={int(tr_m.sum().item())} val={int(va_m.sum().item())} "
            f"(stats={ge.get('stats', {})})"
        )
        if not args.use_prefix_copy:
            print("WARNING: --gen-errors-pt is best used with --use-prefix-copy so the refiner sees prompts!")

    ce_weight = torch.ones(vocab_size, dtype=torch.float32, device=device)
    if 0 <= args.pad_id < vocab_size:
        ce_weight[args.pad_id] = float(args.pad_loss_weight)

    adamw_kwargs = dict(lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    if device.type == "cuda":
        adamw_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(refiner.parameters(), **adamw_kwargs)

    before = evaluate_refiner(vqvae, refiner, val_bin, ctx_len, device, amp=args.amp, amp_dtype=args.amp_dtype)
    if args.use_prefix_copy and val_pairs is not None:
        before.update(evaluate_refiner_copy_pairs(
            vqvae, refiner, val_pairs, device, pad_id=args.pad_id, amp=args.amp, amp_dtype=args.amp_dtype,
            ident_token_mask=ident_token_mask, conf_threshold=args.conf_threshold,
        ))
    print(f"BEFORE refiner: {before}")
    best_ce = before["pair_ref_ce"] if (args.use_prefix_copy and "pair_ref_ce" in before) else before["ref_ce"]
    out_path = resolve_path(root, args.out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_rep = {"step": 0, **before}
    save_checkpoint(out_path, refiner, optimizer=None, step=0, extra={"refiner_config": refiner.get_config(), "eval": best_rep})

    bs_sft = max(1, min(args.batch_size - 1, int(round(args.batch_size * args.sft_mix_ratio)))) if (sft_targets is not None and args.batch_size > 1) else 0
    bs_gen = args.batch_size - bs_sft

    refiner.train()
    running = 0.0
    history = []
    for step in range(args.steps):
        lr = cosine_lr(step, args.steps, args.lr, args.min_lr, args.warmup_steps)
        set_lr(optimizer, lr)
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            if gen_err_train is not None:
                n_ge = gen_err_train["target_ids"].size(0)
                idx = torch.randint(0, n_ge, (args.batch_size,))
                pfx = gen_err_train["prefix_ids"][idx].to(device=device, dtype=torch.long)
                pfx_pm = gen_err_train["prefix_pad_mask"][idx].to(device=device, dtype=torch.bool)
                x = gen_err_train["target_ids"][idx].to(device=device, dtype=torch.long)
                pred_idx = gen_err_train["pred_idx"][idx].to(device=device, dtype=torch.long)
                with torch.no_grad():
                    z_q = vqvae.vq.idx_to_z_q(pred_idx)
                    dec_h = vqvae.decoder.forward_hidden(z_q)
                    base_logits = vqvae.decoder.output_layer(dec_h)
                    prev_ids = base_logits.argmax(dim=-1)
                with get_autocast(device, args.amp, args.amp_dtype):
                    refined, aux = refiner(
                        dec_h, base_logits, prev_ids, vqvae.encoder.wte, vqvae.decoder.output_layer,
                        has_bos=False, prefix_ids=pfx, prefix_pad_mask=pfx_pm,
                        ident_token_mask=ident_token_mask, return_aux=True,
                    )
                    loss = compute_refiner_copy_loss(
                        refined, base_logits, x, aux if args.use_prefix_copy else None, ce_weight,
                        pad_id=args.pad_id,
                        err_ce_weight=args.err_ce_weight,
                        keep_kl_weight=args.keep_kl_weight,
                        copy_loss_weight=args.copy_loss_weight if args.use_prefix_copy else 0.0,
                    ) / args.grad_accum
                loss.backward()
                running += float(loss.item())
                continue
            if args.use_prefix_copy and sft_pairs is not None and bs_sft > 0:
                idx = torch.randint(0, len(sft_targets), (bs_sft,))
                pfx = sft_pairs["prefix_ids"][idx].to(device=device, dtype=torch.long)
                pm_all = sft_pairs.get("prefix_pad_mask")
                pfx_pm = pm_all[idx].to(device=device, dtype=torch.bool) if pm_all is not None else (pfx == args.pad_id)
                x = sft_targets[idx].to(device=device, dtype=torch.long)
                with torch.no_grad():
                    z = vqvae._encode_pre_quant(x)
                    z_q, *_ = vqvae.vq(z)
                    # Corrupt in latent space so errors appear in BOTH dec_hidden and base_logits simultaneously.
                    if args.mixed_corruption:
                        z_noisy, _ = corrupt_latent_mixed(
                            vqvae, x, z_q,
                            noise_std=args.latent_noise_std, swap_prob=args.latent_swap_prob,
                            knn_tables=refiner_knn_tables, knn_swap_prob=args.knn_swap_prob,
                        )
                    else:
                        z_noisy = corrupt_latent(z_q, noise_std=args.latent_noise_std, swap_prob=args.latent_swap_prob)
                    dec_h = vqvae.decoder.forward_hidden(z_noisy)
                    base_logits = vqvae.decoder.output_layer(dec_h)
                    prev_ids = base_logits.argmax(dim=-1)
                with get_autocast(device, args.amp, args.amp_dtype):
                    refined, aux = refiner(
                        dec_h, base_logits, prev_ids, vqvae.encoder.wte, vqvae.decoder.output_layer,
                        has_bos=False, prefix_ids=pfx, prefix_pad_mask=pfx_pm,
                        ident_token_mask=ident_token_mask, return_aux=True,
                    )
                    loss = compute_refiner_copy_loss(
                        refined, base_logits, x, aux, ce_weight,
                        pad_id=args.pad_id,
                        err_ce_weight=args.err_ce_weight,
                        keep_kl_weight=args.keep_kl_weight,
                        copy_loss_weight=args.copy_loss_weight,
                    ) / args.grad_accum
                loss.backward()
                running += float(loss.item())
                continue
            parts = []
            if bs_sft > 0 and sft_targets is not None:
                idx = torch.randint(0, len(sft_targets), (bs_sft,))
                parts.append(sft_targets[idx].to(device=device, dtype=torch.long))
            if bs_gen > 0:
                parts.append(sample_batch(train_bin, bs_gen, ctx_len, device))
            x = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
            with torch.no_grad():
                z = vqvae._encode_pre_quant(x)
                z_q, *_ = vqvae.vq(z)
                dec_h = vqvae.decoder.forward_hidden(z_q)
                base_logits = vqvae.decoder.output_layer(dec_h)
            prev_noisy = corrupt_prev_tokens(x, vocab_size, p_dup=args.p_dup, p_rand=args.p_rand)
            with get_autocast(device, args.amp, args.amp_dtype):
                refined = refiner(dec_h, base_logits, prev_noisy, vqvae.encoder.wte, vqvae.decoder.output_layer, has_bos=False)
                loss = F.cross_entropy(refined.reshape(-1, vocab_size), x.reshape(-1), weight=ce_weight) / args.grad_accum
            loss.backward()
            running += float(loss.item())
        torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
        optimizer.step()

        if (step + 1) % args.log_every == 0 or step == 0:
            denom = args.log_every if (step + 1) % args.log_every == 0 else 1
            print(f"refiner {step+1}/{args.steps} lr={lr:.6g} loss={running/denom:.4f} gate={float(refiner.gate.item()):.4f}")
            running = 0.0

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            rep = evaluate_refiner(vqvae, refiner, val_bin, ctx_len, device, amp=args.amp, amp_dtype=args.amp_dtype)
            if args.use_prefix_copy and val_pairs is not None:
                rep.update(evaluate_refiner_copy_pairs(
                    vqvae, refiner, val_pairs, device, pad_id=args.pad_id, amp=args.amp, amp_dtype=args.amp_dtype,
                    ident_token_mask=ident_token_mask, conf_threshold=args.conf_threshold,
                ))
            metric_key = "pair_ref_ce" if (args.use_prefix_copy and "pair_ref_ce" in rep) else "ref_ce"
            mark = ""
            if rep[metric_key] < best_ce:
                best_ce = rep[metric_key]
                best_rep = {"step": step + 1, **rep}
                save_checkpoint(out_path, refiner, optimizer=None, step=step, extra={"refiner_config": refiner.get_config(), "eval": best_rep})
                mark = " *NEW BEST*"
            copy_msg = (
                f" copy_fixed={rep['copy_err_fixed']}/{rep['copy_err_count']} "
                f"help={rep['help']} harm={rep['harm']} net={rep['net']} "
                f"pair_ce={rep['pair_base_ce']:.4f}->{rep['pair_ref_ce']:.4f}"
                if "pair_ref_ce" in rep else ""
            )
            print(f"  eval step {step+1}: base_ce={rep['base_ce']:.4f}->ref_ce={rep['ref_ce']:.4f} acc={rep['base_acc']:.4f}->{rep['ref_acc']:.4f} dup_fixed={rep['dup_err_fixed']}/{rep['dup_err_count']}{copy_msg} gate={rep['gate']:.4f}{mark}")
            history.append({"step": step + 1, **rep})

    eval_path = out_path.with_name("refiner_eval.json")
    eval_path.write_text(json.dumps({"before": before, "best": best_rep, "history": history}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"BEST refiner (step {best_rep['step']}): base_ce={best_rep['base_ce']:.4f} -> ref_ce={best_rep['ref_ce']:.4f}, acc={best_rep['base_acc']:.4f} -> {best_rep['ref_acc']:.4f}, dup_fixed={best_rep['dup_err_fixed']}/{best_rep['dup_err_count']}")
    print(f"saved {out_path} and {eval_path}")


if __name__ == "__main__":
    main()
