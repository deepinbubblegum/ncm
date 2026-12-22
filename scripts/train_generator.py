"""Train Next-Concept generator on top of a trained/frozen VQ-VAE tokenizer.

Supports:
- Unconditional pretraining (data.mode: unconditional; default)
- Conditional / Thai-thinking SFT (data.mode: conditional; loads tokenized prompt->target pairs)
- All valid NCM level modes:
    * query_level0=false, predict_level0=false  -> predicts levels 1..K-1 (e.g. TinyStories/OWT)
    * query_level0=true,  predict_level0=false  -> predicts levels 0..K-1 via learned l0_queries (e.g. LM1B/XSum)
    * query_level0=false, predict_level0=true   -> predicts levels 0..K-1 from prefix tail (e.g. WMT14)
- Optional code corruption on ncm_in, per-level loss weights, label smoothing, and EMA weights.
"""

from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from models.next_concept import NextConceptTransformer
from models.vqvae import VQVAE
from utils.train_utils import (
    EMA,
    compute_level0_unigram,
    compute_token_unigram,
    cosine_lr,
    get_autocast,
    get_device,
    init_generator_from_checkpoint,
    load_bin,
    load_checkpoint,
    load_conditional_pairs,
    load_yaml,
    prune_step_checkpoints,
    resolve_path,
    resolve_special_token_ids,
    sample_batch,
    sample_conditional_batch,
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

    model = NextConceptTransformer(
        vqvae_local=vqvae,
        config=OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True)),
    ).to(device)
    return model, vqvae


def build_target_layout(model, cfg):
    """Return (per_position_vocab_sizes, level_slices) matching model(inp) output logits exactly."""
    vocab_sizes: list[int] = []
    level_slices: list[tuple[int, int, int, int]] = []  # (level_id, start, end, vocab_size)
    offset = 0
    if bool(getattr(cfg.model, "predict_level0", False)):
        l0_vocab = int(model.vqvae_local[0].vq.vqvae_vocab_sizes[0])
        l0_len = int(model.levels[0])
        vocab_sizes.extend([l0_vocab] * l0_len)
        level_slices.append((0, offset, offset + l0_len, l0_vocab))
        offset += l0_len
    for i, l in enumerate(model.levels[model._lvl_first:]):
        lvl_id = i + model._lvl_first
        l_int = int(l)
        vs = int(model.vocab_sizes[i])
        vocab_sizes.extend([vs] * l_int)
        level_slices.append((lvl_id, offset, offset + l_int, vs))
        offset += l_int
    return vocab_sizes, level_slices


@torch.no_grad()
def build_codebook_knn_tables(vq, k: int = 8) -> list[torch.Tensor]:
    """Precompute top-k nearest neighbor code indices (excluding self) for each VQ level."""
    tables: list[torch.Tensor] = []
    for emb in vq.embeddings:
        w = emb.weight.detach().float()
        v = w.size(0)
        kk = max(1, min(int(k), v - 1))
        # Chunked L2 distance computation so 8192x8192 stays low-memory on GPU/CPU.
        out = torch.empty((v, kk), dtype=torch.long, device=w.device)
        w_sq = (w * w).sum(dim=-1, keepdim=True)
        chunk = 1024
        for s in range(0, v, chunk):
            e = min(s + chunk, v)
            wc = w[s:e]
            dists = w_sq[s:e] + w_sq.t() - 2.0 * (wc @ w.t())
            row_idx = torch.arange(s, e, device=w.device)
            dists[torch.arange(e - s, device=w.device), row_idx] = float("inf")
            out[s:e] = torch.topk(dists, k=kk, dim=-1, largest=False).indices
        tables.append(out)
    return tables


@torch.no_grad()
def recompute_residual_targets(vq, z: torch.Tensor, idx_in: torch.Tensor) -> torch.Tensor:
    """Re-quantize residual (z - z_hat_corrupted) per level so finer levels learn to repair coarse errors."""
    B = idx_in.size(0)
    L_full = int(vq.levels[-1])
    z_hat = torch.zeros((B, L_full, z.size(-1)), device=z.device, dtype=z.dtype)
    new_targets = idx_in.clone()
    offset = 0
    for lvl_i, lvl_len in enumerate(vq.levels):
        li = int(lvl_len)
        end = offset + li
        if lvl_i > 0:
            # Target for level lvl_i is the nearest code to the current residual z - z_hat.
            res = z - z_hat
            if li != L_full:
                res_lvl = F.interpolate(res.transpose(1, 2), size=li, mode="area").transpose(1, 2)
            else:
                res_lvl = res
            w = vq.embeddings[lvl_i].weight.float()
            rf = res_lvl.reshape(-1, res_lvl.size(-1)).float()
            d = (rf * rf).sum(dim=-1, keepdim=True) + (w * w).sum(dim=-1).unsqueeze(0) - 2.0 * (rf @ w.t())
            new_targets[:, offset:end] = d.argmin(dim=-1).view(B, li)
        # Advance z_hat using the ACTUAL (possibly corrupted) input code at this level.
        z_q_lvl = vq.embeddings[lvl_i](idx_in[:, offset:end])
        z_hat, _ = vq.get_next_autoregressive_input(lvl_i, z_hat, z_q_lvl)
        offset = end
    return new_targets


def corrupt_input_codes(
    idx,
    vq_vocab_sizes,
    levels,
    max_rate: float,
    skip_level0: bool = True,
    knn_tables: list[torch.Tensor] | None = None,
    level_rates: list[float] | None = None,
):
    """Randomly replace input VQ codes to mitigate coarse-to-fine exposure bias."""
    if max_rate <= 0.0 and not level_rates:
        return idx
    corrupted = idx.clone()
    B = idx.shape[0]
    offset = 0
    for lvl_i, (lvl_len, vs) in enumerate(zip(levels, vq_vocab_sizes)):
        end = offset + int(lvl_len)
        lr_i = float(level_rates[lvl_i]) if (level_rates is not None and lvl_i < len(level_rates)) else float(max_rate)
        if lr_i > 0.0 and not (skip_level0 and lvl_i == 0):
            # One random corruption rate per sample in [0, lr_i].
            rates = torch.rand((B, 1), device=idx.device) * lr_i
            mask = torch.rand((B, int(lvl_len)), device=idx.device) < rates
            if knn_tables is not None and lvl_i < len(knn_tables):
                tbl = knn_tables[lvl_i].to(idx.device)
                pick = torch.randint(0, tbl.size(1), (B, int(lvl_len)), device=idx.device)
                repl = tbl[idx[:, offset:end].clamp(0, tbl.size(0) - 1), pick].to(idx.dtype)
            else:
                repl = torch.randint(0, int(vs), (B, int(lvl_len)), device=idx.device, dtype=idx.dtype)
            corrupted[:, offset:end] = torch.where(mask, repl, corrupted[:, offset:end])
        offset = end
    return corrupted


def get_level_weights(cfg, level_slices, device, dtype):
    raw = getattr(cfg.train, "level_loss_weights", None)
    if raw is None:
        return None
    w = [float(x) for x in raw]
    if len(w) != len(level_slices):
        raise ValueError(f"train.level_loss_weights length ({len(w)}) != predicted levels ({len(level_slices)})")
    return torch.tensor(w, device=device, dtype=dtype)


def _encode_prefix_embeddings(model, vqvae, prefix_tokens, cfg):
    if bool(getattr(cfg.model, "raw_token_prefix", False)):
        enc = vqvae.encoder
        if bool(getattr(cfg.model, "contextual_prefix", False)) and len(getattr(enc, "blocks", [])) > 0:
            return enc.forward_nopos(prefix_tokens)[:, : int(cfg.model.prefix_len), :]
        return enc.wte(prefix_tokens)[:, : int(cfg.model.prefix_len), :]
    return vqvae.encode_z(prefix_tokens)[:, : int(cfg.model.prefix_len), :]


def build_per_level_content_weights(
    target_x: torch.Tensor,
    pad_id: int,
    level_slices: list[tuple[int, int, int, int]],
    pad_span_weight: float,
    device,
    dtype,
) -> list[torch.Tensor]:
    """Build per-level [B, l_k] loss weights: 1.0 on active/EOS spans, pad_span_weight on pure-pad spans."""
    active = (target_x != int(pad_id)).to(device=device, dtype=torch.float32).unsqueeze(1)  # [B, 1, T]
    psw = float(pad_span_weight)
    out = []
    for _, start, end, _ in level_slices:
        lvl_len = int(end - start)
        pooled = F.adaptive_max_pool1d(active, lvl_len).squeeze(1)  # [B, l_k]
        w = (pooled + (1.0 - pooled) * psw).to(dtype=dtype)
        out.append(w)
    return out


def compute_loss(
    model,
    target_x,
    cfg,
    *,
    prefix_tokens=None,
    prefix_pad_mask=None,
    eos_token_id: int = 0,
    pad_token_id: int | None = None,
    layout=None,
    return_per_level: bool = False,
    training: bool = True,
    forward_model=None,
):
    """Compute NCM cross-entropy loss with exact target alignment across all level modes."""
    vqvae = model.vqvae_local[0]
    vq = vqvae.vq
    query_l0 = bool(getattr(cfg.model, "query_level0", False))
    predict_l0 = bool(getattr(cfg.model, "predict_level0", False))
    l0_ar = bool(getattr(cfg.model, "l0_autoregressive", False)) and query_l0
    if query_l0 and predict_l0:
        raise ValueError("query_level0 and predict_level0 cannot both be true")

    B = target_x.shape[0]
    prefix_len = int(cfg.model.prefix_len)
    if prefix_tokens is None:
        # Match generate.py (utils/sample_generation.py): unconditional inference uses [eos_token_id].
        prefix_tokens = torch.full((B, prefix_len), int(eos_token_id), device=target_x.device, dtype=torch.long)

    with torch.no_grad():
        # Encode once and reuse indices for both targets and NCM inputs.
        idx = vqvae.encode(target_x)  # [B, sum(levels)]
        corrupt_rate = float(getattr(cfg.train, "code_corruption_high", 0.0) or 0.0) if training else 0.0
        level_rates = getattr(cfg.train, "code_corruption_level_rates", None) if training else None
        corrupt_mode = str(getattr(cfg.train, "code_corruption_mode", "uniform") or "uniform").lower()
        recompute_res = bool(getattr(cfg.train, "recompute_residual_target", False)) if training else False
        if corrupt_rate > 0.0 or level_rates:
            skip_l0 = bool(getattr(cfg.train, "code_corruption_skip_level0", True))
            knn_tables = None
            if corrupt_mode == "knn":
                knn_k = int(getattr(cfg.train, "code_corruption_knn_k", 8))
                cache_attr = f"_knn_tables_k{knn_k}"
                if not hasattr(vq, cache_attr):
                    setattr(vq, cache_attr, build_codebook_knn_tables(vq, k=knn_k))
                knn_tables = getattr(vq, cache_attr)
            idx_in = corrupt_input_codes(
                idx, vq.vqvae_vocab_sizes, vq.levels, corrupt_rate,
                skip_level0=skip_l0, knn_tables=knn_tables,
                level_rates=list(level_rates) if level_rates is not None else None,
            )
            if recompute_res:
                z_pre = vqvae._encode_pre_quant(target_x)
                idx_tgt = recompute_residual_targets(vq, z_pre, idx_in)
            else:
                idx_tgt = idx
        else:
            idx_in = idx
            idx_tgt = idx
        ncm_in = vq.idx_to_ncm_input(idx_in)  # [B, sum(levels[1:]), D]

        # Correct target alignment:
        # - query_level0=False & predict_level0=False -> model predicts levels 1..K-1
        # - query_level0=True  OR predict_level0=True -> model predicts levels 0..K-1
        if query_l0 or predict_l0:
            targets = idx_tgt
        else:
            targets = idx_tgt[:, int(model.levels[0]):]

        z_prefix = None if model.use_ctx_encoder else _encode_prefix_embeddings(model, vqvae, prefix_tokens, cfg)

    # Prepend level-0 queries/inputs when query_level0=True.
    if query_l0:
        if l0_ar:
            l0_in = model.build_l0_ar_input(idx_in[:, : int(model.levels[0])], dtype=ncm_in.dtype)
        else:
            l0_in = model.build_l0_query_input(B, dtype=ncm_in.dtype)
        target_in = torch.cat([l0_in, ncm_in], dim=1)
    else:
        target_in = ncm_in

    unmask_inputs = None
    unmask_loss_masks: dict[int, torch.Tensor] = {}
    if model.use_unmask and model.unmask_levels:
        unmask_inputs = {}
        full_mask_prob = float(getattr(cfg.train, "unmask_full_prob", 0.2))
        mask_sched = str(getattr(cfg.train, "unmask_ratio_schedule", "cosine") or "cosine").lower()
        lvl_off = 0
        for lvl_id, lvl_len in enumerate(model.levels):
            li = int(lvl_len)
            end = lvl_off + li
            if lvl_id in model.unmask_levels:
                if training:
                    u = torch.rand((B, 1), device=target_x.device)
                    if mask_sched == "cosine":
                        rates = torch.cos(u * (math.pi / 2.0))
                    else:
                        rates = u
                    force_full = torch.rand((B, 1), device=target_x.device) < full_mask_prob
                    rates = torch.where(force_full, torch.ones_like(rates), rates)
                    m_k = torch.rand((B, li), device=target_x.device) < rates
                    # Guarantee at least 1 masked position per row so loss never divides by 0.
                    empty = ~m_k.any(dim=1)
                    if empty.any():
                        rand_col = torch.randint(0, li, (int(empty.sum().item()),), device=target_x.device)
                        m_k[empty, rand_col] = True
                else:
                    # Eval always uses all-masked (K=1 equivalent) so val_loss across steps stays comparable.
                    m_k = torch.ones((B, li), dtype=torch.bool, device=target_x.device)
                unmask_inputs[lvl_id] = (idx_tgt[:, lvl_off:end], m_k)
                unmask_loss_masks[lvl_id] = m_k
            lvl_off = end

    fwd = forward_model if forward_model is not None else model
    if model.use_ctx_encoder:
        logits = (
            fwd(target_in, prefix_ids=prefix_tokens[:, :prefix_len], prefix_pad_mask=prefix_pad_mask, unmask_inputs=unmask_inputs)
            if unmask_inputs is not None
            else fwd(target_in, prefix_ids=prefix_tokens[:, :prefix_len], prefix_pad_mask=prefix_pad_mask)
        )
    else:
        inp = torch.cat([z_prefix, target_in], dim=1)
        logits = (
            fwd(inp, prefix_pad_mask=prefix_pad_mask, unmask_inputs=unmask_inputs)
            if unmask_inputs is not None
            else fwd(inp, prefix_pad_mask=prefix_pad_mask)
        )

    if layout is None:
        vocab_sizes, level_slices = build_target_layout(model, cfg)
    else:
        vocab_sizes, level_slices = layout

    if logits.shape[1] != len(vocab_sizes):
        raise RuntimeError(f"Logit positions ({logits.shape[1]}) != expected ({len(vocab_sizes)}). Check model config.")
    if targets.shape[1] != len(vocab_sizes):
        raise RuntimeError(
            f"Target positions ({targets.shape[1]}) != expected ({len(vocab_sizes)}) "
            f"(query_level0={query_l0}, predict_level0={predict_l0}, levels={model.levels})."
        )

    label_smoothing = float(getattr(cfg.train, "label_smoothing", 0.0) or 0.0)
    level_weights = get_level_weights(cfg, level_slices, logits.device, torch.float32)
    pad_span_weight = float(getattr(cfg.train, "pad_span_loss_weight", 1.0) or 1.0)
    use_pad_weights = (pad_token_id is not None) and (pad_span_weight < 1.0)
    content_weights = (
        build_per_level_content_weights(target_x, pad_token_id, level_slices, pad_span_weight, logits.device, torch.float32)
        if use_pad_weights
        else None
    )

    # Fast path when uniform vocab, unweighted, and per-level stats aren't requested.
    if (
        not return_per_level
        and not unmask_loss_masks
        and level_weights is None
        and content_weights is None
        and len(set(vocab_sizes)) == 1
    ):
        vs = vocab_sizes[0]
        return F.cross_entropy(
            logits[:, :, :vs].reshape(-1, vs),
            targets.reshape(-1),
            label_smoothing=label_smoothing,
        )

    per_level_losses = []
    total_weighted = logits.new_zeros((), dtype=torch.float32)
    weight_sum = logits.new_zeros((), dtype=torch.float32)
    for k, (lvl_id, start, end, vs) in enumerate(level_slices):
        m_k = unmask_loss_masks.get(lvl_id)
        if content_weights is not None or m_k is not None:
            tok_ce = F.cross_entropy(
                logits[:, start:end, :vs].reshape(-1, vs),
                targets[:, start:end].reshape(-1),
                label_smoothing=label_smoothing,
                reduction="none",
            ).reshape(B, end - start)
            cw = content_weights[k] if content_weights is not None else torch.ones((B, end - start), device=logits.device, dtype=torch.float32)
            if m_k is not None:
                cw = cw * m_k.float()
            li = (tok_ce.float() * cw).sum() / cw.sum().clamp_min(1.0)
        else:
            li = F.cross_entropy(
                logits[:, start:end, :vs].reshape(-1, vs),
                targets[:, start:end].reshape(-1),
                label_smoothing=label_smoothing,
            )
        per_level_losses.append(li)
        n_pos = float(end - start)
        w = (level_weights[k] if level_weights is not None else 1.0) * n_pos
        total_weighted = total_weighted + li.float() * w
        weight_sum = weight_sum + w

    loss = total_weighted / weight_sum.clamp_min(1.0)
    if return_per_level:
        return loss, {f"L{lvl_id}": float(lv.detach().item()) for (lvl_id, *_), lv in zip(level_slices, per_level_losses)}
    return loss


@torch.no_grad()
def estimate_loss(model, val_data, cfg, device, *, data_mode="unconditional", eos_token_id=0, pad_id=1, layout=None, forward_model=None):
    model.eval()
    losses = []
    per_level_acc: dict[str, float] = {}
    eval_batches = int(cfg.train.eval_batches)
    for _ in range(eval_batches):
        if data_mode == "conditional":
            prefix, target, pad_mask = sample_conditional_batch(val_data, int(cfg.train.batch_size), device, pad_id=pad_id)
        else:
            prefix, pad_mask = None, None
            target = sample_batch(val_data, int(cfg.train.batch_size), int(cfg.vqvae.context_length), device)
        with get_autocast(device, bool(cfg.train.amp), str(cfg.train.amp_dtype)):
            loss, lvl_losses = compute_loss(
                model,
                target,
                cfg,
                prefix_tokens=prefix,
                prefix_pad_mask=pad_mask,
                eos_token_id=eos_token_id,
                pad_token_id=pad_id if data_mode == "conditional" else None,
                layout=layout,
                return_per_level=True,
                training=False,
                forward_model=forward_model,
            )
        losses.append(float(loss.item()))
        for k, v in lvl_losses.items():
            per_level_acc[k] = per_level_acc.get(k, 0.0) + v
    model.train()
    denom = max(len(losses), 1)
    out = {"val_loss": float(sum(losses) / denom)}
    if per_level_acc:
        out["val_loss_per_level"] = {k: v / denom for k, v in per_level_acc.items()}
    return out


def build_inference_stats(vqvae, data, data_mode, cfg, device, pad_id: int = 1):
    """Compute level0_unigram and pad-excluded token_unigram to bundle inside generator.pt."""
    inf = {}
    try:
        if data_mode == "conditional":
            tgt = data["target_ids"]
            l0 = int(vqvae.vq.levels[0])
            vocab0 = int(vqvae.vq.vqvae_vocab_sizes[0])
            counts0 = torch.zeros(vocab0, dtype=torch.float64)
            bs = max(1, int(cfg.train.batch_size))
            n_samp = min(tgt.shape[0], bs * 32)
            for i in range(0, n_samp, bs):
                x = tgt[i:i + bs].to(device=device, dtype=torch.long)
                with torch.no_grad():
                    idx = vqvae.encode(x)
                counts0 += torch.bincount(idx[:, :l0].reshape(-1).cpu(), minlength=vocab0).to(torch.float64)
            inf["level0_unigram"] = (counts0 / counts0.sum().clamp_min(1.0)).float()
            flat = tgt.reshape(-1)
            vs_in = int(cfg.vqvae.in_vocab_size)
            valid = flat[(flat >= 0) & (flat < vs_in) & (flat != int(pad_id))]
            ctok = torch.bincount(valid, minlength=vs_in).to(torch.float64)
            inf["token_unigram"] = (ctok / ctok.sum().clamp_min(1.0)).float()
        else:
            inf["level0_unigram"] = compute_level0_unigram(
                vqvae,
                data,
                int(cfg.train.batch_size),
                int(cfg.vqvae.context_length),
                device,
                num_batches=min(64, max(8, int(cfg.train.eval_batches))),
            ).cpu()
            inf["token_unigram"] = compute_token_unigram(
                data, int(cfg.vqvae.in_vocab_size), ignore_ids=(int(pad_id),)
            ).cpu()
    except Exception as e:
        print(f"warning: could not compute inference unigram stats: {e}")
    return inf


def _load_preview_tokenizer(tok_dir: Path, vocab_size: int):
    import pickle
    from tokenization.bpe_tokenizer import (
        BPETokenizer,
        LEGACY_GPT2_PRETOKENIZE_PATTERN,
        THAI_CODE_PRETOKENIZE_PATTERN,
        THAI_CODE_V2_PRETOKENIZE_PATTERN,
    )
    meta = json.loads((tok_dir / "meta.json").read_text(encoding="utf-8"))
    vocab = pickle.loads((tok_dir / f"bpe_vocab_{vocab_size}.pickle").read_bytes())
    merges = pickle.loads((tok_dir / f"bpe_merges_{vocab_size}.pickle").read_bytes())
    pat_name = meta.get("pretokenizer", "thai_code_v2")
    pat = meta.get("pretokenize_pattern") or {
        "thai_code_v2": THAI_CODE_V2_PRETOKENIZE_PATTERN,
        "thai_code": THAI_CODE_PRETOKENIZE_PATTERN,
    }.get(pat_name, LEGACY_GPT2_PRETOKENIZE_PATTERN)
    return BPETokenizer(vocab, merges, special_tokens=meta["special_tokens"], pretokenize_pattern=pat)


@torch.no_grad()
def preview_conditional_samples(model, vqvae, tok, cfg, device, *, eos_id: int, pad_id: int):
    """Generate 2 tiny live Thai samples (math + Python def) at eval time for early go/stop checks."""
    prompts = [
        ("math", "ซื้อดินสอ 5 แท่ง ราคาแท่งละ 12 บาท จ่ายธนบัตร 100 บาท จะได้เงินทอนกี่บาท"),
        ("code", "เขียนฟังก์ชัน is_even(n) ในภาษา Python ที่คืน True ถ้า n เป็นเลขคู่ มิฉะนั้นคืน False"),
    ]
    user_tok = tok.special_tokens.get("user_token", "")
    asst_tok = tok.special_tokens.get("assistant_token", "")
    prefix_len = int(cfg.model.prefix_len)
    rows = []
    for _, p in prompts:
        formatted = f"{user_tok}{p}{asst_tok}" if (user_tok and asst_tok) else p
        ids = tok.encode(formatted)[:prefix_len]
        rows.append(ids + [int(pad_id)] * (prefix_len - len(ids)))
    prefix_batch = torch.tensor(rows, dtype=torch.long, device=device)

    was_training = model.training
    model.eval()
    try:
        with get_autocast(device, bool(cfg.train.amp), str(cfg.train.amp_dtype)):
            _, latents = model.generate(
                None,
                prefix_batch,
                temperature=0.6,
                top_k=40,
                top_p=0.95,
                soft_decisions=True,
                use_kv_cache=True,
                return_latent=True,
            )
            tok_ids = vqvae.decoder(latents).argmax(dim=-1).tolist()
        for (tag, _), row in zip(prompts, tok_ids):
            n_pad = sum(1 for t in row if t == int(pad_id))
            cut = row[: row.index(int(eos_id))] if int(eos_id) in row else row
            txt = tok.decode(cut, skip_special_tokens=False)
            has_think = ("<|think|>" in txt and "<|/think|>" in txt) or ("<think>" in txt and "</think>" in txt)
            has_def = "def " in txt
            preview = txt.replace("\n", " \\n ")[:180]
            print(f"  [preview:{tag}] think={int(has_think)} def={int(has_def)} pad={n_pad}/{len(row)} len={len(cut)} | {preview}")
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def _eval_unmask_probe_nonpad(model, val_data, cfg, device, *, pad_id: int = 1, max_samples: int = 64, batch_size: int = 8) -> dict | None:
    """Measure non-pad L11 masked CE at r=1.0 vs r=0.1 (deterministic seed) to confirm model uses revealed codes."""
    if not model.use_unmask or not model.unmask_levels or max(model.unmask_levels) not in model.unmask_levels:
        return None
    vqvae = model.vqvae_local[0]
    vq = vqvae.vq
    target_lv = max(model.unmask_levels)
    prefix_len = int(cfg.model.prefix_len)
    n_val = min(int(max_samples), len(val_data["target_ids"]))
    if n_val <= 0:
        return None
    was_training = model.training
    model.eval()
    rng_cpu = torch.random.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    results = {}
    try:
        for r in (1.0, 0.1):
            torch.manual_seed(2026)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(2026)
            loss_sum = 0.0
            tok_cnt = 0
            for s in range(0, n_val, batch_size):
                pfx = val_data["prefix_ids"][s:s + batch_size].to(device=device, dtype=torch.long)
                tgt = val_data["target_ids"][s:s + batch_size].to(device=device, dtype=torch.long)
                pm = pfx == int(pad_id)
                idx = vqvae.encode(tgt)
                ncm_in = vq.idx_to_ncm_input(idx)
                l0_in = model.build_l0_ar_input(idx[:, : int(model.levels[0])], dtype=ncm_in.dtype)
                z_p = _encode_prefix_embeddings(model, vqvae, pfx, cfg)
                inp = torch.cat([z_p, l0_in, ncm_in], dim=1)
                unm_in = {}
                off = 0
                tgt_slice = None
                for lv, ll in enumerate(model.levels):
                    end = off + int(ll)
                    if lv in model.unmask_levels:
                        m = torch.rand((pfx.size(0), int(ll)), device=device) < r
                        if not m.any():
                            m[0, 0] = True
                        unm_in[lv] = (idx[:, off:end], m)
                        if lv == target_lv:
                            tgt_slice = (off, end, int(ll), m)
                    off = end
                with get_autocast(device, bool(cfg.train.amp), str(cfg.train.amp_dtype)):
                    logits = model(inp, prefix_pad_mask=pm, unmask_inputs=unm_in)
                off_t, end_t, li_t, m_t = tgt_slice
                vs = int(vq.vqvae_vocab_sizes[target_lv])
                # Exclude pad tokens (requires compression_factor==1 alignment on finest level).
                nonpad = (tgt != int(pad_id)) if tgt.size(1) == li_t else torch.ones_like(m_t)
                active = m_t & nonpad
                if active.any():
                    ce = F.cross_entropy(
                        logits[:, off_t:end_t, :vs].reshape(-1, vs),
                        idx[:, off_t:end_t].reshape(-1),
                        reduction="none",
                    ).reshape(pfx.size(0), li_t)
                    loss_sum += float((ce.float() * active.float()).sum().item())
                    tok_cnt += int(active.sum().item())
            results[r] = loss_sum / max(tok_cnt, 1)
    finally:
        torch.random.set_rng_state(rng_cpu)
        if rng_cuda is not None:
            torch.cuda.set_rng_state_all(rng_cuda)
        if was_training:
            model.train()
    r10, r01 = results[1.0], results[0.1]
    drop_pct = ((r10 - r01) / max(r10, 1e-8)) * 100.0
    mn = float(model.unmask_mask_embs[str(target_lv)].detach().float().norm().item())
    pn = float(model.unmask_code_projs[str(target_lv)].weight.detach().float().norm().item())
    return {"r10": round(r10, 4), "r01": round(r01, 4), "drop_pct": round(drop_pct, 2), "mask_norm": round(mn, 4), "proj_norm": round(pn, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init-from", default=None,
                    help="initialize matching weights from a base generator checkpoint (e.g. Stage 2 -> Stage 3 conditional SFT)")
    ap.add_argument("--compile", action="store_true",
                    help="compile generator with torch.compile (recommended on Linux A100/G4)")
    ap.add_argument("--compile-mode", choices=("full", "blocks"), default="full",
                    help="full: compile entire forward pass (more fusion, clean state_dict); blocks: compile each transformer block")
    ap.add_argument("--preview-tokenizer-dir", default=None,
                    help="optional BPE tokenizer dir to print 2 live Thai samples at each conditional eval_every")
    args = ap.parse_args()
    if args.resume and args.init_from:
        raise ValueError("Use either --resume or --init-from, not both")

    root = Path(__file__).resolve().parents[1]
    cfg = load_yaml(args.config)
    info = validate_generator_config(cfg)
    data_mode = info["data_mode"]
    out_dir = resolve_path(root, cfg.train.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / "config.yaml")

    set_seed(int(cfg.train.get("seed", 1337)))
    device = get_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"device={device} mode={data_mode}")

    data_dir = resolve_path(root, cfg.data.dir)
    eos_id, pad_id = resolve_special_token_ids(data_dir, cfg)
    if data_mode == "unconditional" and int(getattr(cfg.model, "prefix_len", 1)) == 1 and eos_id == pad_id:
        print(f"warning: eos_token_id ({eos_id}) == pad_token_id ({pad_id}); unconditional prefix may collide with pad mask")
    print(f"special ids: eos_token_id={eos_id} pad_token_id={pad_id}")

    if data_mode == "conditional":
        train_data = load_conditional_pairs(data_dir / cfg.data.get("train_pairs", "train_pairs.pt"))
        val_data = load_conditional_pairs(data_dir / cfg.data.get("val_pairs", "val_pairs.pt"))
        print(f"loaded conditional pairs: train={len(train_data['target_ids'])}, val={len(val_data['target_ids'])}")
    else:
        train_data = load_bin(data_dir / cfg.data.train_bin, str(cfg.data.dtype), device=device)
        val_data = load_bin(data_dir / cfg.data.val_bin, str(cfg.data.dtype), device=device)
        if isinstance(train_data, torch.Tensor):
            print(f"preloaded train_data ({len(train_data):,} tok) on {train_data.device}, val_data on {val_data.device}")

    model, vqvae = build_model(cfg, device, root)
    preview_tok = None
    if data_mode == "conditional" and args.preview_tokenizer_dir:
        try:
            preview_tok = _load_preview_tokenizer(resolve_path(root, args.preview_tokenizer_dir), int(cfg.vqvae.in_vocab_size))
            print(f"live sample preview enabled (tokenizer={args.preview_tokenizer_dir})")
        except Exception as e:
            print(f"warning: live sample preview disabled ({e})")
    layout = build_target_layout(model, cfg)
    adamw_kwargs = dict(
        lr=float(cfg.train.lr),
        betas=(0.9, 0.95),
        weight_decay=float(cfg.train.weight_decay),
    )
    if device.type == "cuda":
        adamw_kwargs["fused"] = True
    unmask_lr_mult = float(cfg.train.get("unmask_lr_mult", 1.0) or 1.0)
    if model.use_unmask and unmask_lr_mult != 1.0:
        unm_params, base_params = [], []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if pname.startswith(("unmask_mask_embs.", "unmask_code_projs.")):
                unm_params.append(p)
            else:
                base_params.append(p)
        param_groups = [
            {"params": base_params, "lr_scale": 1.0},
            {"params": unm_params, "lr_scale": unmask_lr_mult},
        ]
        print(f"optimizer param groups: backbone={len(base_params)} (1x), unmask={len(unm_params)} ({unmask_lr_mult:g}x)")
        optimizer = torch.optim.AdamW(param_groups, **adamw_kwargs)
    else:
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            **adamw_kwargs,
        )
    use_scaler = device.type == "cuda" and bool(cfg.train.amp) and str(cfg.train.amp_dtype) == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ema_decay = float(cfg.train.get("ema_decay", 0.0) or 0.0)
    ema_warmup = bool(cfg.train.get("ema_warmup", True))
    ema = EMA(model, decay=ema_decay, warmup=ema_warmup) if ema_decay > 0.0 else None

    start_step = 0
    history = []
    best_val = float("inf")
    if args.resume:
        ckpt = load_checkpoint(resolve_path(root, args.resume), model=model, optimizer=optimizer, map_location=device, scaler=scaler)
        start_step = int(ckpt.get("step", 0)) + 1
        history = list(ckpt.get("history", [])) if isinstance(ckpt, dict) else []
        best_val = float(ckpt.get("best_val_loss", best_val)) if isinstance(ckpt, dict) else best_val
        if ema is not None and isinstance(ckpt, dict) and "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        print(f"resumed from {args.resume} at step {start_step}")
    elif args.init_from:
        init_path = resolve_path(root, args.init_from)
        xfer = init_generator_from_checkpoint(init_path, model, cfg, map_location=device)
        if ema is not None:
            ema = EMA(model, decay=ema_decay, warmup=ema_warmup)
        print(
            f"initialized from {init_path}: loaded={xfer['loaded_count']} "
            f"shifted={xfer['shifted_count']} (query_l0: {xfer['src_query_level0']}->{xfer['dst_query_level0']}) "
            f"skipped_buffers={xfer['skipped_buffers']} skipped_mismatched={len(xfer['skipped_mismatched'])} "
            f"fresh={len(xfer['kept_fresh'])}"
        )
        if xfer["kept_fresh"]:
            preview = ", ".join(xfer["kept_fresh"][:10])
            suffix = " ..." if len(xfer["kept_fresh"]) > 10 else ""
            print(f"  kept fresh params: {preview}{suffix}")
        if xfer["skipped_mismatched"]:
            preview = ", ".join(f"{k}:{s1}->{s2}" for k, s1, s2 in xfer["skipped_mismatched"][:6])
            print(f"  skipped mismatched: {preview}")

    forward_model = model
    if args.compile and device.type == "cuda":
        # Compile AFTER checkpoint loading so state_dict keys always match cleanly.
        try:
            if args.compile_mode == "full":
                forward_model = torch.compile(model)
                print("compiled full generator forward pass with torch.compile")
            else:
                model.transformer.blocks = torch.nn.ModuleList(
                    [torch.compile(block) for block in model.transformer.blocks]
                )
                print("compiled transformer blocks with torch.compile")
        except Exception as e:
            forward_model = model
            print(f"warning: torch.compile disabled ({e})")

    grad_accum = int(cfg.train.grad_accum)
    total_steps = int(cfg.train.max_steps)
    log_every = int(cfg.train.log_every)
    eval_every = int(cfg.train.eval_every)
    save_every = int(cfg.train.save_every)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    running = 0.0
    t_log = time.perf_counter()
    for step in range(start_step, total_steps):
        lr = cosine_lr(step, total_steps, float(cfg.train.lr), float(cfg.train.min_lr), int(cfg.train.warmup_steps))
        for pg in optimizer.param_groups:
            pg["lr"] = lr * float(pg.get("lr_scale", 1.0))

        for _ in range(grad_accum):
            if data_mode == "conditional":
                prefix, target, pad_mask = sample_conditional_batch(train_data, int(cfg.train.batch_size), device, pad_id=pad_id)
            else:
                prefix, pad_mask = None, None
                target = sample_batch(train_data, int(cfg.train.batch_size), int(cfg.vqvae.context_length), device)
            with get_autocast(device, bool(cfg.train.amp), str(cfg.train.amp_dtype)):
                loss = compute_loss(
                    model,
                    target,
                    cfg,
                    prefix_tokens=prefix,
                    prefix_pad_mask=pad_mask,
                    eos_token_id=eos_id,
                    pad_token_id=pad_id if data_mode == "conditional" else None,
                    layout=layout,
                    training=True,
                    forward_model=forward_model,
                ) / grad_accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running += float(loss.item())

        if float(cfg.train.grad_clip) > 0:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), float(cfg.train.grad_clip))
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if ema is not None:
            ema.update(model)

        if (step + 1) % log_every == 0:
            now = time.perf_counter()
            s_per_step = (now - t_log) / log_every
            t_log = now
            avg = running / log_every
            print(f"step {step+1}/{total_steps} lr={lr:.6g} loss={avg:.4f} ({s_per_step:.2f}s/step)")
            history.append({"step": step + 1, "lr": lr, "train_loss": avg, "sec_per_step": round(s_per_step, 4)})
            running = 0.0

        if (step + 1) % eval_every == 0 or step + 1 == total_steps:
            backup = ema.apply_to(model) if ema is not None else None
            metrics = estimate_loss(
                model,
                val_data,
                cfg,
                device,
                data_mode=data_mode,
                eos_token_id=eos_id,
                pad_id=pad_id,
                layout=layout,
                forward_model=forward_model,
            )
            val_loss = float(metrics["val_loss"])
            lvl_str = " ".join(f"{k}={v:.2f}" for k, v in metrics.get("val_loss_per_level", {}).items())
            ema_tag = " [EMA]" if ema is not None else ""
            print(f"eval step {step+1}{ema_tag}: val_loss={val_loss:.4f} | {lvl_str}")
            if model.use_unmask and data_mode == "conditional":
                try:
                    p_stats = _eval_unmask_probe_nonpad(model, val_data, cfg, device, pad_id=pad_id)
                    if p_stats:
                        print(f"  [unmask probe non-pad] L11 r=1.0: {p_stats['r10']:.4f} | r=0.1: {p_stats['r01']:.4f} | drop={p_stats['drop_pct']:.1f}% | mask_norm={p_stats['mask_norm']:.3f} proj_norm={p_stats['proj_norm']:.3f}")
                        metrics["unmask_probe"] = p_stats
                except Exception as e:
                    print(f"  [unmask probe skipped: {e}]")
            history.append({"step": step + 1, "ema": ema is not None, **metrics})
            if val_loss < best_val:
                best_val = val_loss
                # Keep generator_best.pt lean (inference / --init-from weights only; no optimizer/scaler/duplicate ema).
                t_save = time.perf_counter()
                extra = {
                    "config": OmegaConf.to_container(cfg, resolve=True),
                    "history": history,
                    "best_val_loss": best_val,
                    "is_ema_weights": ema is not None,
                }
                save_checkpoint(out_dir / "generator_best.pt", model, optimizer=None, step=step, extra=extra, scaler=None)
                print(f"saved {out_dir / 'generator_best.pt'} ({time.perf_counter()-t_save:.1f}s)")
            if preview_tok is not None:
                try:
                    preview_conditional_samples(model, vqvae, preview_tok, cfg, device, eos_id=eos_id, pad_id=pad_id)
                except Exception as e:
                    print(f"  [preview skipped: {e}]")
            if backup is not None:
                ema.restore(model, backup)

        if (step + 1) % save_every == 0 or step + 1 == total_steps:
            t_save = time.perf_counter()
            ckpt_path = out_dir / f"generator_step_{step+1}.pt"
            extra = {
                "config": OmegaConf.to_container(cfg, resolve=True),
                "history": history,
                "best_val_loss": best_val,
            }
            if ema is not None:
                extra["ema"] = ema.state_dict()
            save_checkpoint(ckpt_path, model, optimizer=optimizer, step=step, extra=extra, scaler=scaler)
            if bool(cfg.train.get("mirror_latest_checkpoint", False)):
                save_checkpoint(out_dir / "generator.pt", model, optimizer=optimizer, step=step, extra=extra, scaler=scaler)
            keep_k = int(cfg.train.get("keep_last_k", 2))
            prune_step_checkpoints(out_dir, "generator", keep_last_k=keep_k)
            print(f"saved {ckpt_path} ({time.perf_counter()-t_save:.1f}s)")

    # Bundle inference stats (level0_unigram / token_unigram) into final checkpoint without redundant Drive writes.
    inf_stats = build_inference_stats(vqvae, train_data, data_mode, cfg, device, pad_id=pad_id)
    final_extra = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "history": history,
        "best_val_loss": best_val,
        "inference": inf_stats,
    }
    if ema is not None:
        backup = ema.apply_to(model)
        if bool(cfg.train.get("save_ema_as_default", True)):
            final_extra["is_ema_weights"] = True
            save_checkpoint(out_dir / "generator.pt", model, optimizer=None, step=total_steps - 1, extra=final_extra)
        else:
            save_checkpoint(out_dir / "generator_ema.pt", model, optimizer=None, step=total_steps - 1, extra=final_extra)
        ema.restore(model, backup)
        if not bool(cfg.train.get("save_ema_as_default", True)):
            final_extra["ema"] = ema.state_dict()
            save_checkpoint(out_dir / "generator.pt", model, optimizer=optimizer, step=total_steps - 1, extra=final_extra, scaler=scaler)
    else:
        save_checkpoint(out_dir / "generator.pt", model, optimizer=optimizer, step=total_steps - 1, extra=final_extra, scaler=scaler)

    (out_dir / "metrics.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done. generator saved to {out_dir / 'generator.pt'}")


if __name__ == "__main__":
    main()
