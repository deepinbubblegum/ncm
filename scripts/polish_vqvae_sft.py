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


def build_special_tag_weights(tok: BPETokenizer, vocab_size: int, boost: float, device, pad_weight: float = 1.0):
    w = torch.ones(int(vocab_size), dtype=torch.float32, device=device)
    boosted_ids = []
    for key, token_str in tok.special_tokens.items():
        tid = tok.special_token_ids.get(token_str)
        if tid is None or not (0 <= int(tid) < int(vocab_size)):
            continue
        if key == "pad_token":
            w[int(tid)] = float(pad_weight)
            continue
        w[int(tid)] = float(boost)
        boosted_ids.append((key, int(tid)))
    return w, boosted_ids


@torch.no_grad()
def verify_special_tag_recon(model: VQVAE, tok: BPETokenizer, ctx_len: int, device, probe_text: str = PROBE_TEXT) -> dict:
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
    return {
        "special_tags_exact": tag_ok,
        "special_tags_total": tag_total,
        "special_tag_accuracy": round(tag_ok / max(tag_total, 1), 4),
        "probe_token_accuracy": round(overall_acc, 4),
        "details": tag_results,
        "recon_preview": tok.decode(pred, skip_special_tokens=False),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--init-ckpt", required=True, help="Stage 1 tokenizer_best.pt")
    ap.add_argument("--out-ckpt", default=None, help="Override output checkpoint path")
    ap.add_argument("--steps", type=int, default=None)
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

    train_bin = load_bin(data_dir / cfg.data.train_bin, str(cfg.data.dtype), device=device)
    sft_train = load_conditional_pairs(sft_dir / cfg.data.get("train_pairs", "train_pairs.pt"))
    sft_targets = sft_train["target_ids"]
    ctx_len = int(cfg.model.context_length)
    if sft_targets.shape[1] != ctx_len:
        raise ValueError(f"SFT target length ({sft_targets.shape[1]}) != VQ-VAE context_length ({ctx_len})")

    boost = float(cfg.train.get("special_tag_loss_weight", 5.0))
    pad_w = float(cfg.train.get("pad_loss_weight", 0.2))
    ce_weight, boosted = build_special_tag_weights(tok, int(cfg.model.in_vocab_size), boost, device, pad_weight=pad_w)
    print(f"Stage 1.5 VQ-VAE polish: boosted {boosted} by {boost}x (pad_loss_weight={pad_w})")

    before = verify_special_tag_recon(model, tok, ctx_len, device)
    print(f"BEFORE polish: special_tags={before['special_tags_exact']}/{before['special_tags_total']} probe_acc={before['probe_token_accuracy']:.4f}")
    best_score = (before["special_tags_exact"], before["probe_token_accuracy"])
    out_path = resolve_path(root, args.out_ckpt or cfg.train.out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        out_path, model, optimizer=None, step=0,
        extra={"config": OmegaConf.to_container(cfg, resolve=True), "polish_eval": [before]},
    )

    adamw_kwargs = dict(lr=float(cfg.train.lr), betas=(0.9, 0.95), weight_decay=float(cfg.train.weight_decay))
    if device.type == "cuda":
        adamw_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(model.parameters(), **adamw_kwargs)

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
    optimizer.zero_grad(set_to_none=True)
    running_ce = running_vq = 0.0
    history = []

    for step in range(total_steps):
        lr = cosine_lr(step, total_steps, float(cfg.train.lr), float(cfg.train.min_lr), int(cfg.train.warmup_steps))
        set_lr(optimizer, lr)
        for _ in range(grad_accum):
            parts = []
            if bs_sft > 0:
                idx = torch.randint(0, n_sft, (bs_sft,))
                parts.append(sft_targets[idx].to(device=device, dtype=torch.long))
            if bs_gen > 0:
                parts.append(sample_batch(train_bin, bs_gen, ctx_len, device))
            x = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
            with get_autocast(device, bool(cfg.train.amp), str(cfg.train.amp_dtype)):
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
            rep = verify_special_tag_recon(model, tok, ctx_len, device)
            score = (rep["special_tags_exact"], rep["probe_token_accuracy"])
            mark = ""
            if score > best_score:
                best_score = score
                save_checkpoint(
                    out_path, model, optimizer=None, step=step,
                    extra={"config": OmegaConf.to_container(cfg, resolve=True), "polish_eval": history + [{"step": step + 1, **rep}]},
                )
                mark = " *NEW BEST*"
            print(
                f"  gate step {step+1}: special_tags={rep['special_tags_exact']}/{rep['special_tags_total']} "
                f"probe_acc={rep['probe_token_accuracy']:.4f}{mark}"
            )
            history.append({"step": step + 1, **rep})

    after = max(history, key=lambda h: (h["special_tags_exact"], h["probe_token_accuracy"])) if history else before
    eval_path = out_path.parent / "polish_eval.json"
    eval_path.write_text(json.dumps({"before": before, "best": after, "history": history}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"BEST polish: special_tags={after['special_tags_exact']}/{after['special_tags_total']} probe_acc={after['probe_token_accuracy']:.4f}")
    print(f"saved {out_path} and {eval_path}")


if __name__ == "__main__":
    main()
