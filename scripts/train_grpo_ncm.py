"""Parallel GRPO (Group Relative Policy Optimization) trainer for NCM.

Exploits NCM's core speed advantage: for each Thai coding prompt, sample G=8..16
complete coarse-to-fine discrete code hierarchies IN PARALLEL in one forward batch,
score each decoded output with verifiable rewards:
  - Think-tag compliance (<|think|>...</|think|>)
  - Thai reasoning ratio inside <think>
  - Python AST syntax validity
  - Passing real Python assert unit tests
then optimize the generator using group-relative advantages + optional KL to a frozen reference model.

Example:
  python scripts/train_grpo_ncm.py \
      --config configs/train/thai_think_med512_generator.yaml \
      --generator-ckpt outputs/train/thai_think_med512/generator/generator.pt \
      --data-dir data/thai_en_code_mix_32k \
      --problems-jsonl eval_data/thai_code_pass1.jsonl \
      --out-dir outputs/train/thai_think_grpo \
      --steps 100 --group-size 8 --device cuda
"""

from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import copy
import json
import pickle
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from models.next_concept import NextConceptTransformer
from models.vqvae import VQVAE
from scripts.eval_thai_code import (
    _extract_answer,
    _extract_python_candidates,
    _extract_thought,
    extract_expected_func_name,
    run_partial_asserts,
    thai_alpha_ratio,
)
from scripts.train_generator import build_per_level_content_weights, build_target_layout
from tokenization.bpe_tokenizer import (
    BPETokenizer,
    LEGACY_GPT2_PRETOKENIZE_PATTERN,
    THAI_CODE_PRETOKENIZE_PATTERN,
    THAI_CODE_V2_PRETOKENIZE_PATTERN,
)
from utils.train_utils import (
    get_autocast,
    get_device,
    load_checkpoint,
    load_yaml,
    resolve_path,
    resolve_special_token_ids,
    save_checkpoint,
    set_seed,
)


def compute_verifiable_reward(text: str, tests: str, *, min_thai_ratio: float = 0.6, timeout_s: float = 2.0) -> tuple[float, dict]:
    """Return (scalar_reward, breakdown) with dense partial credit for Thai <think>, syntax, signature, and unit tests."""
    import ast

    has_think, thought = _extract_thought(text)
    r_tag = 0.2 if has_think else 0.0
    th_ratio = thai_alpha_ratio(thought) if has_think else 0.0
    r_thai = 0.3 * th_ratio if (has_think and th_ratio >= min_thai_ratio) else 0.05 * th_ratio

    answer = _extract_answer(text)
    cands = _extract_python_candidates(answer)
    code = cands[0] if cands else ""
    expected_name = extract_expected_func_name(tests)
    r_syntax = 0.0
    r_sig = 0.0
    r_pass = 0.0
    p_cnt = 0
    t_cnt = 0
    reason = "no_code"
    if code:
        try:
            tree = ast.parse(code)
            r_syntax = 0.5
            if expected_name and any(
                isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == expected_name
                for n in tree.body
            ):
                r_sig = 0.3
            p_cnt, t_cnt, reason = run_partial_asserts(code, tests, timeout_s=timeout_s)
            if t_cnt > 0:
                r_pass = 2.0 * (p_cnt / t_cnt)
        except SyntaxError as e:
            reason = f"SyntaxError: {e.msg} (line {e.lineno})"
    total = r_tag + r_thai + r_syntax + r_sig + r_pass
    return float(total), {
        "has_think": has_think,
        "thai_ratio": round(th_ratio, 3),
        "r_syntax": r_syntax,
        "r_sig": r_sig,
        "r_pass": round(r_pass, 4),
        "asserts_passed": p_cnt,
        "asserts_total": t_cnt,
        "reason": reason,
    }


def group_relative_advantages(rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute normalized per-prompt group-relative advantages."""
    mean = rewards.mean()
    std = rewards.std(unbiased=False)
    if std < eps:
        return torch.zeros_like(rewards)
    return (rewards - mean) / (std + eps)


def compute_sequence_code_logprobs(
    model,
    vqvae,
    prefix_ids,
    prefix_pad_mask,
    code_idx,
    cfg,
    layout,
    *,
    target_tok_ids: torch.Tensor | None = None,
    pad_id: int = 1,
    pad_span_weight: float = 0.1,
):
    """Evaluate pad-aware length-normalized log-prob of a sampled discrete VQ code hierarchy."""
    query_l0 = bool(getattr(cfg.model, "query_level0", False))
    l0_ar = bool(getattr(cfg.model, "l0_autoregressive", False)) and query_l0
    prefix_len = int(cfg.model.prefix_len)
    B = code_idx.shape[0]
    with torch.no_grad():
        ncm_in = vqvae.vq.idx_to_ncm_input(code_idx)
        z_prefix = None if model.use_ctx_encoder else vqvae.encoder.wte(prefix_ids)[:, :prefix_len, :]
    if query_l0:
        l0_in = model.build_l0_ar_input(code_idx[:, : int(model.levels[0])], dtype=ncm_in.dtype) if l0_ar else model.build_l0_query_input(B, dtype=ncm_in.dtype)
        target_in = torch.cat([l0_in, ncm_in], dim=1)
        targets = code_idx
    else:
        target_in = ncm_in
        targets = code_idx[:, int(model.levels[0]):]

    if model.use_ctx_encoder:
        logits = model(target_in, prefix_ids=prefix_ids[:, :prefix_len], prefix_pad_mask=prefix_pad_mask)
    else:
        logits = model(torch.cat([z_prefix, target_in], dim=1), prefix_pad_mask=prefix_pad_mask)

    _, level_slices = layout
    content_weights = (
        build_per_level_content_weights(target_tok_ids, pad_id, level_slices, pad_span_weight, logits.device, torch.float32)
        if (target_tok_ids is not None and float(pad_span_weight) < 1.0)
        else None
    )
    total_lp = logits.new_zeros((B,), dtype=torch.float32)
    total_w = logits.new_zeros((B,), dtype=torch.float32)
    for k, (_, start, end, vs) in enumerate(level_slices):
        log_p = F.log_softmax(logits[:, start:end, :vs].float(), dim=-1)
        tok_lp = log_p.gather(-1, targets[:, start:end].unsqueeze(-1)).squeeze(-1)
        if content_weights is not None:
            cw = content_weights[k]
            total_lp = total_lp + (tok_lp * cw).sum(dim=-1)
            total_w = total_w + cw.sum(dim=-1)
        else:
            total_lp = total_lp + tok_lp.sum(dim=-1)
            total_w = total_w + float(end - start)
    # Pad-aware weighted mean log-prob keeps RL gradients focused on generated content & EOS.
    return total_lp / total_w.clamp_min(1.0)


def _load_bpe(data_dir: Path, vocab_size: int):
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    vocab = pickle.loads((data_dir / f"bpe_vocab_{vocab_size}.pickle").read_bytes())
    merges = pickle.loads((data_dir / f"bpe_merges_{vocab_size}.pickle").read_bytes())
    pat_name = meta.get("pretokenizer", "thai_code_v2")
    pat = meta.get("pretokenize_pattern") or {
        "thai_code_v2": THAI_CODE_V2_PRETOKENIZE_PATTERN,
        "thai_code": THAI_CODE_PRETOKENIZE_PATTERN,
    }.get(pat_name, LEGACY_GPT2_PRETOKENIZE_PATTERN)
    return BPETokenizer(vocab, merges, special_tokens=meta["special_tokens"], pretokenize_pattern=pat), meta


def _grpo_step(
    policy,
    ref_model,
    vqvae,
    tokenizer,
    prompt_text: str,
    tests: str,
    cfg,
    layout,
    *,
    group_size: int,
    temperature: float,
    kl_beta: float,
    device,
    pad_id: int,
    eos_id: int,
    pad_span_weight: float = 0.1,
    timeout_s: float = 2.0,
):
    """Run one parallel GRPO step on a single prompt; returns metrics dict (and loss tensor)."""
    prefix_len = int(cfg.model.prefix_len)
    user_tok = tokenizer.special_tokens.get("user_token", "")
    asst_tok = tokenizer.special_tokens.get("assistant_token", "")
    formatted = f"{user_tok}{prompt_text}{asst_tok}" if (user_tok and asst_tok) else prompt_text
    p_ids = tokenizer.encode(formatted)[:prefix_len]
    p_pad = p_ids + [pad_id] * (prefix_len - len(p_ids))
    prefix_batch = torch.tensor([p_pad] * group_size, dtype=torch.long, device=device)
    pad_mask = prefix_batch == pad_id

    policy.eval()
    with torch.no_grad():
        code_idx, latents = policy.generate(
            None,
            prefix_batch,
            temperature=temperature,
            top_k=40,
            top_p=0.95,
            # Must stay hard (soft_decisions=False): soft_decisions=True with thr=0.0 feeds
            # identical deterministic expectations across all G rollouts (zero variance -> adv=0)
            # and mismatches compute_sequence_code_logprobs, which uses hard idx_to_ncm_input(code_idx).
            soft_decisions=False,
            soft_entropy_threshold=0.0,
            use_kv_cache=True,
            return_latent=True,
        )
        tok_tensor = vqvae.decoder(latents).argmax(dim=-1)
        tok_ids = tok_tensor.tolist()

    rewards_list = []
    passed_cnt = 0
    for row in tok_ids:
        if eos_id in row:
            row = row[: row.index(eos_id)]
        text = tokenizer.decode(row, skip_special_tokens=False)
        r, info = compute_verifiable_reward(text, tests, timeout_s=timeout_s)
        rewards_list.append(r)
        if info["asserts_total"] > 0 and info["asserts_passed"] == info["asserts_total"]:
            passed_cnt += 1

    rewards = torch.tensor(rewards_list, dtype=torch.float32, device=device)
    adv = group_relative_advantages(rewards)

    policy.train()
    new_lp = compute_sequence_code_logprobs(
        policy, vqvae, prefix_batch, pad_mask, code_idx, cfg, layout,
        target_tok_ids=tok_tensor, pad_id=pad_id, pad_span_weight=pad_span_weight,
    )
    with torch.no_grad():
        ref_lp = (
            compute_sequence_code_logprobs(
                ref_model, vqvae, prefix_batch, pad_mask, code_idx, cfg, layout,
                target_tok_ids=tok_tensor, pad_id=pad_id, pad_span_weight=pad_span_weight,
            )
            if ref_model is not None
            else new_lp.detach()
        )

    # Exact GRPO-style objective (on-policy single update per rollout + unbiased positive KL estimator).
    log_r = (ref_lp - new_lp).clamp(-10.0, 10.0)
    ratio_kl = torch.exp(log_r) - log_r - 1.0
    loss = -(adv.detach() * new_lp).mean() + kl_beta * ratio_kl.mean()
    return loss, {
        "reward_mean": float(rewards.mean().item()),
        "reward_max": float(rewards.max().item()),
        "passed": passed_cnt,
        "group_size": group_size,
        "kl": float(ratio_kl.mean().detach().item()),
        "loss": float(loss.detach().item()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--generator-ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--problems-jsonl", default="eval_data/thai_code_rl_train.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.0e-5)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--pad-span-weight", type=float, default=0.1)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    set_seed(args.seed)
    cfg = load_yaml(args.config)
    device = get_device(args.device)
    data_dir = resolve_path(root, args.data_dir)
    out_dir = resolve_path(root, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, _ = _load_bpe(data_dir, int(cfg.vqvae.in_vocab_size))
    eos_id, pad_id = resolve_special_token_ids(data_dir, cfg)

    vqvae = VQVAE(**OmegaConf.to_container(cfg.vqvae, resolve=True)).to(device).eval()
    load_checkpoint(resolve_path(root, cfg.tokenizer.checkpoint_path), model=vqvae, map_location=device, strict=True)
    for p in vqvae.parameters():
        p.requires_grad = False

    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    policy = NextConceptTransformer(vqvae_local=vqvae, config=model_cfg).to(device)
    gen_ckpt = load_checkpoint(resolve_path(root, args.generator_ckpt), model=policy, map_location=device, strict=True)
    inherited_inf = gen_ckpt.get("inference") if isinstance(gen_ckpt, dict) else None

    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    layout = build_target_layout(policy, cfg)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    problems = [
        json.loads(ln)
        for ln in resolve_path(root, args.problems_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    rng = random.Random(args.seed)
    history = []

    for step in range(args.steps):
        prob = rng.choice(problems)
        optimizer.zero_grad(set_to_none=True)
        with get_autocast(device, bool(cfg.train.get("amp", True)), str(cfg.train.get("amp_dtype", "bf16"))):
            loss, metrics = _grpo_step(
                policy, ref_model, vqvae, tokenizer,
                str(prob["prompt"]), str(prob["tests"]), cfg, layout,
                group_size=args.group_size, temperature=args.temperature,
                kl_beta=args.kl_beta, device=device, pad_id=pad_id, eos_id=eos_id,
                pad_span_weight=args.pad_span_weight,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        metrics["step"] = step + 1
        metrics["problem_id"] = prob.get("id", "")
        history.append(metrics)
        if (step + 1) % 5 == 0 or step == 0 or step + 1 == args.steps:
            print(
                f"grpo {step+1}/{args.steps} [{metrics['problem_id']}] "
                f"reward={metrics['reward_mean']:.3f} (max={metrics['reward_max']:.2f}) "
                f"pass={metrics['passed']}/{args.group_size} kl={metrics['kl']:.4f}"
            )

    save_extra = {"config": OmegaConf.to_container(cfg, resolve=True), "history": history}
    if isinstance(inherited_inf, dict):
        save_extra["inference"] = inherited_inf
    save_checkpoint(out_dir / "generator_grpo.pt", policy, step=args.steps - 1, extra=save_extra)
    (out_dir / "grpo_metrics.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done. saved {out_dir / 'generator_grpo.pt'}")


if __name__ == "__main__":
    main()
