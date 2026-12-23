"""Diagnostic tool to isolate Base vs SFT failure and measure Mode A (single-level) vs Mode B (compounding) per level.

Part 1 (Base unconditional):
  - Uses generator_base/generator.pt + tokenizer/tokenizer_best.pt (NOT polished).
  - Generates N raw unconditional samples at temperature=0.4 (no refiner, no code guards).

Part 2 (SFT causal level A/B):
  - Uses generator_think_sft_r3_2s/generator.pt + tokenizer_r3_2s/tokenizer_polished.pt.
  - Encodes SFT-formatted targets (with <|answer|>...<|/answer|> + EOS + pad) and prompt prefix (pad mask, query_level0).
  - Runs greedy (argmax) decoding with NO refiner and NO code guards.
  - Sanity checks:
      * all_clean (every level forced to ground-truth code) must match polished tokenizer recon_pass@1.
      * Mode B k=0 must match model.generate(None, pfx, temperature=0.0) bit-for-bit on all code indices.
  - Measures Mode A (only level k replaced by generator greedy prediction; all other levels clean)
    and Mode B (levels < k clean; levels >= k rolled out greedily by generator) for k=0..L-1.
  - Scores with the exact same evaluate_pass1 extractor/harness as recon_pass1_eval and writes --out-json.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import keyword
import re
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from models.next_concept import NextConceptTransformer
from models.refiner import CausalTokenRefiner, build_ascii_ident_token_mask
from models.vqvae import VQVAE
from scripts.eval_diag_guards import _apply_guard, _extract_entry_point
from scripts.eval_thai_code import _load_bpe_from_dir, evaluate_pass1
from utils.train_utils import get_device, load_checkpoint, load_yaml, set_seed, strip_orig_mod_prefix


def _load_vqvae_and_gen(model_cfg_path: str, tok_ckpt: str, gen_ckpt: str, device: torch.device):
    cfg = load_yaml(model_cfg_path)
    # Support both training YAMLs (cfg.vqvae) and assembled eval YAMLs (cfg.tokenizer.vqvae).
    vq_node = cfg.vqvae if "vqvae" in cfg else cfg.tokenizer.vqvae
    vq_dict = OmegaConf.to_container(vq_node, resolve=True)
    vqvae = VQVAE(**vq_dict).to(device).eval()
    load_checkpoint(Path(tok_ckpt), model=vqvae, map_location=device, strict=True)

    ncm_cfg = cfg.model.copy()
    if "levels" not in ncm_cfg:
        ncm_cfg.levels = list(vq_dict["vector_quantizer_config"]["levels"]["manual_levels"])
    if "vocab_sizes" not in ncm_cfg:
        vsz = vq_dict.get("vqvae_vocab_size") or vq_dict["vector_quantizer_config"]["vqvae_vocab_size"]
        ncm_cfg.vocab_sizes = list(vsz)

    gen_raw = torch.load(gen_ckpt, map_location="cpu", weights_only=False)
    gen_sd = strip_orig_mod_prefix(gen_raw.get("model", gen_raw))
    model = NextConceptTransformer(vqvae_local=vqvae, config=ncm_cfg).to(device).eval()
    missing, unexpected = model.load_state_dict(gen_sd, strict=False)
    # Fail immediately on any real missing/unexpected parameter (ignore frozen VQ/RoPE buffers only).
    missing_params = [k for k in missing if not k.startswith("vqvae_local.")]
    unexpected_params = [k for k in unexpected if not k.startswith("vqvae_local.")]
    if missing_params or unexpected_params:
        raise RuntimeError(
            f"Checkpoint/config mismatch for {gen_ckpt}: "
            f"missing={missing_params[:10]} (total {len(missing_params)}), "
            f"unexpected={unexpected_params[:10]} (total {len(unexpected_params)})"
        )
    return cfg, vqvae, model


def _build_prefix_and_kv(model: NextConceptTransformer, vqvae: VQVAE, pfx: torch.Tensor, pad_id: int):
    B, P = pfx.shape
    dev = pfx.device
    pm = pfx == int(pad_id)
    if model.use_ctx_encoder:
        prefix_emb = model._encode_context(pfx[:, :P])
    else:
        if model.raw_token_prefix:
            enc = vqvae.encoder
            if model.contextual_prefix and len(getattr(enc, "blocks", [])) > 0:
                z_p = enc.forward_nopos(pfx)[:, :P, :]
            else:
                z_p = enc.wte(pfx)[:, :P, :]
        else:
            z_p = vqvae.encode_z(pfx)[:, :P, :]
        prefix_emb = model.transformer.wte(z_p)
    if not model.use_rope:
        prefix_emb = prefix_emb + model.wpe(model.wp_prefix)
    level_pos_embed = (
        model.transformer.wle(model.lvl_1L)
        if model.config.use_level_encoding
        else torch.zeros(1, model.L - model.levels[0], model.config.n_embd, device=dev)
    )
    if not model.use_rope:
        level_pos_embed = level_pos_embed + model.wpe(model.wp_1L)
    pbias = torch.zeros(B, 1, 1, P, device=dev).masked_fill_(pm[:, None, None, :], float("-inf"))
    pfx_mask = torch.zeros(1, 1, P, P, device=dev) + pbias
    rope_p = (model.rope_cos_gen_0, model.rope_sin_gen_0) if model.use_rope else None
    _, prefix_kv = model._kv_prefix(prefix_emb, pfx_mask, rope_p)
    return prefix_emb, level_pos_embed, pm, pbias, pfx_mask, rope_p, prefix_kv


@torch.no_grad()
def _predict_level_greedy(
    model: NextConceptTransformer,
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
) -> torch.Tensor:
    B, P = prefix_emb.size(0), model.prefix_len
    dev = prefix_emb.device
    if lvl_i == 0:
        if model.query_level0:
            l0 = model.levels[0]
            m0 = torch.zeros(1, 1, l0, P + l0, device=dev) + F.pad(pbias, (0, l0))
            if model.l0_ar:
                vq = model.vqvae_local[0].vq
                _E0 = vq.embeddings[0]
                m0[:, :, :, P:] = m0[:, :, :, P:] + torch.triu(
                    torch.full((l0, l0), float("-inf"), device=dev), diagonal=1
                )
                base_q = model.build_l0_query_input(B, prefix_emb.dtype)
                x_in_ar, codes = base_q, []
                for t in range(l0):
                    q0 = model.transformer.wte(x_in_ar)
                    if not model.use_rope:
                        q0 = q0 + model.wpe(model.wp_1L[:, :l0])
                    if model.config.use_level_encoding:
                        q0 = q0 + model.transformer.wle(model.lvl_1L[:, :l0])
                    logits = model._kv_level(q0, prefix_kv, m0, rope_p, 0)
                    codes.append(logits[:, t : t + 1, :].argmax(dim=-1))
                    if t + 1 < l0:
                        known = torch.cat(codes, dim=1)
                        x_in_ar = torch.cat(
                            [base_q[:, :1], _E0(known).to(base_q.dtype), base_q[:, t + 2 :]], dim=1
                        )
                return torch.cat(codes, dim=1)
            _q0 = model.build_l0_query_input(B, prefix_emb.dtype)
            if model.use_post_upsample_conv:
                _q0 = model._apply_post_upsample_conv_single(_q0, 0)
            q0 = model.transformer.wte(_q0)
            if not model.use_rope:
                q0 = q0 + model.wpe(model.wp_1L[:, :l0])
            if model.config.use_level_encoding:
                q0 = q0 + model.transformer.wle(model.lvl_1L[:, :l0])
            logits = model._kv_level(q0, prefix_kv, m0, rope_p, 0)
        else:
            h = prefix_emb
            for blk in model.transformer.blocks:
                h = blk(h, attn_mask=pfx_mask, rope_cos_sin=rope_p)
            h = model.transformer.ln_f(h)
            logits = model.lm_head_l0(model._level0_slice(h, pm))
        return logits.argmax(dim=-1)

    prev_idx = lvl_i - 1
    if model.use_post_upsample_conv:
        x_in = model._apply_post_upsample_conv_single(x_in, prev_idx + (1 - model._lvl_first))
    L_cur = model.levels[lvl_i]
    x = model.transformer.wte(x_in) + level_pos_embed[:, level_acum : level_acum + L_cur, :]
    hi = prev_idx + (1 - model._lvl_first)
    rope_k = (getattr(model, f"rope_cos_gen_{hi}"), getattr(model, f"rope_sin_gen_{hi}")) if model.use_rope else None
    lvl_mask = torch.zeros(1, 1, L_cur, P + L_cur, device=dev) + F.pad(pbias, (0, L_cur))
    logits = model._kv_level(x, prefix_kv, lvl_mask, rope_k, hi)
    return logits.argmax(dim=-1)


@torch.no_grad()
def _decode_idx_to_tok_ids_and_texts(
    vqvae: VQVAE, idx_seq: torch.Tensor, pre_tok, eos_id: int, ctx_len: int,
    prefix_head=None, pfx: torch.Tensor | None = None, pad_id: int = 1, thai_mask: torch.Tensor | None = None,
) -> tuple[list[list[int]], list[str]]:
    vq = vqvae.vq
    B = idx_seq.size(0)
    z_hat = torch.zeros(B, ctx_len, vqvae.embed_dim, device=idx_seq.device)
    off = 0
    for lvl_i, ll in enumerate(vq.levels):
        end = off + int(ll)
        z_hat, _ = vq.get_next_autoregressive_input(lvl_i, z_hat, vq.embeddings[lvl_i](idx_seq[:, off:end]))
        off = end
    if prefix_head is None:
        logits = vqvae.decoder(z_hat)
    else:  # v4: prompt-conditioned decoder head (models/prompt_copy.py); head.use_prompt=False is the control
        dec_h = vqvae.decoder.forward_hidden(z_hat)
        base = vqvae.decoder.output_layer(dec_h)
        logits = prefix_head(dec_h, base, vqvae.decoder.output_layer, vqvae.encoder.wte, pfx, pfx == int(pad_id),
                             use_prompt=prefix_head.use_prompt)
    if thai_mask is not None:  # v4.1 script guard: no Thai tokens in the code part of Python windows
        from utils.code_guards import apply_script_guard
        logits = apply_script_guard(logits, pre_tok, thai_mask)
    tok_ids = logits.argmax(dim=-1).tolist()
    trimmed_ids, texts = [], []
    for row in tok_ids:
        if eos_id in row:
            row = row[: row.index(eos_id)]
        trimmed_ids.append(row)
        texts.append(pre_tok.decode(row, skip_special_tokens=False))
    return trimmed_ids, texts


def _decode_idx_to_texts(vqvae: VQVAE, idx_seq: torch.Tensor, pre_tok, eos_id: int, ctx_len: int) -> list[str]:
    _, texts = _decode_idx_to_tok_ids_and_texts(vqvae, idx_seq, pre_tok, eos_id, ctx_len)
    return texts


_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SYNTAX_CHARS = set("()[]{}:,.;=+-*/%<>!&|^~@#\\'\n\r\t ")


def _token_bucket(tok_str: str, prompt_idents: set[str]) -> str:
    stripped = tok_str.strip()
    if not stripped:
        return "syntax_punct_indent"
    if all(ch in _SYNTAX_CHARS for ch in tok_str):
        return "syntax_punct_indent"
    if _IDENT_RE.fullmatch(stripped) and not keyword.iskeyword(stripped):
        return "prompt_ident" if stripped in prompt_idents else "other_ident"
    return "other"


def _analyze_token_diffs(
    probs: list[dict],
    clean_ids_list: list[list[int]],
    pred_ids_list: list[list[int]],
    clean_texts: list[str],
    pred_texts: list[str],
    pre_tok,
    clean_failures: set[str],
    pred_failures: dict[str, str],
) -> dict:
    totals = {"prompt_ident": 0, "other_ident": 0, "syntax_punct_indent": 0, "other": 0, "len_eos": 0}
    regressed_totals = {"prompt_ident": 0, "other_ident": 0, "syntax_punct_indent": 0, "other": 0, "len_eos": 0}
    items = []
    for i, p in enumerate(probs):
        pid = str(p.get("id", i))
        prompt_text = str(p.get("prompt", ""))
        prompt_idents = set(_IDENT_RE.findall(prompt_text))
        c_ids = clean_ids_list[i]
        p_ids = pred_ids_list[i]
        n_min = min(len(c_ids), len(p_ids))
        diffs = []
        counts = {"prompt_ident": 0, "other_ident": 0, "syntax_punct_indent": 0, "other": 0, "len_eos": 0}
        for pos in range(n_min):
            if c_ids[pos] != p_ids[pos]:
                c_tok = pre_tok.decode([c_ids[pos]], skip_special_tokens=False)
                p_tok = pre_tok.decode([p_ids[pos]], skip_special_tokens=False)
                cat = _token_bucket(c_tok, prompt_idents)
                counts[cat] += 1
                totals[cat] += 1
                if pid not in clean_failures and pid in pred_failures:
                    regressed_totals[cat] += 1
                if len(diffs) < 25:
                    diffs.append({"pos": pos, "cat": cat, "clean": c_tok, "pred": p_tok})
        if len(c_ids) != len(p_ids):
            extra = abs(len(c_ids) - len(p_ids))
            counts["len_eos"] += extra
            totals["len_eos"] += extra
            if pid not in clean_failures and pid in pred_failures:
                regressed_totals["len_eos"] += extra
        items.append({
            "id": pid,
            "clean_passed": pid not in clean_failures,
            "pred_passed": pid not in pred_failures,
            "pred_reason": pred_failures.get(pid, "ok"),
            "n_diff_tokens": sum(counts.values()),
            "counts": counts,
            "diffs_sample": diffs,
            "clean_text": clean_texts[i],
            "pred_text": pred_texts[i],
        })
    return {"totals_all_20": totals, "totals_regressed_only": regressed_totals, "items": items}


def _normalize_bench_for_eval(bench_path: Path) -> tuple[Path, bool]:
    """Normalize HumanEval-style JSONL (`test` + `entry_point`) into `tests` so evaluate_pass1 actually runs check()."""
    rows = [json.loads(ln) for ln in bench_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    needs_norm = any(("tests" not in r) and ("test" in r) for r in rows)
    if not needs_norm:
        return bench_path, False
    norm_rows = []
    for r in rows:
        nr = dict(r)
        if not nr.get("tests") and nr.get("test"):
            test_src = str(nr["test"])
            ep = str(nr.get("entry_point") or "")
            if ep and f"check({ep})" not in test_src:
                test_src = f"{test_src}\ncheck({ep})\n"
            nr["tests"] = test_src
        if not nr.get("tests"):
            raise ValueError(f"Benchmark row {nr.get('id')} has neither 'tests' nor 'test'")
        norm_rows.append(nr)
    tf = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
    try:
        for nr in norm_rows:
            tf.write(json.dumps(nr, ensure_ascii=False) + "\n")
        return Path(tf.name), True
    finally:
        tf.close()


def _score_texts(bench_path: Path, texts: list[str], timeout_s: float = 3.0) -> tuple[dict, dict[str, str]]:
    eval_bench_path, is_tmp_bench = _normalize_bench_for_eval(bench_path)
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        for i, txt in enumerate(texts):
            tf.write(json.dumps({"dataset_index": i, "output": txt}, ensure_ascii=False) + "\n")
        tmp_path = Path(tf.name)
    try:
        res = evaluate_pass1(eval_bench_path, tmp_path, timeout_s=timeout_s, max_failures=None)  # regression/split logic needs ALL failures
    finally:
        tmp_path.unlink(missing_ok=True)
        if is_tmp_bench:
            eval_bench_path.unlink(missing_ok=True)
    failures = {str(f["id"]): str(f.get("reason", "fail")) for f in res.get("failures", [])}
    return {
        "total": res["total"],
        "syntax_ok": res["syntax_ok"],
        "passed": res["passed"],
        "pass_at_1": res["pass_at_1"],
    }, failures


def run_base_unconditional(
    model_cfg: str,
    tok_ckpt: str,
    gen_ckpt: str,
    data_dir: str,
    *,
    level0_unigram: str | None = None,
    num_samples: int = 5,
    temperature: float = 0.4,
    device: torch.device,
) -> list[str]:
    cfg, vqvae, model = _load_vqvae_and_gen(model_cfg, tok_ckpt, gen_ckpt, device)
    vq_node = cfg.vqvae if "vqvae" in cfg else cfg.tokenizer.vqvae
    pre_tok = _load_bpe_from_dir(Path(data_dir), int(vq_node.in_vocab_size))
    eos_id = int(getattr(pre_tok, "eos_token_id", 0) or 0)
    pfx = torch.full((num_samples, int(model.prefix_len)), eos_id, dtype=torch.long, device=device)
    l0_idx = None
    if not model.query_level0 and not model.predict_level0:
        l0_len = int(model.levels[0])
        l0_vocab = int(vqvae.vq.vqvae_vocab_sizes[0])
        if level0_unigram and Path(level0_unigram).is_file():
            u = torch.load(level0_unigram, map_location=device, weights_only=False)
            probs = (u.get("level0_unigram", u) if isinstance(u, dict) else u).float().clamp_min(1e-12)
            probs = probs / probs.sum()
            l0_idx = torch.multinomial(probs.expand(num_samples, -1) if probs.dim() == 1 else probs, num_samples=l0_len, replacement=True)
            print(f"sampled base level-0 from {level0_unigram} (shape={tuple(l0_idx.shape)})")
        else:
            l0_idx = torch.randint(0, l0_vocab, (num_samples, l0_len), device=device)
            print("warning: no --base-level0-unigram provided; sampling base level-0 uniformly")
    with torch.no_grad():
        idx_out = model.generate(l0_idx, pfx, temperature=float(temperature), top_k=40, top_p=0.9, soft_decisions=False)
    texts = _decode_idx_to_texts(vqvae, idx_out, pre_tok, eos_id, int(vq_node.context_length))
    print(f"\n=== Part 1: Base Unconditional Samples (temp={temperature}, n={num_samples}, prefix_len={model.prefix_len}, query_l0={model.query_level0}) ===")
    for i, t in enumerate(texts):
        print(f"--- Base Sample {i+1} ---\n{t[:600]}\n")
    return texts


@torch.no_grad()
def _decode_idx_with_refiner(
    vqvae: VQVAE,
    idx_seq: torch.Tensor,
    pre_tok,
    eos_id: int,
    ctx_len: int,
    refiner: CausalTokenRefiner,
    pfx: torch.Tensor,
    pm: torch.Tensor,
    ident_token_mask: torch.Tensor | None,
    conf_threshold: float = 0.0,
) -> list[str]:
    z_q = vqvae.vq.idx_to_z_q(idx_seq)
    dec_h = vqvae.decoder.forward_hidden(z_q)
    base_logits = vqvae.decoder.output_layer(dec_h)
    ref_logits = refiner.refine_parallel(
        dec_h,
        base_logits,
        vqvae.encoder.wte,
        vqvae.decoder.output_layer,
        base_tokens=base_logits.argmax(dim=-1),
        prefix_ids=pfx,
        prefix_pad_mask=pm,
        ident_token_mask=ident_token_mask,
        conf_threshold=conf_threshold,
    )
    tok_ids = ref_logits.argmax(dim=-1).tolist()
    texts = []
    for row in tok_ids:
        if eos_id in row:
            row = row[: row.index(eos_id)]
        texts.append(pre_tok.decode(row, skip_special_tokens=False))
    return texts


def _load_refiner_ckpt(refiner_ckpt: str, pre_tok, vocab_size: int, device: torch.device):
    raw = torch.load(refiner_ckpt, map_location="cpu", weights_only=False)
    rcfg = raw.get("refiner_config", {})
    refiner = CausalTokenRefiner(**rcfg).to(device).eval()
    refiner.load_state_dict(strip_orig_mod_prefix(raw.get("model", raw)), strict=True)
    ident_mask = build_ascii_ident_token_mask(pre_tok, vocab_size, device=device) if refiner.use_prefix_copy else None
    print(f"loaded refiner {refiner_ckpt} (use_prefix_copy={refiner.use_prefix_copy})")
    return refiner, ident_mask


def _apply_guards_batch(probs: list[dict], texts: list[str]) -> list[str]:
    out = []
    for p, t in zip(probs, texts):
        g_txt, _ = _apply_guard(t, prompt=str(p.get("prompt", "")), entry_point=_extract_entry_point(p))
        out.append(g_txt)
    return out


def _strip_entry_docstring(code: str, entry_point: str | None) -> str:
    """Drop the docstring of the entry function by line range (keeps the original formatting)."""
    import ast
    tree = ast.parse(code)
    funcs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    fn = next((f for f in funcs if f.name == entry_point), funcs[-1] if funcs else None)
    if fn is None or not fn.body or not isinstance(fn.body[0], ast.Expr):
        return code
    doc = fn.body[0]
    if not (isinstance(doc.value, ast.Constant) and isinstance(doc.value.value, str)):
        return code
    lines = code.splitlines(keepends=True)
    out = "".join(lines[: doc.lineno - 1] + lines[doc.end_lineno :])
    ast.parse(out)  # body may become empty only if the docstring was the whole body
    return out


def run_sft_level_ab(
    model_cfg: str,
    tok_ckpt: str,
    gen_ckpt: str,
    data_dir: str,
    bench_jsonl: str,
    *,
    device: torch.device,
    timeout_s: float = 3.0,
    refiner_ckpt: str | None = None,
    refiner_conf_threshold: float = 0.0,
    batch_size: int = 16,
    ks: list[int] | None = None,
    save_ids: bool = False,
    strip_docstring: bool = False,
    prefix_head_ckpt: str | None = None,
    script_guard: bool = False,
) -> dict:
    cfg, vqvae, model = _load_vqvae_and_gen(model_cfg, tok_ckpt, gen_ckpt, device)
    vq = vqvae.vq
    vq_node = cfg.vqvae if "vqvae" in cfg else cfg.tokenizer.vqvae
    ctx_len = int(vq_node.context_length)
    prefix_len = int(model.prefix_len)
    pre_tok = _load_bpe_from_dir(Path(data_dir), int(vq_node.in_vocab_size))
    st = getattr(pre_tok, "special_tokens", {}) or {}
    eos_id = int(getattr(pre_tok, "eos_token_id", 0) or 0)
    pad_id = int(getattr(pre_tok, "pad_token_id", 1) or 1)
    thai_mask = None
    if script_guard:
        from utils.code_guards import thai_token_mask
        thai_mask = thai_token_mask(pre_tok, int(vq_node.in_vocab_size))
    u_tok, a_tok = st.get("user_token", ""), st.get("assistant_token", "")
    ans_s, ans_e = st.get("answer_start", "<|answer|>"), st.get("answer_end", "<|/answer|>")

    bench_path = Path(bench_jsonl)
    probs = [json.loads(ln) for ln in bench_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pfx_rows, tgt_rows, pfx_truncated, tgt_truncated = [], [], [], []
    for p in probs:
        raw_p_ids = pre_tok.encode(f"{u_tok}{p['prompt']}{a_tok}")
        pfx_truncated.append(len(raw_p_ids) > prefix_len)
        p_ids = raw_p_ids[:prefix_len]
        p_ids = p_ids + [pad_id] * (prefix_len - len(p_ids))
        # Match SFT target formatting: <|answer|>\n<full_function>\n<|/answer|> + EOS + pad.
        # For HumanEval-style benchmarks, canonical_solution is only the body, so prepend prompt.
        if p.get("reference"):
            ref_code = str(p["reference"])
        else:
            cs = str(p.get("canonical_solution") or "")
            pr = str(p.get("prompt") or "")
            if pr and cs and cs[:1].isspace():  # body-only (indented); a nested `def` at the start must not count as a full function
                ref_code = pr + ("" if pr.endswith("\n") else "\n") + cs
            else:
                ref_code = cs
        if strip_docstring:
            ref_code = _strip_entry_docstring(ref_code, p.get("entry_point"))
        raw_t_ids = pre_tok.encode(f"{ans_s}\n{ref_code}\n{ans_e}")
        tgt_truncated.append(len(raw_t_ids) > ctx_len - 1)
        t_ids = raw_t_ids[: ctx_len - 1] + [eos_id]
        t_ids = t_ids + [pad_id] * (ctx_len - len(t_ids))
        pfx_rows.append(p_ids)
        tgt_rows.append(t_ids)
    n_trunc = sum(pfx_truncated)
    n_tgt_trunc = sum(tgt_truncated)
    print(f"prompt truncation check: {n_trunc}/{len(probs)} prompts exceeded prefix_len={prefix_len}")
    print(f"target truncation check: {n_tgt_trunc}/{len(probs)} targets exceeded ctx_len-1={ctx_len - 1}")
    pfx_all = torch.tensor(pfx_rows, dtype=torch.long)
    tgt_all = torch.tensor(tgt_rows, dtype=torch.long)
    n_probs = len(probs)
    bs = max(1, int(batch_size))

    n_lvl = len(vq.levels)
    offsets = []
    cur = 0
    for ll in vq.levels:
        offsets.append((cur, cur + int(ll)))
        cur += int(ll)

    refiner = None
    ident_mask = None
    if refiner_ckpt:
        refiner, ident_mask = _load_refiner_ckpt(refiner_ckpt, pre_tok, int(vq_node.in_vocab_size), device)

    prefix_head = None
    if prefix_head_ckpt:
        from models.prompt_copy import PromptCopyHead
        hck = torch.load(prefix_head_ckpt, map_location="cpu", weights_only=False)
        prefix_head = PromptCopyHead(dim=int(hck["dim"]), n_head=8, n_layer=2, prompt_len=prefix_len).to(device).eval()
        prefix_head.load_state_dict(hck["head"], strict=True)  # strict: a changed head definition must fail loudly
        prefix_head.use_prompt = bool(hck.get("use_prompt", True))
        print(f"prefix head: {prefix_head_ckpt} (step {hck.get('step')}, use_prompt={prefix_head.use_prompt})")

    def _chunk_encode(t_cpu):
        chunks = []
        for s in range(0, n_probs, bs):
            chunks.append(vqvae.encode(t_cpu[s : s + bs].to(device)).cpu())
        return torch.cat(chunks, dim=0)

    def _chunk_decode_tok_ids_texts(idx_cpu):
        all_ids, all_txts = [], []
        for s in range(0, n_probs, bs):
            ids_c, txts_c = _decode_idx_to_tok_ids_and_texts(
                vqvae, idx_cpu[s : s + bs].to(device), pre_tok, eos_id, ctx_len,
                prefix_head=prefix_head, pfx=pfx_all[s : s + bs].to(device), pad_id=pad_id, thai_mask=thai_mask,
            )
            all_ids.extend(ids_c)
            all_txts.extend(txts_c)
        return all_ids, all_txts

    def _chunk_decode_refiner(idx_cpu):
        all_txts = []
        for s in range(0, n_probs, bs):
            p_c = pfx_all[s : s + bs].to(device)
            pm_c = p_c == int(pad_id)
            all_txts.extend(_decode_idx_with_refiner(
                vqvae, idx_cpu[s : s + bs].to(device), pre_tok, eos_id, ctx_len, refiner, p_c, pm_c, ident_mask, refiner_conf_threshold
            ))
        return all_txts

    def _chunk_generate():
        chunks = []
        for s in range(0, n_probs, bs):
            chunks.append(model.generate(None, pfx_all[s : s + bs].to(device), temperature=0.0, top_k=0, top_p=1.0, use_kv_cache=True).cpu())
        return torch.cat(chunks, dim=0)

    def _chunk_mode_a(idx_clean_cpu, k: int):
        out = idx_clean_cpu.clone()
        for s in range(0, n_probs, bs):
            e = min(s + bs, n_probs)
            p_c = pfx_all[s:e].to(device)
            ic_c = idx_clean_cpu[s:e].to(device)
            prefix_emb, level_pos_embed, pm, pbias, pfx_mask, rope_p, prefix_kv = _build_prefix_and_kv(model, vqvae, p_c, pad_id)
            z_hat_a = torch.zeros(e - s, ctx_len, vqvae.embed_dim, device=device)
            lvl_acum = int(model.levels[0]) if model.query_level0 else 0
            x_in = None
            for i in range(k):
                c_i = ic_c[:, offsets[i][0] : offsets[i][1]]
                z_hat_a, x_in = vq.get_next_autoregressive_input(i, z_hat_a, vq.embeddings[i](c_i))
                if i > 0:
                    lvl_acum += int(model.levels[i])
            pred_k = _predict_level_greedy(
                model, k, x_in, prefix_emb, level_pos_embed, pm, pbias, pfx_mask, rope_p, prefix_kv, lvl_acum,
            )
            out[s:e, offsets[k][0] : offsets[k][1]] = pred_k.cpu()
        return out

    def _chunk_mode_b(idx_clean_cpu, k: int):
        out = idx_clean_cpu.clone()
        for s in range(0, n_probs, bs):
            e = min(s + bs, n_probs)
            p_c = pfx_all[s:e].to(device)
            ic_c = idx_clean_cpu[s:e].to(device)
            prefix_emb, level_pos_embed, pm, pbias, pfx_mask, rope_p, prefix_kv = _build_prefix_and_kv(model, vqvae, p_c, pad_id)
            z_hat_b = torch.zeros(e - s, ctx_len, vqvae.embed_dim, device=device)
            lvl_acum_b = int(model.levels[0]) if model.query_level0 else 0
            x_in_b = None
            for i in range(n_lvl):
                if i < k:
                    cur_c = ic_c[:, offsets[i][0] : offsets[i][1]]
                else:
                    cur_c = _predict_level_greedy(
                        model, i, x_in_b, prefix_emb, level_pos_embed, pm, pbias, pfx_mask, rope_p, prefix_kv, lvl_acum_b,
                    )
                    out[s:e, offsets[i][0] : offsets[i][1]] = cur_c.cpu()
                z_hat_b, x_in_b = vq.get_next_autoregressive_input(i, z_hat_b, vq.embeddings[i](cur_c))
                if i > 0:
                    lvl_acum_b += int(model.levels[i])
        return out

    with torch.no_grad():
        idx_clean = _chunk_encode(tgt_all)

        # Sanity check 1: all-clean codes MUST match polished tokenizer recon_pass@1.
        clean_ids_list, clean_texts = _chunk_decode_tok_ids_texts(idx_clean)
        clean_score, clean_failures = _score_texts(bench_path, clean_texts, timeout_s=timeout_s)
        clean_fail_ids = set(clean_failures.keys())
        print(f"\n=== Part 2: SFT Causal Level A/B (n={len(probs)}, levels={n_lvl}, batch_size={bs}) ===")
        print(f"SANITY all_clean: syntax_ok={clean_score['syntax_ok']}/{clean_score['total']} passed={clean_score['passed']}/{clean_score['total']} (pass@1={clean_score['pass_at_1']:.4f})")
        clean_ref_score = None
        if refiner is not None:
            clean_ref_texts = _chunk_decode_refiner(idx_clean)
            clean_ref_score, _ = _score_texts(bench_path, clean_ref_texts, timeout_s=timeout_s)
            print(f"SANITY all_clean+refiner: syntax_ok={clean_ref_score['syntax_ok']}/{clean_ref_score['total']} passed={clean_ref_score['passed']}/{clean_ref_score['total']} (pass@1={clean_ref_score['pass_at_1']:.4f})")

        # Sanity check 2: Mode B k=0 MUST match model.generate(..., temperature=0.0) bit-for-bit on ALL code indices!
        gen_greedy = _chunk_generate()
        exact_match_b0 = None
        mode_a = {}
        mode_b = {}
        mode_b_token_diffs = {}
        mode_b_eval_matrix = {}
        mode_b_ids = {}
        capture_ks = {n_lvl - 2, n_lvl - 1}
        print(f"{'k':>3} | {'A syntax':>8} {'A pass':>7} | {'B syntax':>8} {'B pass':>7}")
        print("-" * 46)
        for k in (ks if ks is not None else range(n_lvl)):
            idx_a = _chunk_mode_a(idx_clean, k)
            _, texts_a = _chunk_decode_tok_ids_texts(idx_a)
            res_a, _ = _score_texts(bench_path, texts_a, timeout_s=timeout_s)
            mode_a[str(k)] = res_a

            idx_b = _chunk_mode_b(idx_clean, k)
            if k == 0:
                exact_match_b0 = float((idx_b == gen_greedy).float().mean().item())
                print(f"SANITY B(k=0) vs model.generate(temp=0) exact code match: {exact_match_b0:.4f}")
                if exact_match_b0 < 1.0:
                    print(f"WARNING: B(k=0) != model.generate(temp=0) on {(idx_b != gen_greedy).sum().item()}/{idx_b.numel()} positions!")
                    per_lvl = [
                        f"L{li}={(idx_b[:, s:e] == gen_greedy[:, s:e]).float().mean().item():.4f}"
                        for li, (s, e) in enumerate(offsets)
                    ]
                    print("  per-level match: " + " ".join(per_lvl))
            pred_ids_b, pred_texts_b = _chunk_decode_tok_ids_texts(idx_b)
            res_b, fail_b = _score_texts(bench_path, pred_texts_b, timeout_s=timeout_s)
            mode_b[str(k)] = res_b
            if k in capture_ks:
                diff_report = _analyze_token_diffs(
                    probs, clean_ids_list, pred_ids_b, clean_texts, pred_texts_b, pre_tok, clean_fail_ids, fail_b
                )
                mode_b_token_diffs[str(k)] = diff_report
                if save_ids:
                    mode_b_ids[str(k)] = {"pred_ids": pred_ids_b, "failures": fail_b}
                g_score, _ = _score_texts(bench_path, _apply_guards_batch(probs, pred_texts_b), timeout_s=timeout_s)
                mat = {"raw": res_b, "guard": g_score}
                if n_trunc > 0:
                    comp_pass = sum(
                        1 for idx_p, p_obj in enumerate(probs)
                        if not pfx_truncated[idx_p] and str(p_obj.get("id", idx_p)) not in fail_b
                    )
                    trunc_pass = sum(
                        1 for idx_p, p_obj in enumerate(probs)
                        if pfx_truncated[idx_p] and str(p_obj.get("id", idx_p)) not in fail_b
                    )
                    mat["by_prompt_len"] = {
                        "complete_passed": comp_pass,
                        "complete_total": len(probs) - n_trunc,
                        "truncated_passed": trunc_pass,
                        "truncated_total": n_trunc,
                    }
                if refiner is not None:
                    ref_texts_b = _chunk_decode_refiner(idx_b)
                    r_score, _ = _score_texts(bench_path, ref_texts_b, timeout_s=timeout_s)
                    rg_score, _ = _score_texts(bench_path, _apply_guards_batch(probs, ref_texts_b), timeout_s=timeout_s)
                    mat["refiner"] = r_score
                    mat["refiner_guard"] = rg_score
                mode_b_eval_matrix[str(k)] = mat

            print(f"{k:3d} | {res_a['syntax_ok']:2d}/{res_a['total']:<5d} {res_a['passed']:2d}/{res_a['total']:<4d} | {res_b['syntax_ok']:2d}/{res_b['total']:<5d} {res_b['passed']:2d}/{res_b['total']:<4d}")

        for ck in sorted(capture_ks):
            mat = mode_b_eval_matrix.get(str(ck))
            if mat:
                print(f"\n=== Mode B(k={ck}) 4-way Eval Matrix ===")
                for mname in ("raw", "guard", "refiner", "refiner_guard"):
                    if mname in mat:
                        sc = mat[mname]
                        print(f"  {mname:14s}: syntax={sc['syntax_ok']:2d}/{sc['total']} passed={sc['passed']:2d}/{sc['total']} (pass@1={sc['pass_at_1']:.4f})")
                if "by_prompt_len" in mat:
                    bp = mat["by_prompt_len"]
                    print(f"  prompt split  : complete={bp['complete_passed']}/{bp['complete_total']} | truncated={bp['truncated_passed']}/{bp['truncated_total']}")
            rep = mode_b_token_diffs.get(str(ck))
            if not rep:
                continue
            print(f"\n=== Token Diff Breakdown vs all_clean: Mode B(k={ck}) ===")
            print(f"  all 20 probs:    {rep['totals_all_20']}")
            print(f"  regressed only:  {rep['totals_regressed_only']}")
            for it in rep["items"]:
                if it["clean_passed"] and not it["pred_passed"]:
                    sample_str = ", ".join(
                        f"{d['cat']}({d['clean']!r}->{d['pred']!r})" for d in it["diffs_sample"][:8]
                    )
                    print(f"  REGRESSED {it['id']} ({it['n_diff_tokens']} diffs) | {it['pred_reason']} | {sample_str}")

    return {
        "all_clean": clean_score,
        "all_clean_refiner": clean_ref_score,
        "b0_exact_match_generate": exact_match_b0,
        "mode_a_single_level": mode_a,
        "mode_b_rollout_from_k": mode_b,
        "mode_b_eval_matrix": mode_b_eval_matrix,
        "mode_b_token_diffs": mode_b_token_diffs,
        **({"ids": {"clean_ids": clean_ids_list, "clean_failures": clean_failures, "mode_b": mode_b_ids,
                    "probs": [{"id": p.get("id"), "prompt": p["prompt"], "entry_point": p.get("entry_point")} for p in probs]}}
           if save_ids else {}),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-config", default=None, help="Eval/model YAML for base generator")
    ap.add_argument("--base-tok-ckpt", default=None, help="Stage 1 tokenizer_best.pt (NOT polished)")
    ap.add_argument("--base-gen-ckpt", default=None, help="Stage 2 generator_base/generator.pt")
    ap.add_argument("--base-level0-unigram", default=None, help="Optional level0_unigram.pt for unconditional base sampling")
    ap.add_argument("--base-samples", type=int, default=5)
    ap.add_argument("--base-temp", type=float, default=0.4)
    ap.add_argument("--sft-config", default=None, help="Eval/model YAML for SFT generator")
    ap.add_argument("--sft-tok-ckpt", default=None, help="Stage 1.5 tokenizer_polished.pt")
    ap.add_argument("--sft-gen-ckpt", default=None, help="Stage 3 generator_think_sft/generator.pt")
    ap.add_argument("--refiner-ckpt", default=None, help="Optional Prompt-Copy CausalTokenRefiner checkpoint")
    ap.add_argument("--refiner-conf-threshold", type=float, default=0.0, help="Optional confidence gate for refiner")
    ap.add_argument("--batch-size", type=int, default=16, help="Chunk batch size to prevent OOM on humaneval_th (n=164)")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--benchmark-jsonl", default="eval_data/thai_code_pass1.jsonl")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--timeout", type=float, default=3.0)
    ap.add_argument("--ks", default=None, help="Comma-separated k values to run (default: all levels)")
    ap.add_argument("--save-ids", action="store_true", help="Store clean/pred BPE ids of the captured B(k) for offline analysis")
    ap.add_argument("--prefix-head", default=None, help="prompt_head_best.pt from train_prompt_decoder.py: decode with the prompt-conditioned head (v4)")
    ap.add_argument("--script-guard", action="store_true",
                    help="v4.1: mask Thai BPE tokens outside strings/comments of Python windows (not with --refiner-ckpt)")
    ap.add_argument("--strip-docstring", action="store_true", help="Remove the entry function's docstring from the target")
    args = ap.parse_args()
    if args.script_guard and args.refiner_ckpt:
        # the refiner path picks tokens without the guard: its numbers would be labelled guarded but are not
        ap.error("--script-guard is not supported with --refiner-ckpt")

    set_seed(args.seed)
    device = get_device(args.device)
    report: dict = {"device": str(device), "prefix_head": args.prefix_head, "script_guard": args.script_guard}

    if args.base_config and args.base_tok_ckpt and args.base_gen_ckpt:
        report["base_unconditional"] = run_base_unconditional(
            args.base_config, args.base_tok_ckpt, args.base_gen_ckpt, args.data_dir,
            level0_unigram=args.base_level0_unigram,
            num_samples=args.base_samples, temperature=args.base_temp, device=device,
        )

    if args.sft_config and args.sft_tok_ckpt and args.sft_gen_ckpt:
        report["sft_level_ab"] = run_sft_level_ab(
            args.sft_config, args.sft_tok_ckpt, args.sft_gen_ckpt, args.data_dir, args.benchmark_jsonl,
            device=device, timeout_s=args.timeout,
            refiner_ckpt=args.refiner_ckpt, refiner_conf_threshold=args.refiner_conf_threshold,
            batch_size=args.batch_size,
            ks=[int(x) for x in args.ks.split(",")] if args.ks else None,
            save_ids=args.save_ids, strip_docstring=args.strip_docstring,
            prefix_head_ckpt=args.prefix_head, script_guard=args.script_guard,
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved diagnostic report -> {out_p}")


if __name__ == "__main__":
    main()
