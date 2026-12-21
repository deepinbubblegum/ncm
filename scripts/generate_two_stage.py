"""2-Stage Think-as-Prefix generation for NCM (TRUE Chain-of-Thought + parallel speed).

Unlike 1-pass generation where `<|think|>` and `<|answer|>` are predicted simultaneously
inside one 512-token block, 2-Stage generation executes:
  - Pass 1 (Think) : prefix = `<|user|>prompt<|assistant|>` -> `<|think|>...<|/think|>`
  - Pass 2 (Answer): prefix = `<|user|>prompt<|assistant|><|think|>...<|/think|>` -> `<|answer|>...<|/answer|>`

Pass 2 attends directly to the COMPLETED Thai thinking trace through full prefix attention,
giving NCM a real scratchpad while dedicating all 512 target tokens to the final answer/code.

Also supports `--mode direct` (skips Pass 1) for apples-to-apples A/B testing of
Direct vs 2-Stage Thai-Think on the exact same checkpoint, and optional `--refiner-ckpt`.

Example:
  python scripts/generate_two_stage.py \
      --checkpoint-dir outputs/r2_assembled \
      --prompts-jsonl eval_data/thai_code_pass1.jsonl \
      --mode two_stage --out outputs/two_stage_samples.jsonl
"""

from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

from scripts.prepare_sft_data import pack_think_prefix_ids
from utils.generation import Generator


def extract_think_body(text: str) -> str:
    """Extract clean reasoning body between think tags (or raw text if tags omitted)."""
    for pat in (
        re.compile(r"<\|think\|>(.*?)<\|/think\|>", re.DOTALL),
        re.compile(r"<think>(.*?)</think>", re.DOTALL),
        re.compile(r"<\|think\|>(.*)$", re.DOTALL),
        re.compile(r"<think>(.*)$", re.DOTALL),
    ):
        m = pat.search(text)
        if m:
            return m.group(1).strip()
    return text.replace("<|answer|>", "").replace("<|/answer|>", "").replace("<|/think|>", "").strip()


def extract_answer_body(text: str) -> str:
    """Extract clean answer body between answer tags (or raw text if tags omitted)."""
    for pat in (
        re.compile(r"<\|answer\|>(.*?)<\|/answer\|>", re.DOTALL),
        re.compile(r"<\|answer\|>(.*)$", re.DOTALL),
    ):
        m = pat.search(text)
        if m:
            return m.group(1).strip()
    return text.strip()


def format_combined_output(think_body: str, answer_body: str, special_tokens: dict[str, str], mode: str) -> str:
    ans_s = special_tokens.get("answer_start", "<|answer|>")
    ans_e = special_tokens.get("answer_end", "<|/answer|>")
    if mode == "direct" or not think_body:
        return f"{ans_s}\n{answer_body}\n{ans_e}"
    think_s = special_tokens.get("think_start", "<|think|>")
    think_e = special_tokens.get("think_end", "<|/think|>")
    return f"{think_s}\n{think_body}\n{think_e}\n{ans_s}\n{answer_body}\n{ans_e}"


def expand_records_for_k(records: list[dict], num_samples: int) -> list[tuple[int, int, dict]]:
    """Expand records into `(orig_idx, sample_idx, rec)` pairs for parallel pass@k sampling."""
    k = max(1, int(num_samples))
    expanded: list[tuple[int, int, dict]] = []
    for orig_idx, rec in enumerate(records):
        for sample_idx in range(k):
            expanded.append((orig_idx, sample_idx, rec))
    return expanded


def _pad_batch(rows: list[list[int]], prefix_len: int, pad_id: int, device) -> torch.Tensor:
    padded = [r[:prefix_len] + [int(pad_id)] * max(0, prefix_len - len(r)) for r in rows]
    return torch.tensor(padded, dtype=torch.long, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--model-config", default=None, help="Defaults to <checkpoint-dir>/model.yaml")
    ap.add_argument("--prompts-jsonl", required=True, help="JSONL containing `prompt` (and optional `id`)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("two_stage", "direct"), default="two_stage")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--refiner-ckpt", default=None)
    ap.add_argument("--refiner-mode", choices=("parallel", "causal"), default="parallel")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--soft-entropy-threshold", type=float, default=None)
    ap.add_argument("--num-samples", type=int, default=1, help="Number of samples per prompt for pass@k (forces hard sampling when >1)")
    ap.add_argument("--hard-sampling", action="store_true", help="Force soft_decisions=False for diverse stochastic rollouts")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    out_path = Path(args.out)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out_path}")

    ckpt_dir = Path(args.checkpoint_dir)
    cfg_path = Path(args.model_config) if args.model_config else (ckpt_dir / "model.yaml")
    cfg = OmegaConf.load(cfg_path)
    if args.refiner_ckpt:
        cfg.generation.refiner_checkpoint = str(Path(args.refiner_ckpt).resolve())
        cfg.generation.refiner_mode = args.refiner_mode
    if args.temperature is not None:
        cfg.generation.temperature = float(args.temperature)
    if args.soft_entropy_threshold is not None:
        cfg.generation.soft_entropy_threshold = float(args.soft_entropy_threshold)
    num_samples = max(1, int(args.num_samples))
    if args.hard_sampling or (num_samples > 1 and bool(cfg.generation.get("soft_decisions", False))):
        if num_samples > 1 and not args.hard_sampling:
            print(f"num_samples={num_samples} -> forcing soft_decisions=False for diverse pass@k rollouts")
        cfg.generation.soft_decisions = False

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    opts = SimpleNamespace(
        precision=args.precision,
        kv_cache=True,
        resize_matmul=False,
        compile=False,
        cuda_graphs=False,
    )
    gen = Generator(cfg, ckpt_dir, opts)
    pre_tok = gen.tokenizer.pre_tokenizer
    st = getattr(pre_tok, "special_tokens", {}) or {}
    user_tok = st.get("user_token", "")
    asst_tok = st.get("assistant_token", "")
    think_s = st.get("think_start", "<think>")
    think_e = st.get("think_end", "</think>")
    prefix_len = int(cfg.model.prefix_len)
    pad_id = int(gen.pad)

    think_open_ids = pre_tok.encode(f"\n{think_s}\n")
    think_close_ids = pre_tok.encode(f"\n{think_e}")

    records = [json.loads(ln) for ln in Path(args.prompts_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.max_samples > 0:
        records = records[: args.max_samples]

    expanded = expand_records_for_k(records, num_samples)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bs = max(1, int(args.batch_size))
    n_written = 0
    with out_path.open("w", encoding="utf-8") as fout:
        for start in range(0, len(expanded), bs):
            chunk = expanded[start : start + bs]
            batch_recs = [r for _, _, r in chunk]
            base_prompts = [f"{user_tok}{r['prompt']}{asst_tok}" if (user_tok and asst_tok) else str(r["prompt"]) for r in batch_recs]
            base_ids_list = [pre_tok.encode(p)[:prefix_len] for p in base_prompts]

            if args.mode == "two_stage":
                t0 = time.perf_counter()
                p1_tensor = _pad_batch(base_ids_list, prefix_len, pad_id, gen.device)
                toks_p1 = gen._generate(p1_tensor).tolist()
                p1_ms = (time.perf_counter() - t0) * 1000.0
                think_bodies = [extract_think_body(gen.decode(row)) for row in toks_p1]
                p2_ids_list = [
                    pack_think_prefix_ids(b_ids, think_open_ids, pre_tok.encode(tb), think_close_ids, prefix_len)
                    for b_ids, tb in zip(base_ids_list, think_bodies)
                ]
            else:
                p1_ms = 0.0
                think_bodies = ["" for _ in batch_recs]
                p2_ids_list = base_ids_list

            t1 = time.perf_counter()
            p2_tensor = _pad_batch(p2_ids_list, prefix_len, pad_id, gen.device)
            toks_p2 = gen._generate(p2_tensor).tolist()
            p2_ms = (time.perf_counter() - t1) * 1000.0
            ans_bodies = [extract_answer_body(gen.decode(row)) for row in toks_p2]

            for (orig_idx, sample_idx, rec), tb, ab, raw2 in zip(chunk, think_bodies, ans_bodies, toks_p2):
                combined = format_combined_output(tb, ab, st, args.mode)
                fout.write(json.dumps({
                    "dataset_index": orig_idx,
                    "sample_idx": sample_idx,
                    "id": rec.get("id", f"idx_{orig_idx}"),
                    "mode": args.mode,
                    "prompt": rec["prompt"],
                    "think": tb,
                    "answer": ab,
                    "output": combined,
                    "raw_ids": raw2,
                    "pass1_ms": round(p1_ms, 1),
                    "pass2_ms": round(p2_ms, 1),
                }, ensure_ascii=False) + "\n")
                n_written += 1
    print(f"wrote {n_written} {args.mode} samples ({len(records)} prompts x {num_samples}) to {out_path}")


if __name__ == "__main__":
    main()
