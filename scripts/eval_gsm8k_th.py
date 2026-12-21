"""Evaluate Thai math & reasoning accuracy (GSM8K-TH, strictly eval-only).

Supports:
  1) Exporting a compact eval-only JSONL from `VISAI-AI/gsm8k-thai` (`--export-out`)
  2) Scoring generated samples JSONL (from `generate.py` or `scripts/generate_two_stage.py`)
     for exact final numeric match, `<|think|>` compliance, and Thai reasoning ratio.

Examples:
  python scripts/eval_gsm8k_th.py --export-out eval_data/gsm8k_th_50.jsonl --max-items 50
  python scripts/eval_gsm8k_th.py \
      --problems-jsonl eval_data/gsm8k_th_50.jsonl \
      --samples-jsonl outputs/gsm8k_samples.jsonl \
      --out-json outputs/gsm8k_eval.json
"""

from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import re
from pathlib import Path

from scripts.eval_thai_code import _extract_answer, _extract_thought, thai_alpha_ratio

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_BOXED_RE = re.compile(r"\\boxed\{\s*([^}]+)\s*\}")
_HASH_ANS_RE = re.compile(r"####\s*[*_`~$\s]*(-?\d[\d,]*(?:\.\d+)?)")
_THAI_ANS_RE = re.compile(r"(?<!ตรวจ)(?<!ตรวจคำ)(?:คำตอบ(?:คือ)?|ตอบ(?:ว่า)?)\s*[:=]?\s*[*_`~$\s]*(-?\d[\d,]*(?:\.\d+)?)")
_THINK_SPAN_RE = re.compile(r"(?:<\|think\|>.*?<\|/think\|>|<think>.*?</think>)", re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"(?:<\|think\|>|<think>).*$", re.DOTALL)


def normalize_number(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = str(raw).strip().replace(",", "").replace("$", "").strip()
    m = _NUM_RE.search(s)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def extract_final_number(text: str) -> float | None:
    """Extract final numeric answer from the answer span only (never from <|think|>)."""
    if not text:
        return None
    ans = _extract_answer(text)
    # If the output had no <|answer|> tag and only contained a <think> span, strip it first.
    ans = _THINK_SPAN_RE.sub("", ans)
    ans = _UNCLOSED_THINK_RE.sub("", ans).strip()
    if not ans:
        return None
    for pat in (_HASH_ANS_RE, _BOXED_RE, _THAI_ANS_RE):
        matches = pat.findall(ans)
        if matches:
            val = normalize_number(matches[-1])
            if val is not None:
                return val
    nums = _NUM_RE.findall(ans)
    if nums:
        return normalize_number(nums[-1])
    return None


def numbers_match(pred: float | None, gold: float | None, tol: float = 1e-4) -> bool:
    if pred is None or gold is None:
        return False
    return abs(pred - gold) <= tol


def export_gsm8k_th(out_path: Path, *, hf_dataset: str = "VISAI-AI/gsm8k-thai", split: str = "test", max_items: int = 50):
    from datasets import get_dataset_split_names, load_dataset

    splits = get_dataset_split_names(hf_dataset)
    chosen = split if split in splits else ("test" if "test" in splits else splits[0])
    ds = load_dataset(hf_dataset, split=chosen, streaming=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(ds):
            q = str(
                row.get("translated_question")
                or row.get("question_th")
                or row.get("question")
                or row.get("prompt")
                or ""
            ).strip()
            a_raw = str(
                row.get("translated_answer")
                or row.get("answer_th")
                or row.get("answer")
                or row.get("final_answer")
                or ""
            ).strip()
            gold = extract_final_number(a_raw)
            if not q or gold is None:
                continue
            f.write(json.dumps({
                "id": f"gsm8k_th_{idx}",
                "prompt": q,
                "gold_answer": gold,
                "reference": a_raw,
            }, ensure_ascii=False) + "\n")
            n += 1
            if max_items > 0 and n >= max_items:
                break
    print(f"exported {n} GSM8K-TH eval items from {hf_dataset} ({chosen}) -> {out_path}")


def score_samples(problems_path: Path, samples_path: Path, min_thai_ratio: float = 0.6) -> dict:
    problems = [json.loads(ln) for ln in problems_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    samples = [json.loads(ln) for ln in samples_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_idx = {}
    for pos, s in enumerate(samples):
        idx = int(s.get("dataset_index", pos))
        by_idx[idx] = s

    correct = extracted = think_ok = thai_pass = missing = 0
    thai_ratios = []
    details = []
    for idx, prob in enumerate(problems):
        s = by_idx.get(idx)
        if s is None:
            missing += 1
            details.append({"id": prob.get("id"), "ok": False, "reason": "missing"})
            continue
        out_txt = str(s.get("output") or s.get("text") or "")
        has_think, thought = _extract_thought(out_txt)
        if has_think:
            think_ok += 1
            tr = thai_alpha_ratio(thought)
            thai_ratios.append(tr)
            if tr >= min_thai_ratio:
                thai_pass += 1
        pred = extract_final_number(out_txt)
        gold = normalize_number(prob.get("gold_answer"))
        if pred is not None:
            extracted += 1
        ok = numbers_match(pred, gold)
        if ok:
            correct += 1
        details.append({"id": prob.get("id"), "pred": pred, "gold": gold, "ok": ok, "has_think": has_think})

    total = len(problems)
    return {
        "benchmark_file": str(problems_path),
        "samples_file": str(samples_path),
        "total": total,
        "missing": missing,
        "extracted": extracted,
        "correct": correct,
        "accuracy": round(correct / max(total, 1), 4),
        "think_tag_rate": round(think_ok / max(total, 1), 4),
        "avg_thai_thought_ratio": round(sum(thai_ratios) / len(thai_ratios), 4) if thai_ratios else None,
        "thai_thought_pass_rate": round(thai_pass / max(total, 1), 4),
        "details_preview": details[:10],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-out", default=None, help="Export eval-only GSM8K-TH JSONL from HuggingFace")
    ap.add_argument("--hf-dataset", default="VISAI-AI/gsm8k-thai")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-items", type=int, default=50)
    ap.add_argument("--problems-jsonl", default=None)
    ap.add_argument("--samples-jsonl", default=None)
    ap.add_argument("--min-thai-thought-ratio", type=float, default=0.6)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    if args.export_out:
        export_gsm8k_th(Path(args.export_out), hf_dataset=args.hf_dataset, split=args.split, max_items=args.max_items)
        if not (args.problems_jsonl and args.samples_jsonl):
            return

    if not (args.problems_jsonl and args.samples_jsonl):
        raise ValueError("Provide --export-out or both --problems-jsonl and --samples-jsonl")

    rep = score_samples(Path(args.problems_jsonl), Path(args.samples_jsonl), min_thai_ratio=args.min_thai_thought_ratio)
    txt = json.dumps(rep, ensure_ascii=False, indent=2)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
