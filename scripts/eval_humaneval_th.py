"""Evaluate or export the official Thai HumanEval benchmark (`iapp/openai_humaneval-th`, 164 problems).

Modes:
1) --export-dir eval_data/humaneval_th
   Downloads split='test' and saves test_prompts.pickle, test_refs.pickle, and humaneval_th.jsonl
   (strictly for evaluation — do NOT mix into training data).
2) --samples-jsonl outputs/humaneval_th_samples.jsonl
   Scores generated samples against each problem's official `check(candidate)` tests in an isolated subprocess.
3) --verify-refs
   Runs canonical solutions against official tests to confirm the harness works end-to-end.
"""

from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import pickle
from pathlib import Path

from scripts.eval_thai_code import _extract_answer, _extract_python_candidates, _run_python_asserts


def export_humaneval_th(out_dir: Path, dataset_id: str = "iapp/openai_humaneval-th", split: str = "test"):
    from datasets import load_dataset
    ds = load_dataset(dataset_id, split=split)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts, refs = [], []
    rows_out = []
    for row in ds:
        prompt = str(row["prompt"])
        canon = str(row["canonical_solution"])
        test_code = str(row["test"])
        entry = str(row["entry_point"])
        prompts.append(prompt)
        refs.append(prompt + canon)
        rows_out.append({
            "id": str(row["task_id"]),
            "prompt": prompt,
            "canonical_solution": canon,
            "test": test_code,
            "entry_point": entry,
        })
    (out_dir / "test_prompts.pickle").write_bytes(pickle.dumps(prompts))
    (out_dir / "test_refs.pickle").write_bytes(pickle.dumps(refs))
    (out_dir / "humaneval_th.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows_out),
        encoding="utf-8",
    )
    print(f"exported {len(rows_out)} HumanEval-TH problems -> {out_dir}")
    return out_dir / "humaneval_th.jsonl"


def score_humaneval_th(bench_jsonl: Path, samples_jsonl: Path | None, *, verify_refs: bool = False, timeout_s: float = 3.0):
    problems = [json.loads(ln) for ln in bench_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_idx = {}
    if not verify_refs:
        if samples_jsonl is None:
            raise ValueError("Provide --samples-jsonl or --verify-refs")
        for i, ln in enumerate(samples_jsonl.read_text(encoding="utf-8").splitlines()):
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            idx = int(obj.get("dataset_index", i))
            if idx not in by_idx:
                by_idx[idx] = str(obj.get("output", ""))

    passed = 0
    failures = []
    for i, prob in enumerate(problems):
        entry = prob["entry_point"]
        if verify_refs:
            full_code = prob["prompt"] + prob["canonical_solution"]
        else:
            raw = by_idx.get(i)
            if raw is None:
                failures.append({"id": prob["id"], "reason": "missing_sample"})
                continue
            ans = _extract_answer(raw)
            cands = _extract_python_candidates(ans)
            snippet = cands[0] if cands else ans
            full_code = snippet if f"def {entry}" in snippet else (prob["prompt"] + snippet)
        harness = f"{prob['test']}\ncheck({entry})\n"
        ok, reason = _run_python_asserts(full_code, harness, timeout_s=timeout_s)
        if ok:
            passed += 1
        else:
            failures.append({"id": prob["id"], "reason": reason})

    return {
        "benchmark": str(bench_jsonl),
        "mode": "canonical_refs" if verify_refs else "samples",
        "total": len(problems),
        "passed": passed,
        "pass_at_1": round(passed / max(len(problems), 1), 4),
        "failures": failures[:10],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", default="eval_data/humaneval_th")
    ap.add_argument("--dataset-id", default="iapp/openai_humaneval-th")
    ap.add_argument("--samples-jsonl", default=None)
    ap.add_argument("--verify-refs", action="store_true")
    ap.add_argument("--timeout", type=float, default=3.0)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    bench_path = Path(args.export_dir) / "humaneval_th.jsonl"
    if not bench_path.is_file():
        bench_path = export_humaneval_th(Path(args.export_dir), dataset_id=args.dataset_id)

    if args.samples_jsonl or args.verify_refs:
        res = score_humaneval_th(
            bench_path,
            Path(args.samples_jsonl) if args.samples_jsonl else None,
            verify_refs=bool(args.verify_refs),
            timeout_s=float(args.timeout),
        )
        out = json.dumps(res, ensure_ascii=False, indent=2)
        print(out)
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(out, encoding="utf-8")


if __name__ == "__main__":
    main()
