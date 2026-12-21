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
from utils.code_guards import repair_python_identifiers, rerank_code_candidates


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


def score_humaneval_th(
    bench_jsonl: Path,
    samples_jsonl: Path | None,
    *,
    verify_refs: bool = False,
    timeout_s: float = 3.0,
    use_code_guards: bool = False,
    rerank_prompt_doctests: bool = False,
):
    problems = [json.loads(ln) for ln in bench_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_idx: dict[int, list[str]] = {}
    if not verify_refs:
        if samples_jsonl is None:
            raise ValueError("Provide --samples-jsonl or --verify-refs")
        for i, ln in enumerate(samples_jsonl.read_text(encoding="utf-8").splitlines()):
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            idx = int(obj.get("dataset_index", i))
            by_idx.setdefault(idx, []).append(str(obj.get("output", "")))

    passed = 0
    guarded_fixes = 0
    failures = []
    for i, prob in enumerate(problems):
        entry = prob["entry_point"]
        if verify_refs:
            full_code = prob["prompt"] + prob["canonical_solution"]
        else:
            raws = by_idx.get(i)
            if not raws:
                failures.append({"id": prob["id"], "reason": "missing_sample"})
                continue
            built_cands: list[str] = []
            for raw in raws:
                ans = _extract_answer(raw)
                cands = _extract_python_candidates(ans)
                snippet = cands[0] if cands else ans
                fc = snippet if f"def {entry}" in snippet else (prob["prompt"] + snippet)
                if use_code_guards:
                    fc, fixes = repair_python_identifiers(fc, prompt=prob["prompt"], entry_point=entry)
                    guarded_fixes += len(fixes)
                built_cands.append(fc)
            if rerank_prompt_doctests and len(built_cands) > 1:
                _, full_code, _ = rerank_code_candidates(built_cands, prompt=prob["prompt"], entry_point=entry)
            else:
                full_code = built_cands[0]
        harness = f"{prob['test']}\ncheck({entry})\n"
        ok, reason = _run_python_asserts(full_code, harness, timeout_s=timeout_s)
        if ok:
            passed += 1
        else:
            failures.append({"id": prob["id"], "reason": reason})

    mode = "canonical_refs" if verify_refs else ("rerank_prompt_doctests" if rerank_prompt_doctests else "samples")
    return {
        "benchmark": str(bench_jsonl),
        "mode": mode,
        "use_code_guards": bool(use_code_guards),
        "guarded_fixes": guarded_fixes,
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
    ap.add_argument("--use-code-guards", action="store_true", help="Apply conservative AST identifier repair before scoring")
    ap.add_argument("--rerank-prompt-doctests", action="store_true", help="Rerank multiple samples per problem using prompt >>> doctests only")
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
            use_code_guards=bool(args.use_code_guards),
            rerank_prompt_doctests=bool(args.rerank_prompt_doctests),
        )
        out = json.dumps(res, ensure_ascii=False, indent=2)
        print(out)
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(out, encoding="utf-8")


if __name__ == "__main__":
    main()
