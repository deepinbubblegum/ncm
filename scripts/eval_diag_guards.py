"""CPU-only check: measure how much repair_python_identifiers recovers on saved B(10)/B(11) texts."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import ast
import json
import re
import tempfile
from pathlib import Path

from scripts.eval_thai_code import _extract_answer, _extract_python_candidates, evaluate_pass1
from utils.code_guards import repair_python_identifiers

_ENTRY_PATTERNS = (
    re.compile(r"ฟังก์ชัน\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("),
    re.compile(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("),
)
_DEF_LINE_RE = re.compile(r"^(\s*def\s+)([^\s(:]+)(\s*\()", flags=re.MULTILINE)


def _extract_entry_point(problem: dict) -> str | None:
    ep = problem.get("entry_point")
    if ep:
        return str(ep)
    prompt = str(problem.get("prompt", ""))
    for pat in _ENTRY_PATTERNS:
        m = pat.search(prompt)
        if m:
            return m.group(1)
    return None


def _repair_def_header_before_ast(code: str, entry_point: str | None) -> tuple[str, list[str]]:
    if not entry_point or not code.strip():
        return code, []
    try:
        ast.parse(code)
        return code, []
    except SyntaxError:
        pass
    m = _DEF_LINE_RE.search(code)
    if not m or m.group(2) == entry_point:
        return code, []
    patched = code[: m.start(2)] + entry_point + code[m.end(2) :]
    try:
        ast.parse(patched)
        return patched, [f"regex_rename_def:{m.group(2)}->{entry_point}"]
    except SyntaxError:
        return code, []


def _score(bench_path: Path, outputs: list[str], timeout_s: float = 3.0) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        for i, txt in enumerate(outputs):
            tf.write(json.dumps({"dataset_index": i, "output": txt}, ensure_ascii=False) + "\n")
        tmp_path = Path(tf.name)
    try:
        return evaluate_pass1(bench_path, tmp_path, timeout_s=timeout_s)
    finally:
        tmp_path.unlink(missing_ok=True)


def _apply_guard(raw_text: str, prompt: str, entry_point: str | None) -> tuple[str, list[str]]:
    ans = _extract_answer(raw_text)
    cands = _extract_python_candidates(ans)
    if not cands:
        return raw_text, []
    code = cands[0]
    code, pre_fixes = _repair_def_header_before_ast(code, entry_point)
    repaired, ast_fixes = repair_python_identifiers(code, prompt=prompt, entry_point=entry_point)
    fixes = pre_fixes + ast_fixes
    if not fixes:
        return raw_text, []
    return f"<|answer|>\n```python\n{repaired}\n```\n<|/answer|>", fixes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag-json", required=True, help="Path to diag_generator_levels.json")
    ap.add_argument("--benchmark-jsonl", default="eval_data/thai_code_pass1.jsonl")
    ap.add_argument("--timeout", type=float, default=3.0)
    args = ap.parse_args()

    diag = json.loads(Path(args.diag_json).read_text(encoding="utf-8"))
    bench_path = Path(args.benchmark_jsonl)
    probs = {
        str(obj.get("id", i)): obj
        for i, obj in enumerate(
            json.loads(ln) for ln in bench_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        )
    }
    diffs = diag.get("sft_level_ab", {}).get("mode_b_token_diffs", {})
    if not diffs:
        raise RuntimeError("No mode_b_token_diffs found in diag json; re-run updated diag_generator_levels.py first.")

    n_ep = sum(1 for p in probs.values() if _extract_entry_point(p))
    print(f"extracted entry_point for {n_ep}/{len(probs)} benchmark problems")
    for k in sorted(diffs.keys(), key=int):
        items = diffs[k]["items"]
        raw_texts = [it["pred_text"] for it in items]
        guarded_texts = []
        applied = []
        for it in items:
            p = probs.get(str(it["id"]), {})
            g_txt, fixes = _apply_guard(
                it["pred_text"],
                prompt=str(p.get("prompt", "")),
                entry_point=_extract_entry_point(p),
            )
            guarded_texts.append(g_txt)
            if fixes:
                applied.append((it["id"], fixes))

        r_raw = _score(bench_path, raw_texts, timeout_s=args.timeout)
        r_grd = _score(bench_path, guarded_texts, timeout_s=args.timeout)
        print(f"=== Mode B(k={k}) ===")
        print(f"  raw:     syntax={r_raw['syntax_ok']}/{r_raw['total']} passed={r_raw['passed']}/{r_raw['total']} (pass@1={r_raw['pass_at_1']:.4f})")
        print(f"  guarded: syntax={r_grd['syntax_ok']}/{r_grd['total']} passed={r_grd['passed']}/{r_grd['total']} (pass@1={r_grd['pass_at_1']:.4f})")
        print(f"  fixes applied on {len(applied)} problem(s):")
        for pid, fixes in applied:
            print(f"    {pid}: {fixes}")


if __name__ == "__main__":
    main()
