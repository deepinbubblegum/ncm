"""Validate custom SFT & RL dataset JSONLs before training NCM (`med512_v3` / `2-Stage`).

Checks:
  1) JSONL parse validity & Unicode NFC hygiene (detects decomposed `ํ+า` Thai vowels)
  2) Thai reasoning ratio (`thai_alpha_ratio` inside `think`)
  3) Code verification (`ast.parse` + expected `def` + isolated subprocess `assert` run)
  4) Token length budget against `prefix_len` / `target_len` (when `--tokenizer-dir` is given)
  5) Zero-leakage check: `sft ∩ rl == ∅` and `(sft ∪ rl) ∩ exclude == ∅`
     by normalized prompt hash and Python `def <name>` / `entry_point`.
  6) `--compare-bpe REF_DIR NEW_DIR` (BPE change, e.g. v3 -> v4 with LATTE): every text must round-trip
     through the new BPE byte-for-byte, Python that parses before must still parse after, and Thai / code
     chars-per-token are reported for both BPEs. Texts: the locked gate windows + any --sft-jsonl answers.

Example:
  python scripts/validate_dataset_pack.py \
      --sft-jsonl dist/sft_thai_think_code.jsonl \
      --rl-jsonl dist/rl_grpo_verifiable.jsonl \
      --exclude eval_data/thai_code_pass1.jsonl eval_data/humaneval_th/humaneval_th.jsonl \
      --tokenizer-dir data/thai_en_code_mix_32k_v3 \
      --verify-code --prefix-len 256 --target-len 512 --strict
"""

from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import ast
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from scripts.eval_thai_code import (
    _extract_python_candidates,
    _load_bpe_from_dir,
    extract_expected_func_name,
    run_partial_asserts,
    thai_alpha_ratio,
)
from scripts.prepare_sft_data import _extract_fields

_DEF_RE = re.compile(r"\bdef\s+([A-Za-z_]\w*)\s*\(")


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s or "")).strip().lower()


def _prompt_hash(s: str) -> str:
    return hashlib.sha1(_norm_text(s).encode("utf-8")).hexdigest()[:16]


def _extract_names(rec: dict) -> set[str]:
    names: set[str] = set()
    if rec.get("entry_point"):
        names.add(str(rec["entry_point"]).strip())
    for k in ("prompt", "answer", "reference", "canonical_solution", "output", "response", "solution"):
        for m in _DEF_RE.finditer(str(rec.get(k) or "")):
            names.add(m.group(1))
    fn = extract_expected_func_name(str(rec.get("tests") or ""))
    if fn:
        names.add(fn)
    return names


def _percentile(vals: list[int], q: float) -> int | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return int(s[idx])


def _load_jsonl(path: Path) -> tuple[list[dict], int]:
    rows: list[dict] = []
    bad = 0
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                bad += 1
        except json.JSONDecodeError:
            bad += 1
    return rows, bad


def validate_pack(
    *,
    sft_path: Path | None = None,
    rl_path: Path | None = None,
    exclude_paths: list[Path] | None = None,
    tokenizer_dir: Path | None = None,
    vocab_size: int = 32768,
    prefix_len: int = 256,
    target_len: int = 512,
    min_thai_ratio: float = 0.6,
    verify_code: bool = False,
    max_verify: int = 0,
    timeout_s: float = 2.0,
) -> dict:
    tok = None
    if tokenizer_dir is not None and tokenizer_dir.is_dir():
        meta_p = tokenizer_dir / "meta.json"
        if meta_p.is_file():
            vs = int(json.loads(meta_p.read_text(encoding="utf-8")).get("vocab_size", vocab_size))
        else:
            vs = vocab_size
        tok = _load_bpe_from_dir(tokenizer_dir, vs)

    excl_hashes: set[str] = set()
    excl_names: set[str] = set()
    for ep in (exclude_paths or []):
        if not ep.is_file():
            continue
        erows, _ = _load_jsonl(ep)
        for r in erows:
            if r.get("prompt"):
                excl_hashes.add(_prompt_hash(str(r["prompt"])))
            excl_names.update(_extract_names(r))

    def inspect_split(name: str, path: Path) -> tuple[dict, set[str], set[str]]:
        rows, bad_json = _load_jsonl(path)
        n_non_nfc = 0
        n_decomp_sara_am = 0
        thai_ratios: list[float] = []
        n_think = 0
        n_thai_pass = 0
        n_with_tests = 0
        n_verified = 0
        n_verify_pass = 0
        verify_fails: list[dict] = []
        domains: Counter[str] = Counter()
        p_lens, t_lens, a_lens, pt_lens = [], [], [], []
        hashes: set[str] = set()
        names: set[str] = set()

        for i, r in enumerate(rows):
            ext_p, ext_t, ext_a = _extract_fields(r)
            prompt = ext_p
            think = ext_t
            answer = ext_a or str(r.get("reference") or "")
            tests = str(r.get("tests") or "")
            blob = "\n".join((prompt, think, answer))
            if blob != unicodedata.normalize("NFC", blob):
                n_non_nfc += 1
            if "\u0e4d\u0e32" in blob:
                n_decomp_sara_am += 1
            domains[str(r.get("domain") or "unspecified")] += 1
            if prompt:
                hashes.add(_prompt_hash(prompt))
            names.update(_extract_names(r))

            if think:
                n_think += 1
                tr = thai_alpha_ratio(think)
                thai_ratios.append(tr)
                if tr >= min_thai_ratio:
                    n_thai_pass += 1

            if tok is not None:
                pl = len(tok.encode(prompt)) if prompt else 0
                tl = len(tok.encode(think)) if think else 0
                al = len(tok.encode(answer)) if answer else 0
                p_lens.append(pl)
                if think:
                    t_lens.append(tl)
                    pt_lens.append(pl + tl)
                if answer:
                    a_lens.append(al)

            if tests:
                n_with_tests += 1
                if verify_code and answer and (max_verify <= 0 or n_verified < max_verify):
                    n_verified += 1
                    cands = _extract_python_candidates(answer)
                    code = cands[0] if cands else answer
                    try:
                        ast.parse(code)
                        p_cnt, t_cnt, reason = run_partial_asserts(code, tests, timeout_s=timeout_s)
                        if t_cnt > 0 and p_cnt == t_cnt:
                            n_verify_pass += 1
                        else:
                            verify_fails.append({"id": r.get("id", f"{name}_{i}"), "reason": reason})
                    except SyntaxError as e:
                        verify_fails.append({"id": r.get("id", f"{name}_{i}"), "reason": f"SyntaxError: {e.msg}"})

        tok_stats = None
        if tok is not None and rows:
            tok_stats = {
                "prefix_len_budget": prefix_len,
                "target_len_budget": target_len,
                "prompt_p50_p90_p99": [_percentile(p_lens, 0.5), _percentile(p_lens, 0.9), _percentile(p_lens, 0.99)],
                "prompt_over_budget": sum(1 for x in p_lens if x > prefix_len),
                "think_p50_p90_p99": [_percentile(t_lens, 0.5), _percentile(t_lens, 0.9), _percentile(t_lens, 0.99)] if t_lens else None,
                "prompt_plus_think_over_prefix": sum(1 for x in pt_lens if x > prefix_len - 16) if pt_lens else 0,
                "answer_p50_p90_p99": [_percentile(a_lens, 0.5), _percentile(a_lens, 0.9), _percentile(a_lens, 0.99)] if a_lens else None,
                "answer_over_target": sum(1 for x in a_lens if x > target_len - 8) if a_lens else 0,
            }

        summary = {
            "path": str(path),
            "rows": len(rows),
            "bad_json_lines": bad_json,
            "non_nfc_rows": n_non_nfc,
            "decomposed_sara_am_rows": n_decomp_sara_am,
            "unique_prompts": len(hashes),
            "unique_func_names": len(names),
            "domains": dict(domains),
            "rows_with_think": n_think,
            "avg_thai_think_ratio": round(sum(thai_ratios) / len(thai_ratios), 4) if thai_ratios else None,
            "thai_think_pass_rate": round(n_thai_pass / max(n_think, 1), 4) if n_think else None,
            "rows_with_tests": n_with_tests,
            "code_verified": n_verified,
            "code_verify_passed": n_verify_pass,
            "code_verify_failures": verify_fails[:10],
            "token_stats": tok_stats,
        }
        return summary, hashes, names

    report: dict = {"splits": {}, "leakage": {}}
    split_hashes: dict[str, set[str]] = {}
    split_names: dict[str, set[str]] = {}

    if sft_path is not None:
        rep, h, nm = inspect_split("sft", sft_path)
        report["splits"]["sft"] = rep
        split_hashes["sft"], split_names["sft"] = h, nm
    if rl_path is not None:
        rep, h, nm = inspect_split("rl", rl_path)
        report["splits"]["rl"] = rep
        split_hashes["rl"], split_names["rl"] = h, nm

    if "sft" in split_hashes and "rl" in split_hashes:
        report["leakage"]["sft_x_rl_prompts"] = len(split_hashes["sft"] & split_hashes["rl"])
        report["leakage"]["sft_x_rl_funcs"] = sorted(split_names["sft"] & split_names["rl"])[:25]
        report["leakage"]["sft_x_rl_funcs_count"] = len(split_names["sft"] & split_names["rl"])

    for sname in split_hashes:
        report["leakage"][f"{sname}_x_eval_prompts"] = len(split_hashes[sname] & excl_hashes)
        overlap_fn = sorted(split_names[sname] & excl_names)
        report["leakage"][f"{sname}_x_eval_funcs_count"] = len(overlap_fn)
        report["leakage"][f"{sname}_x_eval_funcs"] = overlap_fn[:25]

    return report


DEFAULT_COMPARE_TEXTS = ["eval_data/thai_lang_gate.jsonl", "eval_data/code_lang_gate.jsonl",
                         "eval_data/code_th_lang_gate.jsonl", "eval_data/humaneval_th/humaneval_th.jsonl"]
_THAI_CH = re.compile(r"[\u0E00-\u0E7F]")


def compare_bpe(ref_dir: Path, new_dir: Path, text_files: list[Path], vocab_size: int) -> dict:
    """Round-trip, Python-syntax and chars/token check of a new BPE against a reference BPE."""
    ref, new = _load_bpe_from_dir(ref_dir, vocab_size), _load_bpe_from_dir(new_dir, vocab_size)
    out = {"ref_dir": str(ref_dir), "new_dir": str(new_dir),
           "new_word_segmenter": getattr(new, "word_segmenter", None), "files": {}}
    bad_roundtrip = bad_syntax = 0
    for f in text_files:
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").split("\n") if l.strip()]
        # gate windows carry "text"; humaneval-style rows are complete programs (prompt + solution + tests)
        texts = [r["text"] if "text" in r else r["prompt"] + r["canonical_solution"] + "\n" + r.get("test", "")
                 for r in rows]
        st = {"texts": len(texts), "roundtrip_fail": 0, "py_parsed": 0, "py_broken_after": 0,
              "thai": [0, 0, 0], "other": [0, 0, 0]}  # [chars, ref tokens, new tokens] by text majority script
        for t in texts:
            r_ids, n_ids = ref.encode(t), new.encode(t)
            dec = new.decode(n_ids)
            if dec != t:
                st["roundtrip_fail"] += 1
            try:  # only texts that are valid Python before (complete programs) are checked
                ast.parse(t)
            except (SyntaxError, ValueError):
                pass
            else:
                st["py_parsed"] += 1
                try:
                    ast.parse(dec)
                except (SyntaxError, ValueError):
                    st["py_broken_after"] += 1
            letters = [c for c in t if c.isalpha()]
            key = "thai" if letters and sum(bool(_THAI_CH.match(c)) for c in letters) / len(letters) >= 0.5 else "other"
            st[key][0] += len(t); st[key][1] += len(r_ids); st[key][2] += len(n_ids)
        for key in ("thai", "other"):
            c, a, b = st.pop(key)
            st[f"{key}_chars_per_token_ref"] = round(c / a, 3) if a else None
            st[f"{key}_chars_per_token_new"] = round(c / b, 3) if b else None
        bad_roundtrip += st["roundtrip_fail"]; bad_syntax += st["py_broken_after"]
        out["files"][str(f)] = st
    out["roundtrip_fail"], out["py_broken_after"] = bad_roundtrip, bad_syntax
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-jsonl", default=None)
    ap.add_argument("--rl-jsonl", default=None)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--tokenizer-dir", default=None)
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--prefix-len", type=int, default=256)
    ap.add_argument("--target-len", type=int, default=512)
    ap.add_argument("--min-thai-ratio", type=float, default=0.6)
    ap.add_argument("--verify-code", action="store_true")
    ap.add_argument("--max-verify", type=int, default=0, help="0 = verify all rows with tests")
    ap.add_argument("--timeout-s", type=float, default=2.0)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any leakage, bad JSON, or failed code test exists")
    ap.add_argument("--compare-bpe", nargs=2, metavar=("REF_DIR", "NEW_DIR"), default=None,
                    help="check a new BPE against a reference BPE (round-trip, Python syntax, chars/token)")
    ap.add_argument("--compare-texts", nargs="*", default=DEFAULT_COMPARE_TEXTS)
    args = ap.parse_args()

    if args.compare_bpe:
        crep = compare_bpe(Path(args.compare_bpe[0]), Path(args.compare_bpe[1]),
                           [Path(p) for p in args.compare_texts], args.vocab_size)
        print(json.dumps(crep, ensure_ascii=False, indent=2))
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(crep, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.strict and (crep["roundtrip_fail"] or crep["py_broken_after"]):
            print(f"STRICT CHECK FAILED: roundtrip_fail={crep['roundtrip_fail']} "
                  f"py_broken_after={crep['py_broken_after']}", file=sys.stderr)
            raise SystemExit(1)
        if not args.sft_jsonl and not args.rl_jsonl:
            return

    if not args.sft_jsonl and not args.rl_jsonl:
        raise ValueError("Provide --sft-jsonl and/or --rl-jsonl")

    rep = validate_pack(
        sft_path=Path(args.sft_jsonl) if args.sft_jsonl else None,
        rl_path=Path(args.rl_jsonl) if args.rl_jsonl else None,
        exclude_paths=[Path(p) for p in args.exclude],
        tokenizer_dir=Path(args.tokenizer_dir) if args.tokenizer_dir else None,
        vocab_size=args.vocab_size,
        prefix_len=args.prefix_len,
        target_len=args.target_len,
        min_thai_ratio=args.min_thai_ratio,
        verify_code=args.verify_code,
        max_verify=args.max_verify,
        timeout_s=args.timeout_s,
    )
    txt = json.dumps(rep, ensure_ascii=False, indent=2)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt, encoding="utf-8")
    print(txt)

    if args.strict:
        failed = []
        for sname, sp in rep["splits"].items():
            if sp["bad_json_lines"] > 0:
                failed.append(f"{sname}: bad_json_lines={sp['bad_json_lines']}")
            if sp["code_verified"] > sp["code_verify_passed"]:
                failed.append(f"{sname}: code_verify={sp['code_verify_passed']}/{sp['code_verified']}")
        for k, v in rep["leakage"].items():
            if (k.endswith("_prompts") or k.endswith("_count")) and int(v) > 0:
                failed.append(f"leakage {k}={v}")
        if failed:
            print("STRICT CHECK FAILED:", "; ".join(failed), file=sys.stderr)
            raise SystemExit(1)


if __name__ == "__main__":
    main()
