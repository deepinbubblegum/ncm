"""Evaluate Thai + English + Code NCM tokenizers and generated outputs.

Avoids GPT-2-only GenPPL by measuring metrics that actually matter for Thai+EN+Code:
1) VQ-VAE Reconstruction (optional):
   - Overall CE loss, perplexity, exact token accuracy, per-level codebook utilization
   - Domain-sliced accuracy (thai, english, code) + code punctuation/indent accuracy
2) Generated Samples (optional, from `generate.py --out samples.jsonl`):
   - Thai-thinking tag compliance (<|think|>...</|think|> or <think>...</think>)
   - Thai character ratio inside the thinking block
   - Python code syntax validity (ast.parse) on fenced code blocks or <|answer|> bodies
   - Repetition & diversity (distinct-2, distinct-3, repeated-4gram rate)

Examples:
  python scripts/eval_thai_code.py --tokenizer-config configs/train/thai_en_code_tiny_tokenizer.yaml \
      --tokenizer-ckpt outputs/train/thai_en_code_tiny/tokenizer/tokenizer_best.pt \
      --data-dir data/thai_en_code_mix --out-json outputs/eval/tokenizer_eval.json

  python scripts/eval_thai_code.py --samples-jsonl outputs/train/thai_think_samples.jsonl \
      --min-thai-thought-ratio 0.6 --out-json outputs/eval/samples_eval.json
"""

from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import ast
import json
import math
import pickle
import re
import subprocess
import tempfile
from collections import Counter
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
from utils.train_utils import get_device, load_bin, load_checkpoint, load_yaml, resolve_path


DEFAULT_DOMAIN_PROBES = {
    "thai": [
        "การพัฒนาโมเดลภาษาไทยที่คิดเป็นภาษาไทยเป็นหลักต้องเริ่มจากโทเคไนเซอร์ที่ไม่หั่นสระลอยและวรรณยุกต์ออกจากพยัญชนะ",
        "เมื่อระบบต้องแก้โจทย์ซับซ้อน เราควรวางแผนขั้นตอนเป็นภาษาไทยก่อนแล้วจึงตรวจสอบเงื่อนไขขอบเขตให้ครบถ้วน",
        "ปัญญาประดิษฐ์สมัยใหม่สามารถทำงานร่วมกับภาษาไทย ภาษาอังกฤษ และโค้ดโปรแกรมได้อย่างแม่นยำมากขึ้น",
    ],
    "english": [
        "Next-Concept Modeling generates text from coarse to fine by predicting discrete latent codes in parallel at every level.",
        "Careful evaluation should separate reconstruction quality, reasoning fidelity, and syntax correctness across domains.",
        "When conditioning on a long prompt, soft code expectations can preserve more semantic information than hard argmax.",
    ],
    "code": [
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
        "def fibonacci(n: int) -> list[int]:\n    if n <= 0:\n        return []\n    seq = [0, 1]\n    while len(seq) < n:\n        seq.append(seq[-1] + seq[-2])\n    return seq[:n]\n",
        "class RunningMean:\n    def __init__(self):\n        self.total = 0.0\n        self.count = 0\n\n    def update(self, value: float) -> float:\n        self.total += value\n        self.count += 1\n        return self.total / self.count\n",
    ],
}

_CODE_SYNTAX_CHARS = set("{}()[]:;.,=+-*/<>\"'\n\t ")
_THINK_PATTERNS = (
    re.compile(r"<\|think\|>(.*?)<\|/think\|>", re.DOTALL),
    re.compile(r"<think>(.*?)</think>", re.DOTALL),
)
_ANSWER_PATTERNS = (
    re.compile(r"<\|answer\|>(.*?)<\|/answer\|>", re.DOTALL),
    re.compile(r"<\|answer\|>(.*)$", re.DOTALL),
    re.compile(r"<\|/think\|>\s*(.*)$", re.DOTALL),
    re.compile(r"</think>\s*(.*)$", re.DOTALL),
)
_FENCED_PY_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def thai_alpha_ratio(text: str) -> float:
    if not text:
        return 0.0
    n_thai = sum(1 for ch in text if 0x0E00 <= ord(ch) <= 0x0E7F)
    n_alpha = sum(1 for ch in text if (0x0E00 <= ord(ch) <= 0x0E7F) or ch.isalpha())
    return n_thai / max(n_alpha, 1)


def _load_bpe_from_dir(data_dir: Path, vocab_size: int):
    meta_path = data_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    vocab = pickle.loads((data_dir / f"bpe_vocab_{vocab_size}.pickle").read_bytes())
    merges = pickle.loads((data_dir / f"bpe_merges_{vocab_size}.pickle").read_bytes())
    special_tokens = meta.get("special_tokens") or {"eos_token": "<|endoftext|>", "pad_token": "<|pad|>"}
    pattern = meta.get("pretokenize_pattern") or {
        "thai_code_v2": THAI_CODE_V2_PRETOKENIZE_PATTERN,
        "thai_code": THAI_CODE_PRETOKENIZE_PATTERN,
    }.get(meta.get("pretokenizer", "thai_code_v2"), LEGACY_GPT2_PRETOKENIZE_PATTERN)
    return BPETokenizer(vocab, merges, special_tokens=special_tokens, pretokenize_pattern=pattern)


def _is_code_syntax_token(tok: BPETokenizer, tid: int) -> bool:
    raw = tok.vocab.get(tid, b"")
    try:
        s = raw.decode("utf-8", errors="ignore")
    except Exception:
        return False
    return bool(s) and all(ch in _CODE_SYNTAX_CHARS for ch in s)


def evaluate_tokenizer(cfg_path: str, ckpt_path: str, data_dir: Path | None, probe_jsonl: Path | None, device, val_batches: int):
    root = Path(__file__).resolve().parents[1]
    cfg = load_yaml(cfg_path)
    model_cfg = cfg.model if "vector_quantizer_config" in cfg.model else cfg.tokenizer.vqvae
    model = VQVAE(**OmegaConf.to_container(model_cfg, resolve=True)).to(device).eval()
    load_checkpoint(resolve_path(root, ckpt_path), model=model, map_location=device, strict=True)

    resolved_data = data_dir or resolve_path(root, cfg.data.dir)
    ctx_len = int(model_cfg.context_length)
    vocab_size = int(model_cfg.in_vocab_size)
    results: dict = {
        "checkpoint": str(resolve_path(root, ckpt_path)),
        "context_length": ctx_len,
        "in_vocab_size": vocab_size,
        "levels": list(model.vq.levels),
    }

    # 1) Validation binary reconstruction metrics
    val_bin = resolved_data / str(cfg.data.get("val_bin", "val.bin")) if resolved_data else None
    if val_bin is not None and val_bin.is_file():
        data = load_bin(val_bin, str(cfg.data.get("dtype", "uint16")))
        bs = min(int(cfg.train.get("batch_size", 8)) if "train" in cfg else 8, 16)
        max_start = len(data) - ctx_len - 1
        if max_start > 0:
            ce_sum = 0.0
            vq_sum = 0.0
            correct = 0
            total = 0
            last_util = []
            gen = torch.Generator().manual_seed(1337)
            with torch.no_grad():
                for _ in range(int(val_batches)):
                    starts = torch.randint(0, max_start, (bs,), generator=gen).tolist()
                    batch = torch.tensor(
                        [[int(data[s + i]) for i in range(ctx_len)] for s in starts],
                        dtype=torch.long,
                        device=device,
                    )
                    logits, vq_loss, per_lvl_util, _, _ = model(batch)
                    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch.reshape(-1))
                    preds = logits.argmax(dim=-1)
                    correct += int((preds == batch).sum().item())
                    total += int(batch.numel())
                    ce_sum += float(ce.item())
                    vq_sum += float(vq_loss.item())
                    last_util = [float(u) for u in per_lvl_util]
            avg_ce = ce_sum / max(val_batches, 1)
            results["val_bin"] = {
                "ce_loss": round(avg_ce, 4),
                "vq_loss": round(vq_sum / max(val_batches, 1), 4),
                "recon_ppl": round(math.exp(min(avg_ce, 20.0)), 3),
                "token_accuracy": round(correct / max(total, 1), 4),
                "per_level_util": [round(u, 4) for u in last_util],
                "min_level_util": round(min(last_util), 4) if last_util else 0.0,
            }

    # 2) Domain-sliced reconstruction probes (Thai / English / Code)
    if resolved_data and (resolved_data / f"bpe_vocab_{vocab_size}.pickle").is_file():
        tok = _load_bpe_from_dir(resolved_data, vocab_size)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 1
        if probe_jsonl and probe_jsonl.is_file():
            probes: dict[str, list[str]] = {}
            for line in probe_jsonl.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                dom = str(obj.get("domain", "custom"))
                probes.setdefault(dom, []).append(str(obj["text"]))
        else:
            probes = DEFAULT_DOMAIN_PROBES

        domain_metrics = {}
        with torch.no_grad():
            for dom, texts in probes.items():
                tok_correct = 0
                tok_total = 0
                char_sum = 0
                raw_tok_sum = 0
                syntax_correct = 0
                syntax_total = 0
                for text in texts:
                    ids = tok.encode(text)
                    if not ids:
                        continue
                    char_sum += len(text)
                    raw_tok_sum += len(ids)
                    eff_len = min(len(ids), ctx_len)
                    padded = ids[:ctx_len] + [pad_id] * max(0, ctx_len - len(ids))
                    x = torch.tensor([padded], dtype=torch.long, device=device)
                    logits = model.reconstruct(x)
                    pred = logits[0, :eff_len].argmax(dim=-1).tolist()
                    gold = ids[:eff_len]
                    for g, p in zip(gold, pred):
                        tok_total += 1
                        if g == p:
                            tok_correct += 1
                        if dom == "code" and _is_code_syntax_token(tok, g):
                            syntax_total += 1
                            if g == p:
                                syntax_correct += 1
                entry = {
                    "samples": len(texts),
                    "tokens_per_char": round(raw_tok_sum / max(char_sum, 1), 4),
                    "token_accuracy": round(tok_correct / max(tok_total, 1), 4),
                }
                if dom == "code" and syntax_total > 0:
                    entry["code_syntax_token_accuracy"] = round(syntax_correct / syntax_total, 4)
                domain_metrics[dom] = entry
        results["domain_probes"] = domain_metrics

    return results


def _extract_thought(text: str) -> tuple[bool, str]:
    for pat in _THINK_PATTERNS:
        m = pat.search(text)
        if m:
            return True, m.group(1).strip()
    return False, ""


def _extract_answer(text: str) -> str:
    for pat in _ANSWER_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1).strip()
    return text.strip()


def _extract_python_candidates(answer_text: str) -> list[str]:
    fenced = [m.group(1).strip() for m in _FENCED_PY_RE.finditer(answer_text) if m.group(1).strip()]
    if fenced:
        return fenced
    looks_like_py = bool(re.search(r"^\s*(def |class |import |from |for |while |return )", answer_text, re.MULTILINE))
    return [answer_text] if looks_like_py else []


def _ngram_stats(texts: list[str]) -> dict:
    total_2 = total_3 = total_4 = 0
    uniq_2 = set()
    uniq_3 = set()
    counts_4: Counter[tuple[str, ...]] = Counter()
    lengths = []
    for txt in texts:
        # Whitespace + Thai-safe fallback chunking via regex characters if unspaced.
        pieces = txt.split()
        if len(pieces) < 4 and len(txt) >= 16:
            pieces = [txt[i:i + 2] for i in range(0, len(txt), 2)]
        lengths.append(len(pieces))
        for i in range(len(pieces) - 1):
            uniq_2.add(tuple(pieces[i:i + 2]))
            total_2 += 1
        for i in range(len(pieces) - 2):
            uniq_3.add(tuple(pieces[i:i + 3]))
            total_3 += 1
        for i in range(len(pieces) - 3):
            counts_4[tuple(pieces[i:i + 4])] += 1
            total_4 += 1
    rep_4 = sum(c - 1 for c in counts_4.values() if c > 1)
    return {
        "avg_units": round(sum(lengths) / max(len(lengths), 1), 2),
        "distinct_2": round(len(uniq_2) / max(total_2, 1), 4),
        "distinct_3": round(len(uniq_3) / max(total_3, 1), 4),
        "repeated_4gram_rate": round(rep_4 / max(total_4, 1), 4),
    }


def evaluate_samples(samples_jsonl: Path, min_thai_thought_ratio: float = 0.6):
    outputs = []
    with samples_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            outputs.append(str(obj.get("output", "")))
    if not outputs:
        raise ValueError(f"No samples found in {samples_jsonl}")

    n = len(outputs)
    has_think = 0
    thai_thought_pass = 0
    thought_ratios = []
    py_total = 0
    py_valid = 0
    py_errors = []

    for txt in outputs:
        found, thought = _extract_thought(txt)
        if found:
            has_think += 1
            r = thai_alpha_ratio(thought)
            thought_ratios.append(r)
            if r >= min_thai_thought_ratio:
                thai_thought_pass += 1
        answer = _extract_answer(txt)
        for cand in _extract_python_candidates(answer):
            py_total += 1
            try:
                ast.parse(cand)
                py_valid += 1
            except SyntaxError as e:
                if len(py_errors) < 5:
                    py_errors.append(f"{e.msg} (line {e.lineno})")

    return {
        "samples_file": str(samples_jsonl),
        "n_samples": n,
        "think_tag_rate": round(has_think / n, 4),
        "avg_thai_thought_ratio": round(sum(thought_ratios) / len(thought_ratios), 4) if thought_ratios else None,
        "thai_thought_pass_rate": round(thai_thought_pass / n, 4),
        "min_thai_thought_ratio": min_thai_thought_ratio,
        "python_blocks_found": py_total,
        "python_syntax_valid_rate": round(py_valid / py_total, 4) if py_total > 0 else None,
        "sample_syntax_errors": py_errors,
        "diversity": _ngram_stats(outputs),
    }


def _run_python_asserts(code: str, tests: str, timeout_s: float = 2.0) -> tuple[bool, str]:
    """Run extracted Python solution + unit-test asserts in an isolated subprocess with timeout."""
    script = f"{code}\n\n{tests}\n"
    try:
        ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e.msg} (line {e.lineno})"
    with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
        tf.write(script)
        tmp_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return True, "ok"
        err_lines = [ln for ln in (proc.stderr or "").splitlines() if ln.strip()]
        return False, err_lines[-1][:140] if err_lines else f"exit={proc.returncode}"
    except subprocess.TimeoutExpired:
        return False, f"timeout>{timeout_s}s"
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except OSError:
            pass


def evaluate_pass1(benchmark_jsonl: Path, samples_jsonl: Path | None = None, *, use_reference: bool = False, timeout_s: float = 2.0):
    """Evaluate Thai-prompted Python Pass@1 unit tests on samples.jsonl (or reference solutions)."""
    problems = [
        json.loads(line)
        for line in benchmark_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id: dict[str, str] = {}
    by_idx: dict[int, str] = {}
    if not use_reference:
        if samples_jsonl is None:
            raise ValueError("Provide samples_jsonl or set use_reference=True")
        for i, line in enumerate(samples_jsonl.read_text(encoding="utf-8").splitlines()):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "id" in obj:
                by_id[str(obj["id"])] = str(obj.get("output", ""))
            idx = int(obj.get("dataset_index", i))
            by_idx[idx] = str(obj.get("output", ""))

    passed = 0
    syntax_ok = 0
    missing = 0
    failures = []
    for i, prob in enumerate(problems):
        pid = str(prob.get("id", f"prob_{i}"))
        if use_reference:
            code = str(prob.get("reference", ""))
        else:
            raw_out = by_id.get(pid, by_idx.get(i))
            if raw_out is None:
                missing += 1
                failures.append({"id": pid, "reason": "missing_sample"})
                continue
            answer = _extract_answer(raw_out)
            cands = _extract_python_candidates(answer)
            code = cands[0] if cands else answer
        try:
            ast.parse(code)
            syntax_ok += 1
        except SyntaxError:
            pass
        ok, reason = _run_python_asserts(code, str(prob.get("tests", "")), timeout_s=timeout_s)
        if ok:
            passed += 1
        else:
            failures.append({"id": pid, "reason": reason})

    total = len(problems)
    return {
        "benchmark_file": str(benchmark_jsonl),
        "mode": "reference" if use_reference else "samples",
        "total": total,
        "missing": missing,
        "syntax_ok": syntax_ok,
        "passed": passed,
        "pass_at_1": round(passed / max(total, 1), 4),
        "failures": failures[:10],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-config", default=None, help="YAML config containing VQ-VAE model settings")
    ap.add_argument("--tokenizer-ckpt", default=None, help="Path to trained tokenizer.pt / tokenizer_best.pt")
    ap.add_argument("--data-dir", default=None, help="Override data dir containing val.bin and bpe_*.pickle")
    ap.add_argument("--probe-jsonl", default=None, help="Optional JSONL with {domain, text} probes")
    ap.add_argument("--val-batches", type=int, default=20)
    ap.add_argument("--samples-jsonl", default=None, help="JSONL generated by generate.py --out ...")
    ap.add_argument("--min-thai-thought-ratio", type=float, default=0.6)
    ap.add_argument("--benchmark-jsonl", default=None, help="Optional Thai-prompted Pass@1 benchmark JSONL (e.g. eval_data/thai_code_pass1.jsonl)")
    ap.add_argument("--verify-benchmark-refs", action="store_true", help="Run reference solutions in --benchmark-jsonl to verify unit tests")
    ap.add_argument("--pass1-timeout", type=float, default=2.0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    if not args.tokenizer_ckpt and not args.samples_jsonl and not args.benchmark_jsonl:
        raise ValueError("Provide --tokenizer-ckpt (with --tokenizer-config), --samples-jsonl, and/or --benchmark-jsonl")

    device = get_device(args.device)
    report: dict = {"device": str(device)}

    if args.tokenizer_ckpt:
        if not args.tokenizer_config:
            raise ValueError("--tokenizer-config is required when using --tokenizer-ckpt")
        report["tokenizer_eval"] = evaluate_tokenizer(
            args.tokenizer_config,
            args.tokenizer_ckpt,
            Path(args.data_dir) if args.data_dir else None,
            Path(args.probe_jsonl) if args.probe_jsonl else None,
            device,
            val_batches=args.val_batches,
        )

    if args.samples_jsonl:
        report["samples_eval"] = evaluate_samples(
            Path(args.samples_jsonl),
            min_thai_thought_ratio=args.min_thai_thought_ratio,
        )

    if args.benchmark_jsonl:
        report["pass1_eval"] = evaluate_pass1(
            Path(args.benchmark_jsonl),
            Path(args.samples_jsonl) if args.samples_jsonl else None,
            use_reference=bool(args.verify_benchmark_refs),
            timeout_s=float(args.pass1_timeout),
        )

    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
