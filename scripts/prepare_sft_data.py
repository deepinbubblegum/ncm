"""Prepare conditional (prompt -> Thai thinking + answer/code) SFT pairs for NCM.

Outputs in --out-dir:
- train_pairs.pt       ({"prefix_ids", "target_ids", "prefix_pad_mask"})
- val_pairs.pt         ({"prefix_ids", "target_ids", "prefix_pad_mask"})
- test_prompts.pickle  (optional list[str] for generate.py conditional eval)
- test_refs.pickle     (optional list[str] for generate.py conditional eval)
- sft_meta.json

Input JSONL schema (flexible keys):
  {"prompt": "...", "think": "...", "answer": "..."}
  or {"instruction": "...", "input": "...", "output": "..."}
  or {"question": "...", "reasoning": "...", "response": "..."}
  (If "output"/"response" already contains <think>...</think>, it is kept as-is.)
"""

from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import pickle
import random
from pathlib import Path

import torch

from tokenization.bpe_tokenizer import (
    BPETokenizer,
    LEGACY_GPT2_PRETOKENIZE_PATTERN,
    THAI_CODE_PRETOKENIZE_PATTERN,
    THAI_CODE_V2_PRETOKENIZE_PATTERN,
)


def _thai_char_ratio(text: str) -> float:
    if not text:
        return 0.0
    n_thai = sum(1 for ch in text if 0x0E00 <= ord(ch) <= 0x0E7F)
    n_alpha = sum(1 for ch in text if (0x0E00 <= ord(ch) <= 0x0E7F) or ch.isalpha())
    return n_thai / max(n_alpha, 1)


def _extract_fields(obj: dict) -> tuple[str, str, str]:
    import re
    messages = obj.get("messages")
    if isinstance(messages, list) and messages:
        sys_parts = []
        user_txt = ""
        asst_txt = ""
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).lower()
            content = str(msg.get("content", "")).strip()
            if role == "system" and content:
                sys_parts.append(content)
            elif role == "user" and content:
                user_txt = content
            elif role == "assistant" and content:
                asst_txt = content
        if sys_parts and user_txt:
            sys_joined = "\n".join(sys_parts)
            if "<|functions_schema|>" in sys_joined:
                # Keep the Thai user request first so prefix truncation never drops the task itself,
                # and compact function definitions (drop verbose :param/:return docstring lines).
                _, _, after_schema = sys_joined.partition("<|functions_schema|>")
                for end_tag in ("<|end_functions_schema|>", "<|/functions_schema|>"):
                    if end_tag in after_schema:
                        after_schema = after_schema.split(end_tag, 1)[0]
                schema_body = after_schema.strip()
                def _compact_schema(raw: str) -> str:
                    out_lines = []
                    in_doc = False
                    doc_delim = ""
                    doc_kept = False
                    for ln in raw.splitlines():
                        s = ln.strip()
                        if not s:
                            continue
                        if not in_doc and (s.startswith('"""') or s.startswith("'''")):
                            doc_delim = s[:3]
                            rest = s[3:]
                            if doc_delim in rest:
                                summary = rest.split(doc_delim, 1)[0].strip()
                                if summary:
                                    out_lines.append(f"    # {summary[:100]}")
                                continue
                            in_doc = True
                            doc_kept = False
                            summary = rest.strip()
                            if summary and not summary.startswith(":"):
                                out_lines.append(f"    # {summary[:100]}")
                                doc_kept = True
                            continue
                        if in_doc:
                            if doc_delim in s:
                                in_doc = False
                            elif not doc_kept and not s.startswith(":"):
                                out_lines.append(f"    # {s[:100]}")
                                doc_kept = True
                            continue
                        out_lines.append(ln.rstrip())
                    return "\n".join(out_lines)
                compact = _compact_schema(schema_body)
                prompt = f"{user_txt}\n\n# Functions\n{compact}".strip() if compact else user_txt
            else:
                prompt = f"{sys_joined}\n\n{user_txt}".strip()
        else:
            prompt = user_txt
        think = ""
        answer_str = asst_txt
        if "<think>" in answer_str and "</think>" in answer_str:
            m = re.search(r"<think>(.*?)</think>\s*(.*)", answer_str, flags=re.DOTALL)
            if m:
                think = m.group(1).strip()
                answer_str = m.group(2).strip()
        return prompt, think, answer_str

    # Prefer `instruction` over `prompt` when `output` is present (Alpaca datasets often embed
    # the full `### Output: ...` answer inside `prompt`, which would leak the answer!).
    if obj.get("instruction") and (obj.get("output") or obj.get("response") or obj.get("answer")):
        prompt = obj.get("instruction")
    else:
        prompt = (
            obj.get("prompt")
            or obj.get("question")
            or obj.get("instruction")
            or obj.get("problem")
            or ""
        )
    extra_in = obj.get("input") or ""
    if extra_in:
        prompt = f"{prompt}\n{extra_in}" if prompt else str(extra_in)
    think = obj.get("think") or obj.get("thinking") or obj.get("reasoning") or ""
    answer = (
        obj.get("answer")
        or obj.get("response")
        or obj.get("output")
        or obj.get("reannotated_assistant_content")
        or obj.get("solution")
        or ""
    )
    answer_str = str(answer).strip()
    if not think and "<think>" in answer_str and "</think>" in answer_str:
        m = re.search(r"<think>(.*?)</think>\s*(.*)", answer_str, flags=re.DOTALL)
        if m:
            think = m.group(1).strip()
            answer_str = m.group(2).strip()
    return str(prompt).strip(), str(think).strip(), answer_str


def _format_pair(prompt: str, think: str, answer: str, special_tokens: dict[str, str]) -> tuple[str, str, str]:
    user_tok = special_tokens.get("user_token", "")
    asst_tok = special_tokens.get("assistant_token", "")
    think_s = special_tokens.get("think_start", "")
    think_e = special_tokens.get("think_end", "")
    ans_s = special_tokens.get("answer_start", "")
    ans_e = special_tokens.get("answer_end", "")

    prefix_txt = f"{user_tok}{prompt}{asst_tok}" if (user_tok and asst_tok) else prompt
    if think:
        if think_s and think_e and ans_s and ans_e:
            target_txt = f"{think_s}\n{think}\n{think_e}\n{ans_s}\n{answer}\n{ans_e}"
        else:
            target_txt = f"<think>\n{think}\n</think>\n{answer}"
    else:
        if ans_s and ans_e and "<think>" not in answer and think_s not in answer:
            target_txt = f"{ans_s}\n{answer}\n{ans_e}"
        else:
            target_txt = answer
    return prefix_txt, target_txt, think


def _format_two_stage_pairs(prompt: str, think: str, answer: str, special_tokens: dict[str, str]) -> list[tuple[str, str, str]]:
    """Build 2-Stage Think-as-Prefix pairs (Think pass + Answer-conditioned-on-Think pass)."""
    user_tok = special_tokens.get("user_token", "")
    asst_tok = special_tokens.get("assistant_token", "")
    think_s = special_tokens.get("think_start", "<think>")
    think_e = special_tokens.get("think_end", "</think>")
    ans_s = special_tokens.get("answer_start", "")
    ans_e = special_tokens.get("answer_end", "")

    base_prefix = f"{user_tok}{prompt}{asst_tok}" if (user_tok and asst_tok) else prompt
    ans_target = f"{ans_s}\n{answer}\n{ans_e}" if (ans_s and ans_e) else answer
    if think:
        think_block = f"{think_s}\n{think}\n{think_e}"
        think_prefix_txt = f"{base_prefix}\n{think_block}"
        return [
            (base_prefix, think_block, "think"),
            (think_prefix_txt, ans_target, "answer"),
        ]
    return [(base_prefix, ans_target, "direct")]


def pack_think_prefix_ids(
    prompt_ids: list[int],
    think_open_ids: list[int],
    think_body_ids: list[int],
    think_close_ids: list[int],
    prefix_len: int,
) -> list[int]:
    """Pack `<|user|>prompt<|assistant|><|think|>body<|/think|>` into `prefix_len`, preserving prompt & close tag."""
    fixed = len(prompt_ids) + len(think_open_ids) + len(think_close_ids)
    if fixed >= prefix_len:
        return (prompt_ids + think_open_ids + think_close_ids)[:prefix_len]
    budget = prefix_len - fixed
    return prompt_ids + think_open_ids + think_body_ids[:budget] + think_close_ids


def _load_tokenizer(tok_dir: Path, vocab_size: int | None):
    meta_path = tok_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    vs = vocab_size or int(meta.get("vocab_size", 0))
    if not vs:
        raise ValueError("Provide --vocab-size or ensure meta.json exists in --tokenizer-dir")
    vocab = pickle.loads((tok_dir / f"bpe_vocab_{vs}.pickle").read_bytes())
    merges = pickle.loads((tok_dir / f"bpe_merges_{vs}.pickle").read_bytes())
    special_tokens = meta.get("special_tokens") or {"eos_token": "<|endoftext|>", "pad_token": "<|pad|>"}
    pattern = meta.get("pretokenize_pattern") or {
        "thai_code_v2": THAI_CODE_V2_PRETOKENIZE_PATTERN,
        "thai_code": THAI_CODE_PRETOKENIZE_PATTERN,
    }.get(meta.get("pretokenizer", "thai_code_v2"), LEGACY_GPT2_PRETOKENIZE_PATTERN)
    tok = BPETokenizer(vocab, merges, special_tokens=special_tokens, pretokenize_pattern=pattern)
    hf_json = tok_dir / f"tokenizer_hf_{vs}.json"
    hf_tok = None
    if hf_json.is_file():
        try:
            from tokenizers import Tokenizer as HFTokenizer
            hf_tok = HFTokenizer.from_file(str(hf_json))
        except Exception:
            hf_tok = None
    return tok, hf_tok, meta


def _is_valid_python_def(answer: str) -> bool:
    """Return True iff answer contains a syntactically valid Python `def ...` block."""
    import ast
    import re
    if not answer or "def " not in answer:
        return False
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", answer, flags=re.DOTALL | re.IGNORECASE)
    code = m.group(1) if m else answer
    if "def " not in code:
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    return any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in tree.body)


def _pad_1d(ids: list[int], length: int, pad_id: int) -> tuple[list[int], list[bool]]:
    truncated = ids[:length]
    pad_count = length - len(truncated)
    return truncated + [pad_id] * pad_count, [False] * len(truncated) + [True] * pad_count


def _pack_split(rows: list[tuple[list[int], list[int]]], prefix_len: int, target_len: int, pad_id: int, eos_id: int):
    prefixes, targets, masks = [], [], []
    for p_ids, t_ids in rows:
        p_pad, p_mask = _pad_1d(p_ids, prefix_len, pad_id)
        t_with_eos = t_ids[: max(target_len - 1, 0)] + [eos_id] if eos_id is not None else t_ids[:target_len]
        t_pad, _ = _pad_1d(t_with_eos, target_len, pad_id)
        prefixes.append(p_pad)
        targets.append(t_pad)
        masks.append(p_mask)
    return {
        "prefix_ids": torch.tensor(prefixes, dtype=torch.long),
        "target_ids": torch.tensor(targets, dtype=torch.long),
        "prefix_pad_mask": torch.tensor(masks, dtype=torch.bool),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-jsonl", help="Local JSONL file with prompt/think/answer records")
    ap.add_argument("--hf-dataset", help="Optional HuggingFace dataset id (e.g. iapp/Thai-R1-Distill-SFT)")
    ap.add_argument("--hf-config", default=None)
    ap.add_argument("--hf-split", default="train")
    ap.add_argument("--hf-code-dataset", default=None,
                    help="Optional second HF code instruction dataset to mix in (e.g. iamtarun/python_code_instructions_18k_alpaca)")
    ap.add_argument("--max-code-samples", type=int, default=0,
                    help="Maximum samples to take from --hf-code-dataset (default: 0 = skip unless > 0)")
    ap.add_argument("--hf-thai-code-dataset", default=None,
                    help="Optional Thai-prompted Python code HF dataset (e.g. wannaphong/verifiable-pythonic-function-calling-lite-thai)")
    ap.add_argument("--max-thai-code-samples", type=int, default=0,
                    help="Maximum samples to take from --hf-thai-code-dataset (default: 0 = skip unless > 0)")
    ap.add_argument("--thai-code-local-jsonl", default=None,
                    help="Optional local JSONL of Thai-prompted Python def+think examples (e.g. configs/data/thai_python_think_sft.jsonl)")
    ap.add_argument("--local-code-repeat", type=int, default=1,
                    help="Repeat factor for --thai-code-local-jsonl to balance against larger math datasets")
    ap.add_argument("--tokenizer-dir", required=True, help="Directory with bpe_vocab_*.pickle, bpe_merges_*.pickle, meta.json")
    ap.add_argument("--vocab-size", type=int, default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix-len", type=int, default=256)
    ap.add_argument("--target-len", type=int, default=256)
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--min-thai-thought-ratio", type=float, default=0.0,
                    help="Drop samples whose thought text has Thai alpha ratio below this threshold")
    ap.add_argument("--drop-truncated-targets", action="store_true",
                    help="Drop examples whose target exceeds target_len - 1 tokens")
    ap.add_argument("--drop-truncated-prompts", action="store_true",
                    help="Drop examples whose prompt exceeds prefix_len tokens")
    ap.add_argument("--require-valid-python-def", action="store_true",
                    help="Filter --hf-code-dataset to keep only AST-valid Python function definitions (`def ...`)")
    ap.add_argument("--two-stage", action="store_true",
                    help="Emit 2-Stage Think-as-Prefix pairs (Think pass + Answer conditioned on completed Think)")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    if not args.input_jsonl and not args.hf_dataset:
        raise ValueError("Provide --input-jsonl or --hf-dataset")

    tok, hf_tok, meta = _load_tokenizer(Path(args.tokenizer_dir), args.vocab_size)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 1

    def encode_fast(text: str) -> list[int]:
        if hf_tok is not None:
            return list(hf_tok.encode(text).ids)
        return tok.encode(text)

    def iter_records():
        if args.input_jsonl:
            with Path(args.input_jsonl).open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        yield json.loads(line), True
        else:
            from datasets import load_dataset
            ds = load_dataset(args.hf_dataset, args.hf_config, split=args.hf_split, streaming=True)
            for row in ds:
                yield dict(row), True

    def iter_code_records():
        if not args.hf_code_dataset or args.max_code_samples <= 0:
            return
        from datasets import load_dataset
        ds = load_dataset(args.hf_code_dataset, split="train", streaming=True)
        for row in ds:
            yield dict(row), False

    def iter_thai_code_records():
        if not args.hf_thai_code_dataset or args.max_thai_code_samples <= 0:
            return
        from datasets import load_dataset
        ds = load_dataset(args.hf_thai_code_dataset, split="train", streaming=True)
        for row in ds:
            yield dict(row), False

    encoded: list[list[tuple[list[int], list[int], str, str, str]]] = []
    dropped_empty = 0
    dropped_thai_ratio = 0
    dropped_long = 0
    dropped_long_prompt = 0
    dropped_non_def = 0
    thought_ratios = []
    primary_count = 0
    code_count = 0
    thai_code_count = 0
    local_code_count = 0

    think_s_str = tok.special_tokens.get("think_start", "<think>")
    think_e_str = tok.special_tokens.get("think_end", "</think>")
    think_open_ids = encode_fast(f"\n{think_s_str}\n")
    think_close_ids = encode_fast(f"\n{think_e_str}")

    def _encode_group(prompt: str, think: str, answer: str) -> list[tuple[list[int], list[int], str, str, str]] | None:
        nonlocal dropped_long_prompt, dropped_long
        if not args.two_stage:
            prefix_txt, target_txt, _ = _format_pair(prompt, think, answer, tok.special_tokens)
            p_ids = encode_fast(prefix_txt)
            t_ids = encode_fast(target_txt)
            if args.drop_truncated_prompts and len(p_ids) > args.prefix_len:
                dropped_long_prompt += 1
                return None
            if args.drop_truncated_targets and len(t_ids) > max(args.target_len - 1, 0):
                dropped_long += 1
                return None
            return [(p_ids, t_ids, prefix_txt, target_txt, "single")]

        raw_pairs = _format_two_stage_pairs(prompt, think, answer, tok.special_tokens)
        group = []
        base_p_ids = encode_fast(raw_pairs[0][0])
        if args.drop_truncated_prompts and len(base_p_ids) > args.prefix_len:
            dropped_long_prompt += 1
            return None
        for prefix_txt, target_txt, stage in raw_pairs:
            if stage == "answer":
                t_body_ids = encode_fast(think)
                p_ids = pack_think_prefix_ids(base_p_ids, think_open_ids, t_body_ids, think_close_ids, args.prefix_len)
            else:
                p_ids = base_p_ids
            t_ids = encode_fast(target_txt)
            if args.drop_truncated_targets and len(t_ids) > max(args.target_len - 1, 0):
                dropped_long += 1
                return None
            group.append((p_ids, t_ids, prefix_txt, target_txt, stage))
        return group

    for rec, check_thai in iter_records():
        prompt, think, answer = _extract_fields(rec)
        if not prompt or not answer:
            dropped_empty += 1
            continue
        if check_thai and think and args.min_thai_thought_ratio > 0.0:
            ratio = _thai_char_ratio(think)
            if ratio < args.min_thai_thought_ratio:
                dropped_thai_ratio += 1
                continue
        grp = _encode_group(prompt, think, answer)
        if grp is None:
            continue
        if think:
            thought_ratios.append(_thai_char_ratio(think))
        encoded.append(grp)
        primary_count += 1
        if args.max_samples and primary_count >= args.max_samples:
            break

    for rec, _ in iter_code_records():
        prompt, think, answer = _extract_fields(rec)
        if not prompt or not answer:
            dropped_empty += 1
            continue
        if args.require_valid_python_def and not _is_valid_python_def(answer):
            dropped_non_def += 1
            continue
        grp = _encode_group(prompt, think, answer)
        if grp is None:
            continue
        encoded.append(grp)
        code_count += 1
        if code_count >= args.max_code_samples:
            break

    for rec, _ in iter_thai_code_records():
        prompt, think, answer = _extract_fields(rec)
        if not prompt or not answer:
            dropped_empty += 1
            continue
        grp = _encode_group(prompt, think, answer)
        if grp is None:
            continue
        encoded.append(grp)
        thai_code_count += 1
        if thai_code_count >= args.max_thai_code_samples:
            break

    local_unique: list[list[tuple[list[int], list[int], str, str, str]]] = []
    local_unique_ratios: list[float] = []
    if args.thai_code_local_jsonl:
        local_path = Path(args.thai_code_local_jsonl)
        local_rows = [json.loads(ln) for ln in local_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        seen_local: set[str] = set()
        for rec in local_rows:
            prompt, think, answer = _extract_fields(rec)
            if not prompt or not answer:
                dropped_empty += 1
                continue
            if prompt in seen_local:
                continue
            seen_local.add(prompt)
            grp = _encode_group(prompt, think, answer)
            if grp is None:
                continue
            local_unique.append(grp)
            local_unique_ratios.append(_thai_char_ratio(think) if think else -1.0)

    if len(encoded) + len(local_unique) < 2:
        raise ValueError(f"Need at least 2 valid SFT samples, got {len(encoded) + len(local_unique)}")

    # Split at the PROBLEM-GROUP level BEFORE flattening or repeating local train rows (zero leakage!).
    rng = random.Random(args.seed)
    rng.shuffle(encoded)
    if encoded:
        n_val = max(1, int(round(len(encoded) * args.val_ratio))) if len(encoded) >= 2 else 0
        val_groups = encoded[:n_val]
        train_groups = encoded[n_val:]
    else:
        val_groups, train_groups = [], []

    local_val_groups: list[list[tuple[list[int], list[int], str, str, str]]] = []
    local_train_groups: list[list[tuple[list[int], list[int], str, str, str]]] = []
    if local_unique:
        order = list(range(len(local_unique)))
        rng.shuffle(order)
        if len(local_unique) >= 2 and (not val_groups or args.val_ratio > 0.0):
            n_lval = max(1, int(round(len(local_unique) * args.val_ratio)))
            if n_lval >= len(local_unique):
                n_lval = len(local_unique) - 1
        else:
            n_lval = 0
        lval_idx = set(order[:n_lval])
        rep = max(1, int(args.local_code_repeat))
        for i in order:
            grp = local_unique[i]
            ratio_i = local_unique_ratios[i]
            if i in lval_idx:
                local_val_groups.append(grp)
                if ratio_i >= 0.0:
                    thought_ratios.append(ratio_i)
            else:
                for _ in range(rep):
                    local_train_groups.append(grp)
                    if ratio_i >= 0.0:
                        thought_ratios.append(ratio_i)
        local_code_count = len(local_train_groups)
        val_groups.extend(local_val_groups)
        train_groups.extend(local_train_groups)

    if not val_groups or not train_groups:
        pool = train_groups + val_groups
        val_groups = pool[:1]
        train_groups = pool[1:]
    train_rows = [pair for grp in train_groups for pair in grp]
    val_rows = [pair for grp in val_groups for pair in grp]
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    all_rows = train_rows + val_rows

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(_pack_split([(p, t) for p, t, _, _, _ in train_rows], args.prefix_len, args.target_len, pad_id, eos_id), out_dir / "train_pairs.pt")
    torch.save(_pack_split([(p, t) for p, t, _, _, _ in val_rows], args.prefix_len, args.target_len, pad_id, eos_id), out_dir / "val_pairs.pt")

    with (out_dir / "test_prompts.pickle").open("wb") as f:
        # For 2-stage "answer" rows, decode the packed `p_ids` so `<|/think|>` is never lost on right-truncation.
        val_prompts_out = [
            tok.decode(p, skip_special_tokens=False) if (args.two_stage and st == "answer") else pt
            for p, _, pt, _, st in val_rows
        ]
        pickle.dump(val_prompts_out, f)
    with (out_dir / "test_refs.pickle").open("wb") as f:
        pickle.dump([tt for _, _, _, tt, _ in val_rows], f)

    total_tgt_tokens = len(all_rows) * max(args.target_len, 1)
    non_pad_tgt_tokens = sum(min(len(t) + 1, args.target_len) for _, t, _, _, _ in all_rows)
    tag_counts = {}
    for tag_name in ("<|think|>", "<|/think|>", "<|answer|>", "<|/answer|>"):
        tid = tok.special_token_ids.get(tag_name)
        if tid is not None:
            tag_counts[tag_name] = sum(t.count(tid) for _, t, _, _, _ in all_rows)
    stage_counts = {}
    for _, _, _, _, st in all_rows:
        stage_counts[st] = stage_counts.get(st, 0) + 1

    sft_meta = {
        "two_stage": bool(args.two_stage),
        "stage_counts": stage_counts,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "primary_samples": primary_count,
        "code_samples": code_count,
        "thai_code_samples": thai_code_count,
        "local_thai_code_samples": local_code_count,
        "local_thai_code_unique": len(local_unique),
        "local_thai_code_val_samples": len(local_val_groups),
        "used_hf_fast_tokenizer": hf_tok is not None,
        "prefix_len": args.prefix_len,
        "target_len": args.target_len,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "vocab_size": tok.vocab_size,
        "avg_prompt_tokens": round(sum(len(p) for p, _, _, _, _ in all_rows) / len(all_rows), 2),
        "avg_target_tokens": round(sum(len(t) for _, t, _, _, _ in all_rows) / len(all_rows), 2),
        "pad_token_ratio": round(1.0 - (non_pad_tgt_tokens / max(total_tgt_tokens, 1)), 4),
        "special_tag_counts": tag_counts,
        "avg_thai_thought_ratio": round(sum(thought_ratios) / len(thought_ratios), 4) if thought_ratios else None,
        "dropped_empty": dropped_empty,
        "dropped_thai_ratio": dropped_thai_ratio,
        "dropped_long": dropped_long,
        "dropped_long_prompt": dropped_long_prompt,
        "dropped_non_def": dropped_non_def,
    }
    (out_dir / "sft_meta.json").write_text(json.dumps(sft_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(sft_meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
