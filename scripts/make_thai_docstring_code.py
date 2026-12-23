"""v4.2c bridge data: Python functions whose docstring and comments are translated to Thai.

Only the text inside the docstring and comments is sent to the translator; the code never is. Before translation,
parameter names, backtick spans, identifiers and reST fields become placeholders (<<VAR_0>>), restored afterwards.
A row is kept only if every placeholder comes back exactly once, the result parses, and every byte outside
strings/comments equals the original (indentation and quote delimiters included).

Output: one JSON line per kept function ({"key", "name", "text", "original", ...}); rejected functions go to
<out>.rejects.jsonl with a reason. Both files are read on start, so a rerun resumes where it stopped.

  python scripts/make_thai_docstring_code.py --out data/thai_docstring_code.jsonl --target 10000
  python scripts/make_thai_docstring_code.py --out /tmp/sample50.jsonl --target 50 --shuffle-buffer 5000 --review-md /tmp/sample50.md
  python scripts/make_thai_docstring_code.py --out data/thai_docstring_code.jsonl --split-sft 2000 \\
      --sft-out data/thai_docstring_sft.jsonl --pretrain-out data/thai_docstring_pretrain.jsonl
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import ast
import io
import json
import re
import time
import tokenize
from pathlib import Path
from typing import Callable, Iterable

from utils.code_guards import python_literal_byte_mask

THAI = re.compile(r"[\u0e00-\u0e7f]")
LETTER = re.compile(r"[A-Za-z\u0e00-\u0e7f]")
PH = "<<VAR_{}>>"
PH_RE = re.compile(r"<<VAR_(\d+)>>")
# protected spans, in priority order (earlier patterns win on overlap)
_PROTECT = [
    re.compile(r"`+[^`\n]+`+"),                                   # `x`, ``code``
    re.compile(r"https?://\S+"),                                  # URLs
    re.compile(r":[A-Za-z_]+(?:\s+[\w.*\[\], ]+?)?:(?=\s|$)"),    # :param x:, :returns:, :rtype:
    re.compile(r"\b\w+(?:\.\w+)+(?:\(\))?"),                      # dotted names, os.path.join()
    re.compile(r"\b\w+\(\)"),                                     # call()
    re.compile(r"\b[A-Za-z]*_\w*\b"),                             # snake_case, __init__
    re.compile(r"\b[a-z]+[A-Z]\w*\b"),                            # camelCase
    re.compile(r"\b(?:True|False|None)\b"),
]
_SKIP_COMMENT = re.compile(r"^(noqa|type:|pylint|pragma|fmt:|isort|-\*-|!|nosec|mypy)", re.I)
_RULE_LINE = re.compile(r"^\s*[-=~^*#+]{3,}\s*$")
ENGLISH_ONE_LETTER = {"a", "A", "I"}  # never protected as parameter names: they are English words

_HEAD = ("Translate the following English text into Thai, strictly following the rules below and return only the "
         "translated text.\nRules:\n")
_RULES = ("The text is documentation of a Python function: keep technical terms accurate.\n"
          "Return a single line of Thai text with no explanation.\n")
# the placeholder rule only when there are placeholders: told about them, the model invents some
PROMPT = _HEAD + "Copy every token of the form <<VAR_n>> exactly as written, once each, and do not translate it.\n" + _RULES + "Source Text:\n\n{text}"
PROMPT_PLAIN = _HEAD + _RULES + "Source Text:\n\n{text}"


# ---------------------------------------------------------------------------
# placeholders
# ---------------------------------------------------------------------------

def protect(text: str, names: Iterable[str]) -> tuple[str, list[str]]:
    """Replace protected spans with <<VAR_i>>; returns (masked text, originals by index)."""
    pats = list(_PROTECT)
    for n in sorted(set(names), key=len, reverse=True):
        if n and n not in ENGLISH_ONE_LETTER:
            pats.append(re.compile(rf"(?<![\w.]){re.escape(n)}(?![\w(])"))
    taken = [False] * len(text)
    spans: list[tuple[int, int]] = []
    for p in pats:
        for m in p.finditer(text):
            a, b = m.span()
            if a < b and not any(taken[a:b]):
                spans.append((a, b))
                taken[a:b] = [True] * (b - a)
    spans.sort()
    out, vals, pos = [], [], 0
    for a, b in spans:
        out.append(text[pos:a])
        out.append(PH.format(len(vals)))
        vals.append(text[a:b])
        pos = b
    out.append(text[pos:])
    return "".join(out), vals


def restore(translated: str, vals: list[str]) -> str | None:
    """Put the originals back; None if any placeholder is missing or repeated.

    Placeholders with an index the source never had are invented by the model and dropped."""
    translated = PH_RE.sub(lambda m: m.group(0) if int(m.group(1)) < len(vals) else "", translated)
    found = [int(i) for i in PH_RE.findall(translated)]
    if sorted(found) != list(range(len(vals))):
        return None
    return PH_RE.sub(lambda m: vals[int(m.group(1))], translated)


# ---------------------------------------------------------------------------
# finding what to translate in one function
# ---------------------------------------------------------------------------

def _offset(lines: list[str], lineno: int, col: int) -> int:
    return sum(len(l) for l in lines[: lineno - 1]) + col


def param_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    a = fn.args
    names = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
    names += [x.arg for x in (a.vararg, a.kwarg) if x is not None]
    return [n for n in names if n not in ("self", "cls")] + [fn.name]


_STRUCT_START = re.compile(r"^(:\w+(\s+[^:\n]+?)?:(\s|$)|:\w+|[-*+]\s|\d+[.)]\s|@\w+|#+\s|\w[\w.]*\s*(\([^)]*\))?\s*:(\s|$))")
_NUMPY_FIELD = re.compile(r"^\*{0,2}\w+\s+:(\s|$)")  # "power : np.array of floats" is a type spec, not prose
_TYPE_FIELD = re.compile(r"^:(type|rtype|vartype)\b")    # reST type specs stay English


def _docstring_paragraphs(content: str) -> list[tuple[int, int, str]]:
    """(start, end, indent) char spans inside `content` of prose paragraphs to translate.

    Kept as they are: doctest lines (>>>, ...) and their output, ``` fenced blocks, rule lines (----), numpy
    field specs (`name : type`) and blank lines. A paragraph joins only wrapped lines of one sentence run:
    same indentation, and the next line does not start a field/list item (`:param x:`, `- `, `Args:`, ...)
    and the previous one does not end with ':'."""
    paras: list[list] = []
    pos, in_doctest, in_fence, cur = 0, False, False, None
    for li, line in enumerate(content.split("\n")):
        start, end = pos, pos + len(line)
        pos = end + 1
        s = line.strip()
        indent = line[: len(line) - len(line.lstrip())]
        if s.startswith("```"):
            in_fence, cur = not in_fence, None
            continue
        if in_fence:
            continue
        if not s:
            in_doctest, cur = False, None
            continue
        if s.startswith((">>>", "...")):
            in_doctest, cur = True, None
            continue
        if (in_doctest or _RULE_LINE.match(line) or _NUMPY_FIELD.match(s) or _TYPE_FIELD.match(s)
                or not re.search(r"[A-Za-z]{2,}", s)):
            cur = None
            continue
        if (cur is not None and (cur[2] == indent or cur[3] == 0) and not _STRUCT_START.match(s)
                and not content[cur[0]:cur[1]].rstrip().endswith(":")):
            cur[1], cur[2], cur[3] = end, indent, li  # the line right after the opening quotes has no indent
        else:
            # a field/list marker (`:param x:`, `- `, `Args:`, `x (int):`) stays in place; only the text after it
            # is translated, so the translator cannot move the marker into the sentence
            m = _STRUCT_START.match(s)
            skip = len(indent) + (len(s) - len(s[m.end():].lstrip()) if m else 0)
            if start + skip >= end:
                cur = None  # a bare header such as "Args:" or "Returns:"
                continue
            cur = [start + skip, end, indent, li]
            paras.append(cur)
    return [(a, b, ind) for a, b, ind, _ in paras]


def find_segments(src: str) -> tuple[list[dict], str | None]:
    """Spans of `src` (one function) to translate: [{"start","end","text","kind","sep"}], or (_, reject reason)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return [], "parse"
    fn = tree.body[0]
    if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return [], "not_function"
    lines = src.splitlines(keepends=True)
    segs: list[dict] = []
    first = fn.body[0] if fn.body else None
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        a = _offset(lines, first.lineno, first.col_offset)
        b = _offset(lines, first.end_lineno, first.end_col_offset)
        lit = src[a:b]
        m = re.match(r"([rRuU]?)(\"\"\"|'''|\"|')", lit)
        if not m or not lit.endswith(m.group(2)) or "\\" in lit:
            return [], "docstring_form"  # escapes would change meaning once the text changes: skip such rows
        q = m.group(2)
        c0 = a + len(m.group(0))
        content = src[c0: b - len(q)]
        for ps, pe, _ in _docstring_paragraphs(content):
            text = " ".join(l.strip() for l in content[ps:pe].split("\n"))
            segs.append({"start": c0 + ps, "end": c0 + pe, "text": text, "kind": "doc", "quote": q,
                         "closes": c0 + pe == b - len(q)})
    else:
        return [], "no_docstring"
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, IndentationError):
        return [], "tokenize"
    for t in toks:
        if t.type != tokenize.COMMENT:
            continue
        lead = len(t.string) - len(t.string.lstrip("#").lstrip())  # after "#", "##" and the spaces
        body = t.string[lead:].strip()
        if (_SKIP_COMMENT.match(t.string[1:].strip()) or len(re.findall(r"[A-Za-z]{3,}", body)) < 2
                or _looks_like_code(body)):
            continue
        a = _offset(lines, *t.start)
        segs.append({"start": a + lead, "end": a + len(t.string.rstrip()), "text": body, "kind": "comment"})
    return segs, None


def _breaks_literal(txt: str, seg: dict) -> bool:
    """Would this text end the docstring early? (its delimiter inside, or its quote char right before the close)"""
    q = seg["quote"]
    return q in txt or (seg["closes"] and txt.endswith(q[0]))


def _looks_like_code(s: str) -> bool:
    if not re.search(r"[=()\[\]{}]|^\s*(import|from|return|def|class|if|for|print)\b", s):
        return False
    try:
        ast.parse(s)
        return True
    except SyntaxError:
        return False


# ---------------------------------------------------------------------------
# one function end to end (translator injected, so tests run without a model)
# ---------------------------------------------------------------------------

def non_literal_bytes(src: str) -> bytes:
    data = src.encode("utf-8")
    lit = python_literal_byte_mask(data)
    return bytes(c for c, l in zip(data, lit) if not l)


def translate_function(src: str, translate: Callable[[list[str]], list[str]]) -> tuple[str | None, str, dict]:
    """Returns (new source or None, reason, stats)."""
    segs, why = find_segments(src)
    if why:
        return None, why, {}
    if not any(s["kind"] == "doc" for s in segs):
        return None, "no_prose", {}
    names = param_names(ast.parse(src).body[0])  # type: ignore[arg-type]
    masked = [protect(s["text"], names) for s in segs]
    outs = translate([m for m, _ in masked])
    new = src
    for s, (_, vals), out in sorted(zip(segs, masked, outs), key=lambda z: -z[0]["start"]):
        out = " ".join(out.split())  # one line; indentation comes from the original line start
        txt = restore(out, vals)
        if txt is None:
            return None, "placeholder", {}
        if not txt or "\\" in txt or (s["kind"] == "doc" and _breaks_literal(txt, s)):
            return None, "unsafe_text", {}
        new = new[: s["start"]] + txt + new[s["end"]:]
    try:
        tree = ast.parse(new)
    except SyntaxError:
        return None, "parse_after", {}
    # measured on the whole finished docstring: English kept on purpose (fields, :type, doctests) counts too
    ratio = thai_share(ast.get_docstring(tree.body[0]) or "")
    if ratio < 0.5:
        return None, "not_thai", {}
    if non_literal_bytes(new) != non_literal_bytes(src):
        return None, "code_changed", {}
    return new, "ok", {"segments": len(segs), "thai_ratio": round(ratio, 3)}


def thai_share(s: str) -> float:
    """Thai letters / all letters (Thai + Latin); 0.0 when there are none."""
    letters = LETTER.findall(s)
    return sum(bool(THAI.match(c)) for c in letters) / len(letters) if letters else 0.0


# ---------------------------------------------------------------------------
# source functions + leakage guard
# ---------------------------------------------------------------------------

def iter_functions(docs: Iterable[tuple[int, str]], max_per_doc: int = 3):
    """(key, name, source) for top-level ASCII functions with a docstring, 4..60 lines."""
    for di, text in docs:
        if not text.isascii():
            continue  # ast offsets are UTF-8 bytes: keep char == byte
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError):
            continue
        lines = text.splitlines(keepends=True)
        n = 0
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or ast.get_docstring(node) is None:
                continue
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            src = "".join(lines[start - 1: node.end_lineno])
            if not 4 <= src.count("\n") <= 60 or len(ast.get_docstring(node)) < 20:
                continue
            yield f"{di}:{node.name}:{node.lineno}", node.name, src
            n += 1
            if n >= max_per_doc:
                break


def _code_tokens(src: str) -> list[str]:
    try:
        return [t.string for t in tokenize.generate_tokens(io.StringIO(src).readline)
                if t.type in (tokenize.NAME, tokenize.OP, tokenize.NUMBER)]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return []


def load_eval_guard(paths: list[Path], n: int = 8) -> tuple[set[str], set[tuple[str, ...]]]:
    names: set[str] = set()
    grams: set[tuple[str, ...]] = set()
    for p in paths:
        for line in p.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            r = json.loads(line)
            code = (r.get("prompt", "") + r.get("canonical_solution", "")) if "canonical_solution" in r else r.get("reference", "")
            if r.get("entry_point"):
                names.add(r["entry_point"])
            names.update(re.findall(r"^\s*def\s+(\w+)", code, re.M))
            toks = _code_tokens(code)
            grams.update(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))
    return names, grams


def leaks(name: str, src: str, guard: tuple[set[str], set[tuple[str, ...]]], n: int = 8) -> bool:
    names, grams = guard
    if name in names:
        return True
    toks = _code_tokens(src)
    return any(tuple(toks[i:i + n]) in grams for i in range(len(toks) - n + 1))


# ---------------------------------------------------------------------------
# translator
# ---------------------------------------------------------------------------

class TyphoonTranslator:
    def __init__(self, model_id: str, device: str | None = None, batch_size: int = 16, max_new_tokens: int = 768):
        import torch
        # this repo's kernels/ package shadows HF's `kernels`, which transformers imports lazily (also inside
        # from_pretrained): hide the repo root while loading. Nothing in this script uses the repo's kernels/.
        root, saved = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), list(sys.path)
        sys.path[:] = [q for q in sys.path if os.path.abspath(q or ".") != root]
        sys.modules.pop("kernels", None)
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.torch = torch
            self.tok = AutoTokenizer.from_pretrained(model_id)
            dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
            dtype = (torch.bfloat16 if dev == "cuda" and torch.cuda.is_bf16_supported()
                     else (torch.float16 if dev == "cuda" else torch.float32))
            self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(dev).eval()
        finally:
            sys.path[:] = saved
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.dev, self.bs, self.max_new = dev, batch_size, max_new_tokens
        self.cache: dict[str, str] = {}

    def __call__(self, texts: list[str]) -> list[str]:
        todo = sorted({t for t in texts if t not in self.cache}, key=len)
        for i in range(0, len(todo), self.bs):
            chunk = todo[i:i + self.bs]
            prompts = [self.tok.apply_chat_template([{"role": "user", "content": (PROMPT if PH_RE.search(t) else PROMPT_PLAIN).format(text=t)}],
                                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
                       for t in chunk]
            enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
            longest = max(len(self.tok(t, add_special_tokens=False).input_ids) for t in chunk)
            with self.torch.inference_mode():
                out = self.model.generate(**enc, max_new_tokens=min(self.max_new, 3 * longest + 64), do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            for t, row in zip(chunk, out[:, enc.input_ids.shape[1]:]):
                s = self.tok.decode(row, skip_special_tokens=True)
                self.cache[t] = re.sub(r"<think>.*?</think>", "", s, flags=re.S).strip()
        return [self.cache[t] for t in texts]


# ---------------------------------------------------------------------------
# main: resumable, checkpointed
# ---------------------------------------------------------------------------

def _drop_partial_tail(p: Path) -> None:
    """Cut a half-written last line (buffered write killed mid-line) so appended rows start on a new line."""
    if not p.exists():
        return
    data = p.read_bytes()
    if data and not data.endswith(b"\n"):
        with open(p, "r+b") as f:
            f.truncate(data.rfind(b"\n") + 1)  # no newline at all -> 0: the only line was partial


def _read_keys(p: Path) -> tuple[set[str], int]:
    keys, n = set(), 0
    if p.exists():
        for line in p.read_text(encoding="utf-8").split("\n"):
            try:
                keys.add(json.loads(line)["key"])
                n += 1
            except (ValueError, KeyError):
                pass  # a half-written last line after a crash
    return keys, n


def _docs(args):
    if args.input_jsonl:
        for i, line in enumerate(open(args.input_jsonl, encoding="utf-8")):
            if line.strip():
                yield i, json.loads(line)[args.text_field]
        return
    from datasets import load_dataset
    ds = load_dataset(args.dataset, split=args.split, streaming=True)
    if args.shuffle_buffer:
        ds = ds.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)
    for i, r in enumerate(ds):
        yield i, r[args.text_field]


def _one_line(s: str) -> str:
    return " ".join(s.split())


def _thai_line(s: str) -> str | None:
    """A docstring/comment line as plain Thai prose (Markdown/list/header marks stripped), or None if it is
    not mostly Thai (field definitions, rule lines, code)."""
    s = _one_line(re.sub(r"^\s*(?:#+|[-*+]|\d+[.)])\s+", "", s))
    return s if thai_share(s) >= 0.5 else None


def sft_row(text: str) -> dict | None:
    """A translated function -> {"prompt","think","answer"} in the thai_python_think_sft.jsonl format, or None.

    prompt = signature + first docstring paragraph; think = the Thai comments in code order (the steps of the
    logic), else the mostly-Thai lines of the rest of the docstring; answer = the whole function in a python fence."""
    fn = ast.parse(text).body[0]
    doc = ast.get_docstring(fn) or ""
    paras = [p for p in re.split(r"\n\s*\n", doc) if p.strip()]
    first = _thai_line(paras[0]) if paras else None
    if not first:
        return None
    comments = [c for t in tokenize.generate_tokens(io.StringIO(text).readline)
                if t.type == tokenize.COMMENT and (c := _thai_line(t.string.lstrip("#")))]
    # section headers ("Args:", "Returns" -> "คืนค่า") are one short word, or end with a colon
    rest = [ln for p in paras[1:] for line in p.split("\n")
            if (ln := _thai_line(line)) and not ln.endswith(":") and (" " in ln or len(ln) >= 16)]
    steps = comments if len(comments) >= 2 else rest
    if len(THAI.findall(" ".join(steps))) < 20:
        return None
    sig = f"{fn.name}({', '.join(a.arg for a in fn.args.args)})"
    return {"prompt": f"เขียนฟังก์ชัน {sig} ที่{first}", "think": " ".join(steps),
            "answer": f"```python\n{text.rstrip()}\n```"}


def split_pretrain_sft(rows: list[dict], sft_n: int) -> tuple[list[dict], list[dict]]:
    """Fixed split by key hash: up to sft_n rows that make an SFT row go to SFT, every other row to pretrain."""
    import hashlib
    order = sorted(rows, key=lambda r: hashlib.sha1(r["key"].encode()).hexdigest())
    pretrain, sft = [], []
    for r in order:
        s = sft_row(r["text"]) if len(sft) < sft_n else None
        if s:
            sft.append({"key": r["key"], **s})
        else:
            pretrain.append({"key": r["key"], "text": r["text"]})
    return pretrain, sft


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=int, default=10000, help="stop after this many kept functions")
    ap.add_argument("--dataset", default="codeparrot/codeparrot-clean-valid")
    ap.add_argument("--split", default="train")
    ap.add_argument("--text-field", default="content")
    ap.add_argument("--input-jsonl", default=None, help="local JSONL instead of the HF dataset")
    ap.add_argument("--shuffle-buffer", type=int, default=0, help="streaming shuffle buffer (random sample); 0 = in order")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="typhoon-ai/typhoon-translate1.5-4b")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=16, help="segments per generate() call")
    ap.add_argument("--functions-per-step", type=int, default=16)
    ap.add_argument("--flush-every", type=int, default=100, help="fsync both output files every N functions")
    ap.add_argument("--exclude", nargs="*", default=["eval_data/humaneval_th/humaneval_th.jsonl", "eval_data/thai_code_pass1.jsonl"])
    ap.add_argument("--review-md", default=None, help="write original vs Thai side by side for reading")
    ap.add_argument("--split-sft", type=int, default=None, metavar="N",
                    help="no translation: split the finished --out into N SFT rows (--sft-out) and the rest (--pretrain-out)")
    ap.add_argument("--sft-out", default=None)
    ap.add_argument("--pretrain-out", default=None)
    args = ap.parse_args()

    out_p = Path(args.out)
    if args.split_sft is not None:
        if not (args.sft_out and args.pretrain_out):
            ap.error("--split-sft needs --sft-out and --pretrain-out")
        rows = [json.loads(l) for l in out_p.read_text(encoding="utf-8").split("\n") if l.strip()]
        pretrain, sft = split_pretrain_sft(rows, args.split_sft)
        for path, part in ((args.sft_out, sft), (args.pretrain_out, pretrain)):
            Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
        print(f"{len(rows)} rows -> sft {len(sft)} ({args.sft_out}), pretrain {len(pretrain)} ({args.pretrain_out})")
        if len(sft) < args.split_sft:
            print(f"warning: only {len(sft)} rows have a Thai first paragraph and Thai steps (asked {args.split_sft})")
        return
    rej_p = out_p.with_name(out_p.name + ".rejects.jsonl")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    for p in (out_p, rej_p):
        _drop_partial_tail(p)
    done_keys, kept = _read_keys(out_p)
    rej_keys, _ = _read_keys(rej_p)
    seen = done_keys | rej_keys
    print(f"resume: {kept} kept, {len(rej_keys)} rejected already")
    guard = load_eval_guard([Path(p) for p in args.exclude if Path(p).exists()])
    tr = TyphoonTranslator(args.model, args.device, args.batch_size)

    fo, fr = open(out_p, "a", encoding="utf-8"), open(rej_p, "a", encoding="utf-8")
    reasons: dict[str, int] = {}
    t_total, n_trans, since_flush = 0.0, 0, 0

    def flush():
        for f in (fo, fr):
            f.flush()
            os.fsync(f.fileno())

    pending: list[tuple[str, str, str]] = []

    def run(batch):
        nonlocal kept, t_total, n_trans, since_flush
        # translate all segments of the batch in one go (fewer, fuller generate() calls)
        segs_all = []
        for _, _, src in batch:
            segs, why = find_segments(src)
            if not why:
                names = param_names(ast.parse(src).body[0])
                segs_all += [protect(s["text"], names)[0] for s in segs]
        t0 = time.perf_counter()
        tr(segs_all)  # fills the cache; translate_function below reads from it
        t_total += time.perf_counter() - t0
        for key, name, src in batch:
            new, why, st = translate_function(src, tr)
            reasons[why] = reasons.get(why, 0) + 1
            if new is None:
                fr.write(json.dumps({"key": key, "name": name, "reason": why}) + "\n")
            else:
                fo.write(json.dumps({"key": key, "name": name, "text": new, "original": src, **st}, ensure_ascii=False) + "\n")
                kept += 1
            n_trans += 1
            since_flush += 1
        if since_flush >= args.flush_every:
            flush()
            since_flush = 0
        print(f"kept {kept}/{args.target} | tried {n_trans} | {t_total / max(1, n_trans):.2f}s per function | {reasons}", flush=True)

    try:
        for key, name, src in iter_functions(_docs(args)):
            if kept >= args.target:
                break
            if key in seen:
                continue
            if leaks(name, src, guard):
                fr.write(json.dumps({"key": key, "name": name, "reason": "eval_leak"}) + "\n")
                reasons["eval_leak"] = reasons.get("eval_leak", 0) + 1
                continue
            pending.append((key, name, src))
            if len(pending) >= args.functions_per_step:  # may overshoot --target by < one step
                run(pending)
                pending = []
        if pending and kept < args.target:
            run(pending)
    finally:
        flush()
        fo.close()
        fr.close()

    per_kept = t_total / max(1, sum(v for k, v in reasons.items() if k == "ok"))
    print(f"\nreasons: {reasons}")
    print(f"translate time {t_total:.0f}s | {t_total / max(1, n_trans):.2f}s per tried function | "
          f"{per_kept:.2f}s per kept function -> 10k kept ~ {per_kept * 10000 / 3600:.1f} h on this device")
    if args.review_md:
        rows = [json.loads(l) for l in out_p.read_text(encoding="utf-8").split("\n") if l.strip()]
        md = [f"# Thai docstring sample ({len(rows)} rows)\n"]
        for r in rows:
            md += [f"## {r['key']}\n", "```python", r["original"].rstrip(), "```", "```python", r["text"].rstrip(), "```\n"]
        Path(args.review_md).write_text("\n".join(md), encoding="utf-8")
        print(f"review: {args.review_md}")


if __name__ == "__main__":
    main()
