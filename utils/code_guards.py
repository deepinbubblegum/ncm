"""Training-free Python code decoding guards and prompt-doctest reranking."""

from __future__ import annotations

import ast
import builtins
import doctest
import io
import keyword
import re
import tokenize
from collections import Counter
from typing import Iterable, Sequence

import torch

_BUILTIN_NAMES = frozenset(dir(builtins))
_KEYWORDS = frozenset(keyword.kwlist)
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_FORBIDDEN_CODE_TAGS = ("<|think|>", "<|/think|>", "<|answer|>", "<|/answer|>")


def mask_forbidden_code_tags(
    logits: torch.Tensor,
    pre_tokenizer,
    tags: Sequence[str] = _FORBIDDEN_CODE_TAGS,
) -> torch.Tensor:
    """Mask non-EOS structural tags in decoder logits before token selection (in-place clone)."""
    st_ids = getattr(pre_tokenizer, "special_token_ids", None) or {}
    vocab = getattr(pre_tokenizer, "vocab", None) or {}
    ban_ids: list[int] = []
    tag_set = set(tags)
    for k, tid in st_ids.items():
        raw = vocab.get(int(tid), b"")
        s = raw.decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else str(raw)
        if s in tag_set or k in ("think_start", "think_end", "answer_start", "answer_end"):
            ban_ids.append(int(tid))
    if not ban_ids:
        return logits
    out = logits.clone()
    valid_ids = [i for i in set(ban_ids) if 0 <= i < out.size(-1)]
    if valid_ids:
        out[..., valid_ids] = float("-inf")
    return out


def _strip_code_fence(text: str) -> str:
    """Extract inner code block if wrapped in markdown fences; otherwise return text as-is."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else text


def select_valid_eos_prefix(
    tokens: torch.Tensor,
    eos_id: int,
    decode_fn,
) -> list[str]:
    """For parallel-decoded NCM outputs, try successive EOS cut points and pick the first valid Python AST."""
    results: list[str] = []
    B = tokens.size(0)
    for b in range(B):
        row = tokens[b].tolist()
        eos_positions = [i for i, t in enumerate(row) if t == int(eos_id)]
        if not eos_positions:
            results.append(decode_fn(row))
            continue
        chosen = None
        for pos in eos_positions:
            text = decode_fn(row[:pos])
            code = _strip_code_fence(text)
            if not code.strip():
                continue
            try:
                ast.parse(code)
                chosen = text
                break
            except SyntaxError:
                continue
        results.append(chosen if chosen is not None else decode_fn(row[:eos_positions[0]]))
    return results


def guard_eos_with_ast(
    base_logits: torch.Tensor,
    tokens: torch.Tensor,
    eos_id: int,
    decode_fn,
) -> torch.Tensor:
    """Keep the earliest EOS cut point whose decoded prefix parses cleanly (fallback: first EOS)."""
    out = tokens.clone()
    B, T = out.shape
    for b in range(B):
        eos_positions = (out[b] == int(eos_id)).nonzero(as_tuple=False).flatten().tolist()
        if len(eos_positions) <= 1:
            continue
        for pos in eos_positions:
            code = _strip_code_fence(decode_fn(out[b, :pos].tolist()))
            if not code.strip():
                continue
            try:
                ast.parse(code)
                # Keep this valid EOS cut point and clear earlier spurious EOS tokens only if needed.
                if pos > eos_positions[0]:
                    row_logits = base_logits[b, :pos].clone()
                    row_logits[:, int(eos_id)] = float("-inf")
                    for ep in eos_positions:
                        if ep < pos:
                            out[b, ep] = int(row_logits[ep].argmax().item())
                break
            except SyntaxError:
                continue
    return out


def _extract_prompt_identifiers(prompt: str) -> set[str]:
    return {m.group(0) for m in _IDENT_RE.finditer(prompt or "") if m.group(0) not in _KEYWORDS}


def _collect_target_names(node: ast.AST, out: set[str]) -> None:
    if isinstance(node, ast.Name):
        out.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            _collect_target_names(elt, out)
    elif isinstance(node, ast.Starred):
        _collect_target_names(node.value, out)


def _analyze_function_scope(fn: ast.FunctionDef | ast.AsyncFunctionDef, module_defined: set[str], prompt_idents: set[str]):
    """Collect defined, used (Load), and undefined identifiers within a single function."""
    defined: set[str] = set(module_defined)
    local_defined: Counter[str] = Counter()
    arg_names: set[str] = set()

    args = fn.args
    for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
        arg_names.add(a.arg)
        defined.add(a.arg)
        local_defined[a.arg] += 1
    if args.vararg is not None:
        arg_names.add(args.vararg.arg)
        defined.add(args.vararg.arg)
        local_defined[args.vararg.arg] += 1
    if args.kwarg is not None:
        arg_names.add(args.kwarg.arg)
        defined.add(args.kwarg.arg)
        local_defined[args.kwarg.arg] += 1

    # Walk body without descending into nested FunctionDef/ClassDef internals.
    load_counts: Counter[str] = Counter()
    store_counts: Counter[str] = Counter()
    comp_targets: set[str] = set()

    def _visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
            local_defined[node.name] += 1
            return
        if isinstance(node, ast.Lambda):
            lam_args = set()
            for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                lam_args.add(a.arg)
            if node.args.vararg:
                lam_args.add(node.args.vararg.arg)
            if node.args.kwarg:
                lam_args.add(node.args.kwarg.arg)
            comp_targets.update(lam_args)
            _visit(node.body)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for gen in node.generators:
                _collect_target_names(gen.target, comp_targets)
                _visit(gen.iter)
                for ifc in gen.ifs:
                    _visit(ifc)
            if isinstance(node, ast.DictComp):
                _visit(node.key)
                _visit(node.value)
            else:
                _visit(node.elt)
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                defined.add(name)
                local_defined[name] += 1
            return
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    continue
                name = alias.asname or alias.name
                defined.add(name)
                local_defined[name] += 1
            return
        if isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
            local_defined[node.name] += 1
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            for nm in node.names:
                defined.add(nm)
            return
        if isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name):
                load_counts[node.target.id] += 1
            else:
                _visit(node.target)
            _visit(node.value)
            return
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                defined.add(node.id)
                local_defined[node.id] += 1
                store_counts[node.id] += 1
            elif isinstance(node.ctx, ast.Load):
                load_counts[node.id] += 1
            return
        if isinstance(node, ast.Attribute):
            _visit(node.value)
            return
        if isinstance(node, ast.keyword):
            _visit(node.value)
            return
        for child in ast.iter_child_nodes(node):
            _visit(child)

    for stmt in fn.body:
        _visit(stmt)

    all_known = defined | comp_targets | _BUILTIN_NAMES | _KEYWORDS | prompt_idents
    undef = {name for name in load_counts if name not in all_known}
    # Unused locals: locally stored (not args imported from prompt) and never loaded in this function.
    unused = {
        name for name in local_defined
        if load_counts.get(name, 0) == 0 and name not in arg_names and name not in _BUILTIN_NAMES
    }
    return undef, unused, load_counts, store_counts, defined


def _collect_module_defined(tree: ast.Module) -> set[str]:
    mod_def: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            mod_def.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                mod_def.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    mod_def.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                _collect_target_names(t, mod_def)
        elif isinstance(node, ast.AnnAssign):
            _collect_target_names(node.target, mod_def)
    return mod_def


def _count_total_undefined(tree: ast.Module, prompt_idents: set[str]) -> int:
    mod_def = _collect_module_defined(tree)
    total = 0
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            undef, *_ = _analyze_function_scope(node, mod_def, prompt_idents)
            total += len(undef)
    return total


def _token_rename_identifiers(code: str, mapping: dict[str, str]) -> str:
    """Safely rename bare NAME tokens (never attributes after '.', keyword args, strings, or comments)."""
    if not mapping:
        return code
    toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
    replacements: list[tuple[tuple[int, int], tuple[int, int], str]] = []
    for i, tok in enumerate(toks):
        if tok.type != tokenize.NAME or tok.string not in mapping:
            continue
        prev = next((toks[j] for j in range(i - 1, -1, -1) if toks[j].type not in (tokenize.NL, tokenize.COMMENT)), None)
        nxt = next((toks[j] for j in range(i + 1, len(toks)) if toks[j].type not in (tokenize.NL, tokenize.COMMENT)), None)
        # Never rename attributes (x.foo).
        if prev is not None and prev.string == ".":
            continue
        # Never rename keyword argument names (fn(foo=1)) unless it's def/class header.
        if nxt is not None and nxt.string == "=" and not (prev is not None and prev.string in (",", "(") and any(t.string == "def" for t in toks[max(0, i - 10):i])):
            # Skip keyword args in calls conservatively whenever followed by single '='.
            if prev is None or prev.string in ("(", ","):
                # Inside a call, skip; at statement start (indent/newline) it's a normal assignment!
                if prev is not None and prev.string in ("(", ","):
                    continue
        replacements.append((tok.start, tok.end, mapping[tok.string]))

    if not replacements:
        return code
    lines = code.splitlines(keepends=True)
    # Apply right-to-left so coordinates stay valid.
    for (srow, scol), (erow, ecol), new_name in reversed(replacements):
        if srow == erow:
            line = lines[srow - 1]
            lines[srow - 1] = line[:scol] + new_name + line[ecol:]
    return "".join(lines)


def _token_rename_def_name(code: str, old_name: str, new_name: str) -> str:
    toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
    lines = code.splitlines(keepends=True)
    for i in range(len(toks) - 1):
        if toks[i].type == tokenize.NAME and toks[i].string == "def":
            nxt = toks[i + 1]
            if nxt.type == tokenize.NAME and nxt.string == old_name:
                srow, scol = nxt.start
                erow, ecol = nxt.end
                if srow == erow:
                    line = lines[srow - 1]
                    lines[srow - 1] = line[:scol] + new_name + line[ecol:]
                break
    return "".join(lines)


def repair_python_identifiers(
    code: str,
    prompt: str = "",
    entry_point: str | None = None,
) -> tuple[str, list[str]]:
    """Conservative AST-verified identifier repair. Never modifies valid, clean Python code.

    Returns (repaired_code, list_of_applied_fixes). Reverts on any parse error or non-improvement.
    """
    if not code or not code.strip():
        return code, []
    try:
        orig_tree = ast.parse(code)
    except SyntaxError:
        return code, []

    prompt_idents = _extract_prompt_identifiers(prompt)
    # Treat prompt identifiers conservatively: exclude them from "undefined" so valid prompt references aren't flagged.
    orig_undef_count = _count_total_undefined(orig_tree, prompt_idents)
    fixes: list[str] = []
    candidate = code

    top_defs = [n for n in orig_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    # Rule 3: Single top-level def whose name differs from expected entry_point.
    if entry_point and len(top_defs) == 1 and top_defs[0].name != entry_point:
        renamed = _token_rename_def_name(candidate, top_defs[0].name, entry_point)
        try:
            ast.parse(renamed)
            fixes.append(f"rename_def:{top_defs[0].name}->{entry_point}")
            candidate = renamed
            orig_tree = ast.parse(candidate)
            top_defs = [n for n in orig_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        except SyntaxError:
            pass

    if orig_undef_count == 0 and not fixes:
        return code, []

    # Rule 4: Exact 1-to-1 undefined <-> unused local variable repair per function.
    mod_def = _collect_module_defined(orig_tree)
    rename_map: dict[str, str] = {}
    for fn in top_defs:
        undef, unused, load_counts, store_counts, _ = _analyze_function_scope(fn, mod_def, prompt_idents)
        if len(undef) == 1 and len(unused) == 1:
            u_name = next(iter(undef))
            d_name = next(iter(unused))
            if u_name in _BUILTIN_NAMES or d_name in _BUILTIN_NAMES or u_name == d_name:
                continue
            u_cnt = load_counts.get(u_name, 0)
            d_cnt = store_counts.get(d_name, 0)
            if u_cnt > d_cnt:
                rename_map[d_name] = u_name
                fixes.append(f"rename_var:{d_name}->{u_name}")
            elif d_cnt > u_cnt:
                rename_map[u_name] = d_name
                fixes.append(f"rename_var:{u_name}->{d_name}")
            # On exact tie, do nothing (conservative).

    if rename_map:
        try:
            patched = _token_rename_identifiers(candidate, rename_map)
            new_tree = ast.parse(patched)
            new_undef_count = _count_total_undefined(new_tree, prompt_idents)
            if new_undef_count < orig_undef_count:
                candidate = patched
            else:
                # Revert variable renames if undefined count didn't strictly decrease.
                fixes = [f for f in fixes if not f.startswith("rename_var:")]
        except (SyntaxError, tokenize.TokenError):
            fixes = [f for f in fixes if not f.startswith("rename_var:")]

    return candidate, fixes


def extract_prompt_doctests(prompt: str) -> list[tuple[str, str]]:
    """Extract (expr, expected) pairs from Python >>> doctest lines inside the prompt ONLY."""
    if not prompt or ">>>" not in prompt:
        return []
    text = prompt
    # Prefer extracting the function docstring via AST so closing triple-quotes are excluded.
    try:
        tree = ast.parse(prompt.rstrip() + "\n    pass\n")
        docs = [ast.get_docstring(n) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        docs = [d for d in docs if d and ">>>" in d]
        if docs:
            text = "\n\n".join(docs)
    except SyntaxError:
        pass
    parser = doctest.DocTestParser()
    pairs: list[tuple[str, str]] = []
    try:
        examples = parser.get_examples(text)
    except ValueError:
        return []
    for ex in examples:
        src = ex.source.strip()
        want_lines = [ln for ln in ex.want.splitlines() if ln.strip() not in ('"""', "'''")]
        want = "\n".join(want_lines).strip()
        if src and want:
            pairs.append((src, want))
    return pairs


def count_prompt_doctests_passed(code: str, prompt: str, entry_point: str | None = None,
                                 timeout_s: float = 2.0) -> tuple[int, int]:
    """Run prompt doctests against a candidate in an isolated subprocess. Returns (passed, total)."""
    examples = extract_prompt_doctests(prompt)
    if not examples:
        return 0, 0
    # Candidate code runs in a subprocess with a timeout: `exit()` or `while True:` in model output must not
    # kill or hang the evaluation. Multi-line examples cannot be one assert line and count as not passed.
    from scripts.eval_thai_code import run_partial_asserts
    asserts = [f"assert ({src}) == ({want})" for src, want in examples if "\n" not in src and "\n" not in want]
    if not asserts:
        return 0, len(examples)
    passed, _, _ = run_partial_asserts(code, "\n".join(asserts), timeout_s=timeout_s)
    return passed, len(examples)


def rerank_code_candidates(
    candidates: Iterable[str],
    prompt: str = "",
    entry_point: str | None = None,
    logprobs: Sequence[float] | None = None,
) -> tuple[int, str, dict]:
    """Rerank N candidates by (parses, has_entry_point, prompt_doctests_passed, logprob).

    Never touches hidden unit tests.
    """
    cand_list = list(candidates)
    if not cand_list:
        return 0, "", {"parses": False, "has_entry_point": False, "doctests": (0, 0)}

    best_idx = 0
    best_key = (-1, -1, -1, float("-inf"))
    best_meta: dict = {}
    for i, code in enumerate(cand_list):
        parses = False
        has_ep = False
        try:
            tree = ast.parse(code)
            parses = True
            if entry_point:
                has_ep = any(
                    isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == entry_point
                    for n in tree.body
                )
        except SyntaxError:
            pass
        dt_pass, dt_tot = count_prompt_doctests_passed(code, prompt, entry_point) if parses else (0, 0)
        lp = float(logprobs[i]) if (logprobs is not None and i < len(logprobs)) else 0.0
        key = (1 if parses else 0, 1 if has_ep else 0, dt_pass, lp)
        if key > best_key:
            best_key = key
            best_idx = i
            best_meta = {
                "parses": parses,
                "has_entry_point": has_ep,
                "doctests": (dt_pass, dt_tot),
                "logprob": lp,
            }
    return best_idx, cand_list[best_idx], best_meta


# ---------------------------------------------------------------------------
# Script guard (v4.1): no Thai tokens in the code part of a Python window.
# The generator predicts VQ codes; Thai text only appears when the VQ-VAE decoder turns the latent into BPE
# logits, so the guard works on those logits before token picking. Thai stays allowed inside strings and
# comments (docstrings), in the Thai CoT / prompt / Markdown prose of SFT windows, and in any window that does
# not look like Python.
# ---------------------------------------------------------------------------

_CODE_LINE_RE = re.compile(
    r"^\s*(def|class)\s+\w+.*:\s*$"
    r"|^\s*(import|from)\s+[\w.]+"
    r"|^\s*return\b"
    r"|^\s+(if|elif|else|for|while|with|try|except|finally)\b.*:\s*$"
)
MIN_CODE_LINES = 3  # a 512-token Python window has far more; Thai/English prose has none of these line shapes


def thai_token_mask(pre_tokenizer, vocab_size: int) -> torch.Tensor:
    """[vocab_size] bool, True = BPE token that holds a Thai character or the lead bytes of one (E0 B8 / E0 B9).

    shortcut: tokens made only of UTF-8 continuation bytes are not masked (cannot tell Thai from other scripts);
    count what still leaks before widening this."""
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    for tid, raw in (getattr(pre_tokenizer, "vocab", None) or {}).items():
        if not 0 <= int(tid) < vocab_size or not isinstance(raw, (bytes, bytearray)):
            continue
        raw = bytes(raw)
        if (b"\xe0\xb8" in raw or b"\xe0\xb9" in raw or raw.endswith(b"\xe0")
                or any("\u0e00" <= ch <= "\u0e7f" for ch in raw.decode("utf-8", errors="ignore"))):
            mask[int(tid)] = True
    return mask


def _scan_literals(data: bytes) -> list[bool]:
    out = [False] * len(data)
    i, n = 0, len(data)
    while i < n:
        c = data[i]
        if c == 0x23:  # '#': comment to end of line
            j = data.find(b"\n", i)
            j = n if j < 0 else j
            out[i:j] = [True] * (j - i)
            i = j
        elif c in (0x22, 0x27):  # quote
            q = data[i:i + 3]
            if q in (b'"""', b"'''"):
                j = data.find(q, i + 3)
                j = n if j < 0 else j + 3
            else:
                j = i + 1
                while j < n and data[j] != c and data[j] != 0x0A:
                    j += 2 if data[j] == 0x5C else 1
                j = min(n, j + 1) if j < n and data[j] == c else j  # unterminated: ends at the newline
            out[i:j] = [True] * (j - i)
            i = j
        else:
            i += 1
    return out


def _code_line_count(data: bytes, lit: Sequence[bool]) -> int:
    hits, pos = 0, 0
    for line in data.split(b"\n"):
        if pos < len(lit) and not lit[pos] and _CODE_LINE_RE.match(line.decode("utf-8", errors="ignore")):
            hits += 1
        pos += len(line) + 1
    return hits


def python_literal_byte_mask(data: bytes) -> list[bool]:
    """Per byte: True inside a Python string or comment, delimiters included.

    A small scanner instead of `tokenize`, which gives up on the broken code a draft often is. Quotes, `#`,
    `\\` and newlines are ASCII and never occur inside a multi-byte UTF-8 sequence, so bytes are safe to scan.
    A window may start inside a docstring: then the scan is also tried from after the first triple quote, and
    the reading with more Python-shaped lines outside literals wins."""
    best = _scan_literals(data)
    cuts = [k for k in (data.find(b'"""'), data.find(b"'''")) if k >= 0]
    if cuts:
        k = min(cuts) + 3
        alt = [True] * k + _scan_literals(data[k:])
        if _code_line_count(data, alt) > _code_line_count(data, best):
            best = alt
    return best


_PROSE_SPANS = ((b"<|think|>", b"<|/think|>"), (b"<|user|>", b"<|assistant|>"))
_CHAT_TAGS = (b"<|think|>", b"<|/think|>", b"<|answer|>", b"<|/answer|>", b"<|user|>", b"<|assistant|>")
_FENCE_RE = re.compile(rb"(?:^|(?<=\|>))[ \t]*```", re.M)  # at a line start, or right after a chat tag


def prose_byte_mask(data: bytes) -> list[bool]:
    """Per byte: True in prose of an SFT window, where Thai is always allowed: the Thai CoT
    (`<|think|>…<|/think|>`), the prompt (`<|user|>…<|assistant|>`) and, in a window with chat tags,
    Markdown outside ``` fences. A window that starts inside one of them (close tag first) counts from byte 0.

    shortcut: fences are honoured only next to chat tags, because a plain .py file can hold ``` lines in a
    docstring; an SFT answer cut off from all its tags is guarded like plain code."""
    n = len(data)
    out = [False] * n
    for a, b in _PROSE_SPANS:
        first_a, first_b = data.find(a), data.find(b)
        if first_b >= 0 and (first_a < 0 or first_b < first_a):
            out[:first_b + len(b)] = [True] * (first_b + len(b))
        i = 0
        while (s := data.find(a, i)) >= 0:
            e = data.find(b, s + len(a))
            e = n if e < 0 else e + len(b)
            out[s:e] = [True] * (e - s)
            i = e
    if any(t in data for t in _CHAT_TAGS):
        # fences inside the CoT/prompt are examples in prose: they must not flip the answer's code blocks
        fences = [m.start() for m in _FENCE_RE.finditer(data) if not out[m.start()]]
        if fences:
            def eol(k):
                e = data.find(b"\n", k)
                return n if e < 0 else e + 1
            info = re.match(rb"[ \t]*```([^\n<]*)", data[fences[0]:]).group(1).strip()  # "python", or b"" if bare
            # a bare first fence with Python-shaped lines before it closes a block the window opened inside of;
            # anything else (a ```python opener, or a bare opener after prose) opens one
            inside = not info and _code_line_count(data[:fences[0]], out[:fences[0]]) >= 2
            start = 0
            for f in fences + [n]:
                if not inside:
                    out[start:f] = [True] * (f - start)
                end = eol(f)
                out[f:end] = [True] * (end - f)  # the fence line itself
                inside, start = not inside, end
    return out


def guard_byte_mask(data: bytes) -> tuple[list[bool], int]:
    """(per byte True = Thai allowed, Python-shaped lines in code). Allowed = prose, or a string/comment
    of a code span; literals are scanned per code span so quotes in Thai prose cannot shift them."""
    allowed = prose_byte_mask(data)
    lines, i, n = 0, 0, len(data)
    while i < n:
        if allowed[i]:
            i += 1
            continue
        j = i
        while j < n and not allowed[j]:
            j += 1
        seg = data[i:j]
        lit = python_literal_byte_mask(seg)
        allowed[i:j] = lit
        lines += _code_line_count(seg, lit)
        i = j
    return allowed, lines


def looks_like_python(text: str) -> bool:
    """True if the window has at least MIN_CODE_LINES Python-shaped lines outside prose/strings/comments."""
    return guard_byte_mask(text.encode("utf-8"))[1] >= MIN_CODE_LINES


def script_guard_allowed(draft_ids: Sequence[int], pre_tokenizer) -> list[bool] | None:
    """None = not a Python window (no guard). Else per position: True = Thai allowed (prose/string/comment)."""
    vocab = getattr(pre_tokenizer, "vocab", None) or {}
    pieces = [bytes(vocab.get(int(t), b"")) for t in draft_ids]
    data = b"".join(pieces)
    lit, lines = guard_byte_mask(data)
    if lines < MIN_CODE_LINES:
        return None
    allowed, pos = [], 0
    for p in pieces:
        allowed.append(any(lit[pos:pos + len(p)]))
        pos += len(p)
    return allowed


def apply_script_guard(logits: torch.Tensor, pre_tokenizer, thai_mask: torch.Tensor,
                       draft_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Mask Thai tokens at code positions of Python windows. logits [B, L, V]; the draft is the argmax."""
    draft = (logits.argmax(-1) if draft_ids is None else draft_ids).tolist()
    out = None
    V = logits.size(-1)
    ban = thai_mask[:V].to(logits.device)
    for b, row in enumerate(draft):
        allowed = script_guard_allowed(row, pre_tokenizer)
        if allowed is None:
            continue
        code_pos = torch.tensor([not a for a in allowed], dtype=torch.bool, device=logits.device)
        if not code_pos.any():
            continue
        if out is None:
            out = logits.clone()
        out[b] = out[b].masked_fill(code_pos[:, None] & ban[None, :], float("-inf"))
    return logits if out is None else out
