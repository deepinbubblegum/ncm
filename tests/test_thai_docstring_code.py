"""CPU tests for scripts/make_thai_docstring_code.py with a fake translator (no model)."""

import json
import re
import tempfile
import unittest
from pathlib import Path

from scripts.make_thai_docstring_code import (
    _drop_partial_tail, _read_keys, find_segments, iter_functions, leaks, load_eval_guard, non_literal_bytes, protect, restore,
    sft_row, split_pretrain_sft, translate_function,
)

SRC = '''@cache
def merge(data, value, name=None):
    """Merge value into data under name.

    Uses `dict.update` and returns the new size.
        Continuation indented deeper is its own paragraph.

    >>> merge({}, 1, "a")
    1
    """
    # keep the original mapping intact here
    out = dict(data)  # copy first so callers see no change
    # x = data[0]
    out[name] = value
    return len(out)
'''


def fake_thai(texts):
    """Thai words around the placeholders, in reverse order (a translator may move them)."""
    out = []
    for t in texts:
        ph = re.findall(r"<<VAR_\d+>>", t)
        out.append("ข้อความภาษาไทยยาวพอสมควร " + " ".join(reversed(ph)) + " จบ")
    return out


class TestThaiDocstringCode(unittest.TestCase):
    def test_protect_restore(self):
        masked, vals = protect("Merge value into data under name via os.path.join() and `x`.", ["data", "value", "name"])
        self.assertEqual(masked, "Merge <<VAR_0>> into <<VAR_1>> under <<VAR_2>> via <<VAR_3>> and <<VAR_4>>.")
        self.assertEqual(vals, ["value", "data", "name", "os.path.join()", "`x`"])
        self.assertEqual(restore(masked, vals), "Merge value into data under name via os.path.join() and `x`.")
        self.assertIsNone(restore(masked.replace("<<VAR_0>>", ""), vals))                      # dropped
        self.assertIsNone(restore(masked + " <<VAR_0>>", vals))                                # repeated
        self.assertEqual(restore("ไทย <<VAR_0>> <<VAR_7>>", ["x"]), "ไทย x ")                     # invented index dropped
        self.assertEqual(protect("a list of items", ["a"])[1], [])                             # English 'a' stays

    def test_segments_skip_doctest_and_code_comments(self):
        segs, why = find_segments(SRC)
        self.assertIsNone(why)
        texts = [s["text"] for s in segs]
        self.assertIn("Merge value into data under name.", texts)
        self.assertIn("keep the original mapping intact here", texts)
        self.assertIn("copy first so callers see no change", texts)
        self.assertFalse(any(">>>" in t or "merge({}" in t for t in texts))
        self.assertNotIn("x = data[0]", texts)  # commented-out code is not prose

    def test_structure_lines_are_not_merged(self):
        src = (
            'def export(obj, file_name):\n'
            '    """Exports control points as a text file that is\n'
            '    wrapped over two lines.\n\n'
            '    :param obj: a spline geometry object\n'
            '    :param file_name: file name of the text file\n'
            '    :type file_name: str\n'
            '    Args:\n'
            '    - first item of a list\n'
            '    power : np.array of floats\n\n'
            '    ```python\n'
            '    # the example stays English\n'
            '    ```\n'
            '    """\n'
            '    ## Options vector here\n'
            '    return obj\n'
        )
        texts = [s["text"] for s in find_segments(src)[0]]
        self.assertEqual(texts, [
            "Exports control points as a text file that is wrapped over two lines.",
            "a spline geometry object", "file name of the text file", "first item of a list", "Options vector here",
        ])
        new, why, _ = translate_function(src, fake_thai)
        self.assertEqual(why, "ok")
        self.assertIn("    ```python\n    # the example stays English\n    ```\n", new)
        self.assertIn("    power : np.array of floats\n", new)
        self.assertIn("    :param obj: ข้อความ", new)
        self.assertIn("    :type file_name: str\n    Args:\n    - ข้อความ", new)
        self.assertIn("    ## ข้อความ", new)

    def test_translate_keeps_code_indent_quotes(self):
        new, why, st = translate_function(SRC, fake_thai)
        self.assertEqual(why, "ok", why)
        self.assertEqual(non_literal_bytes(new), non_literal_bytes(SRC))
        self.assertIn('    """ข้อความ', new)                       # docstring opens with the same quote + indent
        self.assertIn('\n    >>> merge({}, 1, "a")\n    1\n    """\n', new)  # doctest and close untouched
        self.assertIn("        ข้อความ", new)                      # deeper paragraph keeps its own indent
        self.assertIn("`dict.update`", new)
        self.assertIn("    # ข้อความ", new)
        self.assertIn("  # ข้อความ", new.split("out = dict(data)")[1].split("\n")[0])
        self.assertIn("    # x = data[0]\n", new)
        self.assertGreater(st["thai_ratio"], 0.5)

    def test_rejects(self):
        drop = lambda ts: [re.sub(r"<<VAR_\d+>>", "", "ไทย " + t) for t in ts]
        self.assertEqual(translate_function(SRC, drop)[1], "placeholder")
        english = lambda ts: ts
        self.assertEqual(translate_function(SRC, english)[1], "not_thai")
        quote = lambda ts: [f'ไทยไทยไทย """ {" ".join(re.findall(r"<<VAR_\d+>>", t))}' for t in ts]
        self.assertEqual(translate_function(SRC, quote)[1], "unsafe_text")
        # one translated sentence among long English fields kept on purpose: the docstring is mostly English
        numpy_doc = ('def scale(power, mean_rate):\n    """Scale the power spectrum to rms.\n\n'
                     '    power : np.array of floats with the raw power values per frequency\n'
                     '    mean_rate : float with the mean count rate of the light curve in counts\n'
                     '    """\n    return power * mean_rate\n')
        self.assertEqual(translate_function(numpy_doc, fake_thai)[1], "not_thai")

    def test_iter_functions_and_leak_guard(self):
        doc = "import os\n\n" + SRC + "\n\ndef tiny():\n    return 1\n"
        got = list(iter_functions([(7, doc)]))
        self.assertEqual([(k.split(":")[1], n) for k, n, _ in got], [("merge", "merge")])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ev.jsonl"
            p.write_text(json.dumps({"entry_point": "merge", "prompt": "def merge(a):\n", "canonical_solution": "    return a\n"}) + "\n",
                         encoding="utf-8")
            g = load_eval_guard([p])
            self.assertTrue(leaks("merge", SRC, g))
            self.assertFalse(leaks("other", "def other():\n    return 2\n", g))

    def test_resume_reads_keys_ignores_half_line(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "o.jsonl"
            p.write_text('{"key": "1:a:1"}\n{"key": "2:b:1"}\n{"key": "3:c', encoding="utf-8")
            keys, n = _read_keys(p)
            self.assertEqual((keys, n), ({"1:a:1", "2:b:1"}, 2))

    def test_partial_tail_is_cut_before_append(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "o.jsonl"
            p.write_text('{"key": "1:a:1"}\n{"key": "2:ข', encoding="utf-8")  # killed mid-row, mid-UTF-8 is fine too
            _drop_partial_tail(p)
            with open(p, "a", encoding="utf-8") as f:
                f.write('{"key": "3:c:1"}\n')
            self.assertEqual([json.loads(l)["key"] for l in p.read_text(encoding="utf-8").splitlines()],
                             ["1:a:1", "3:c:1"])
            q = Path(d) / "only.jsonl"
            q.write_text('{"key": "1:a', encoding="utf-8")
            _drop_partial_tail(q)
            self.assertEqual(q.read_bytes(), b"")
            _drop_partial_tail(Path(d) / "missing.jsonl")  # no file: nothing to do

    def test_sft_row_and_split(self):
        th = ('def add(a, b=1):\n    """บวกเลขสองจำนวนเข้าด้วยกัน\n\n    Args:\n        a: ตัวตั้งที่ต้องการบวกเข้าไป\n'
              '    -------\n    """\n    # ตรวจสอบชนิดข้อมูลก่อนเสมอ\n    s = a + b  # รวมค่าทั้งสองเข้าด้วยกัน\n    return s\n')
        row = sft_row(th)
        self.assertEqual(row["prompt"], "เขียนฟังก์ชัน add(a, b) ที่บวกเลขสองจำนวนเข้าด้วยกัน")
        self.assertEqual(row["think"], "ตรวจสอบชนิดข้อมูลก่อนเสมอ รวมค่าทั้งสองเข้าด้วยกัน")  # comments, in order
        self.assertEqual(row["answer"], "```python\n" + th.rstrip() + "\n```")
        one = th.replace("    # ตรวจสอบชนิดข้อมูลก่อนเสมอ\n", "")  # < 2 comments: Thai docstring lines instead
        self.assertEqual(sft_row(one)["think"], "a: ตัวตั้งที่ต้องการบวกเข้าไป")  # no "Args:", no rule line
        self.assertIsNone(sft_row('def f():\n    """Only English here."""\n    return 1\n'))

        rows = [{"key": f"{i}:add:1", "text": th if i % 2 else 'def g():\n    """x"""\n'} for i in range(10)]
        pre, sft = split_pretrain_sft(rows, 3)
        self.assertEqual(len(sft), 3)
        self.assertEqual(len(pre), 7)
        self.assertEqual({r["key"] for r in pre} | {r["key"] for r in sft}, {r["key"] for r in rows})
        self.assertEqual(split_pretrain_sft(list(reversed(rows)), 3), (pre, sft))  # order-independent


if __name__ == "__main__":
    unittest.main()
