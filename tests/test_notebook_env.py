"""CPU tests for utils/notebook_env.py (the Colab/Kaggle notebook helpers)."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path

from utils.notebook_env import amp_and_compile, find_input_roots, latest_step_ckpt, link_inputs


def _copy(src, dst):  # symlinks need admin rights on Windows; a copy shows the same mapping
    shutil.copy2(src, dst)


class TestNotebookEnv(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _file(self, rel, text="x", mtime=None):
        p = self.tmp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        if mtime is not None:
            os.utime(p, (mtime, mtime))
        return p

    def test_amp_and_compile(self):
        self.assertEqual(amp_and_compile((7, 5)), ("fp16", True))   # T4: bf16 only emulated
        self.assertEqual(amp_and_compile((8, 9)), ("bf16", True))   # L4
        self.assertEqual(amp_and_compile((6, 0)), ("fp16", False))  # P100: no Triton

    def test_latest_step_ckpt_is_numeric_not_lexical(self):
        for n in (8000, 10000, 2000):
            self._file(f"gen/generator_step_{n}.pt")
        self._file("gen/generator_best.pt")
        self._file("gen/tokenizer_step_99999.pt")
        self.assertTrue(latest_step_ckpt(self.tmp / "gen", "generator").endswith("generator_step_10000.pt"))
        self.assertEqual(latest_step_ckpt(self.tmp / "empty", "generator"), "")

    def test_find_input_roots(self):
        self._file("in/ds-a/ncm_thai_en_code/outputs_med512_v4/tokenizer/a.pt")
        self._file("in/ds-b/outputs_med512_v4/generator_base/b.pt")  # uploaded without the top folder
        self._file("in/other/readme.txt")
        roots = sorted(p.relative_to(self.tmp / "in").as_posix() for p in find_input_roots(self.tmp / "in"))
        self.assertEqual(roots, ["ds-a/ncm_thai_en_code", "ds-b"])
        self.assertEqual(find_input_roots(self.tmp / "missing"), [])

    def test_link_inputs_newest_wins_and_keeps_existing(self):
        self._file("old/outputs_v4/gen/generator_best.pt", "old", mtime=1_000)
        self._file("old/outputs_v4/tok/tokenizer_best.pt", "tok", mtime=1_000)
        self._file("new/outputs_v4/gen/generator_best.pt", "new", mtime=2_000)
        self._file("dst/outputs_v4/tok/tokenizer_best.pt", "already here")
        made = link_inputs([self.tmp / "new", self.tmp / "old"], self.tmp / "dst", link=_copy)
        self.assertEqual(made, 1)
        self.assertEqual((self.tmp / "dst/outputs_v4/gen/generator_best.pt").read_text(encoding="utf-8"), "new")
        self.assertEqual((self.tmp / "dst/outputs_v4/tok/tokenizer_best.pt").read_text(encoding="utf-8"), "already here")


if __name__ == "__main__":
    unittest.main()
