import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import pythainlp  # noqa: F401
    HAVE_PYTHAINLP = True
except ImportError:
    HAVE_PYTHAINLP = False

from tokenization.bpe_tokenizer import (
    BPETokenizer, THAI_CODE_V3_PRETOKENIZE_PATTERN, mark_thai_words, resolve_pretokenizer, split_at_thai_words,
)

DOCS = [
    "เขียนฟังก์ชัน word_freq(text) เพื่อนับความถี่ของคำในสตริงอินพุต\n",
    "def has_close_elements(numbers, threshold):\n    for idx, elem in enumerate(numbers):\n        return True\n",
    "ตรวจสอบว่าตัวเลขในรายการมีค่ามากกว่าศูนย์หรือไม่ และคืนค่า True หรือ False\n",
    "class __init__Test:\n    x1 = 42\n    snake_case_name = [1, 2, 3]\n",
] * 40
SAMPLES = DOCS[:4] + ["ใช้Pythonเขียน is_palindrome(s) แล้วทดสอบ 12345 รายการ", "  \t mixed   spaces\r\nและขึ้นบรรทัดใหม่"]


@unittest.skipUnless(HAVE_PYTHAINLP, "pythainlp not installed")
class TestPretokenizerV3(unittest.TestCase):
    def test_resolve(self):
        r = resolve_pretokenizer({"pretokenizer": "thai_code_v3"})
        self.assertEqual(r["word_segmenter"], "latte")
        self.assertEqual(r["pretokenize_pattern"], THAI_CODE_V3_PRETOKENIZE_PATTERN)
        self.assertIsNone(resolve_pretokenizer({})["word_segmenter"])  # old meta.json stays v2, no segmenter

    def test_split_is_lossless_and_cuts_inside_runs_only(self):
        for t in SAMPLES:
            self.assertEqual("".join(split_at_thai_words(t, "newmm")), t)
        self.assertEqual(split_at_thai_words("abc def", "newmm"), ["abc def"])
        self.assertGreater(len(split_at_thai_words("ตรวจสอบรายการ", "newmm")), 1)

    def test_identifier_is_one_pretoken(self):
        import regex
        pieces = regex.findall(THAI_CODE_V3_PRETOKENIZE_PATTERN, "x = word_freq(__init__)")
        self.assertIn(" word_freq", pieces)
        self.assertIn("__init__", pieces)

    def test_python_encoder_matches_hf_trainer_and_roundtrips(self):
        from scripts.prepare_text_data import train_with_hf_tokenizers
        specials = {"eos_token": "<|endoftext|>", "pad_token": "<|pad|>"}
        vocab, merges, hf = train_with_hf_tokenizers(
            iter(DOCS), 700, list(specials.values()), pretokenize_pattern=THAI_CODE_V3_PRETOKENIZE_PATTERN,
            word_segmenter="newmm")
        tok = BPETokenizer(vocab, merges, special_tokens=specials,
                           pretokenize_pattern=THAI_CODE_V3_PRETOKENIZE_PATTERN, word_segmenter="newmm")
        for t in SAMPLES:
            ids = tok.encode(t)
            self.assertEqual(ids, list(hf.encode(mark_thai_words(t, "newmm")).ids), t)
            self.assertEqual(tok.decode(ids), t)
        # no token may cross a newmm word boundary
        t = "ตรวจสอบรายการตัวเลข"
        cuts, pos = set(), 0
        for w in split_at_thai_words(t, "newmm")[:-1]:
            pos += len(w.encode("utf-8")); cuts.add(pos)
        off = 0
        for i in tok.encode(t):
            end = off + len(tok.vocab[i])
            self.assertFalse(any(off < c < end for c in cuts))
            off = end


try:
    import openthai_latte_wordseg_lite  # noqa: F401
    HAVE_LATTE = True
except ImportError:
    HAVE_LATTE = False


@unittest.skipUnless(HAVE_LATTE, "openthai_latte_wordseg_lite not installed")
class TestLatteSegmenter(unittest.TestCase):
    def test_lossless_and_stable(self):
        from tokenization.bpe_tokenizer import _segment_cached
        self.assertEqual(resolve_pretokenizer({"pretokenizer": "thai_code_v3"})["word_segmenter"], "latte")
        for t in SAMPLES:
            self.assertEqual("".join(split_at_thai_words(t, "latte")), t)
        a = split_at_thai_words("ตรวจสอบรายการตัวเลขอินพุต", "latte")
        _segment_cached.cache_clear()
        self.assertEqual(split_at_thai_words("ตรวจสอบรายการตัวเลขอินพุต", "latte"), a)
        self.assertIn("อินพุต", a)


if __name__ == "__main__":
    unittest.main()
