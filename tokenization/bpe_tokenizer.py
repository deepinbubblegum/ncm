import warnings
from tokenization.tokenizer import Tokenizer
import regex as re
import pickle

# Keep Unicode combining marks (\p{M}) attached to base letters (\p{L}) so
# Thai tone marks and above/below vowels are never split off before BPE merges.
THAI_CODE_PRETOKENIZE_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?[\p{L}\p{M}]+| ?\p{N}{1,3}| ?[^\s\p{L}\p{M}\p{N}]+|\s*[\r\n]+|\s+(?!\S)|\s+"""
)
# Improved v2 pre-tokenizer for Thai + English + Code:
# - Separates Thai Unicode runs (keeping combining vowels/tone marks intact) from Latin/other scripts
#   even when written without spaces (e.g. "ใช้Pythonเขียน" -> ["ใช้", "Python", "เขียน"]).
# - Preserves clean newlines ([\r\n]+) and exact 4-space / 2-space / tab indentation runs for Python/JS.
# - Chunks digits to 1-3 chars for better math/code generalization.
THAI_CODE_V2_PRETOKENIZE_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?[\u0E01-\u0E4F]+| ?(?:(?![\u0E00-\u0E7F])[\p{L}\p{M}])+| ?\p{N}{1,3}| ?[^\s\p{L}\p{M}\p{N}]+|[\r\n]+|\t+| {4}| {2}|\s+(?!\S)|\s+"""
)
# v3: v2 + a Latin identifier (letters, digits, `_`; never Thai) is ONE pre-token, so `word_freq`/`__init__` are not
# split at `_`. Used together with the LATTE word segmenter (OpenThai2.0-LATTE-WordSeg-Lite, unit "short"): Thai words
# become separate pre-tokens, so BPE merges never cross a word. Measured on identical docs: snake_case 4.22 -> 3.05
# tokens/ident. LATTE boundary F1 93.3 vs newmm 85.7 (model card, avg of 7 test sets).
_NOT_THAI = r"(?![\u0E00-\u0E7F])"
THAI_CODE_V3_PRETOKENIZE_PATTERN = THAI_CODE_V2_PRETOKENIZE_PATTERN.replace(
    r"| ?(?:(?![\u0E00-\u0E7F])[\p{L}\p{M}])+",
    rf"| ?(?:{_NOT_THAI}[\p{{L}}\p{{M}}_])(?:{_NOT_THAI}[\p{{L}}\p{{M}}\p{{N}}_])*",
)
# `_` belongs to identifiers only: keep it out of the punctuation group so `(__init__)` -> `(`, `__init__`, `)`.
THAI_CODE_V3_PRETOKENIZE_PATTERN = THAI_CODE_V3_PRETOKENIZE_PATTERN.replace(
    r"| ?[^\s\p{L}\p{M}\p{N}]+", r"| ?[^\s\p{L}\p{M}\p{N}_]+")
assert THAI_CODE_V3_PRETOKENIZE_PATTERN.count("_]+") == 1

# name -> (pattern, word_segmenter). meta.json stores the name (and the pattern); loaders call resolve_pretokenizer.
PRETOKENIZERS = {
    "gpt2": (None, None),  # filled below (LEGACY pattern is defined after this block)
    "thai_code": (THAI_CODE_PRETOKENIZE_PATTERN, None),
    "thai_code_v2": (THAI_CODE_V2_PRETOKENIZE_PATTERN, None),
    "thai_code_v3": (THAI_CODE_V3_PRETOKENIZE_PATTERN, "latte"),
}

THAI_RUN_RE = re.compile(r"[\u0E01-\u0E4F]+")
WORD_MARK = "\uE000"  # HF-trainer side only (separates newmm words); the python encoder cuts by position instead


def _thai_words(run: str, segmenter: str) -> list[str]:
    return list(_segment_cached(run, segmenter))


_LATTE = None


def _latte_segmenter():
    global _LATTE
    if _LATTE is None:
        try:
            from openthai_latte_wordseg_lite import Segmenter
        except ImportError as e:
            raise ImportError("word_segmenter='latte' needs openthai_latte_wordseg_lite==0.1.2 (wheel from "
                              "huggingface.co/iapp/OpenThai2.0-LATTE-WordSeg-Lite)") from e
        # one line per call, one thread: int8 batching can cut a line differently, and the tokenizer must be stable
        _LATTE = Segmenter(unit="short", threads=1, batch_chars=0)
    return _LATTE


def _segment_impl(run, segmenter):
    if segmenter == "latte":
        words = tuple(w for w in _latte_segmenter().tokenize(run) if w)
        return words if "".join(words) == run else (run,)
    if segmenter != "newmm":
        raise ValueError(f"unknown word_segmenter {segmenter!r} (supported: 'newmm', 'latte')")
    try:
        from pythainlp.tokenize import word_tokenize
    except ImportError as e:  # the dictionary version decides the tokenization: pin pythainlp
        raise ImportError("word_segmenter='newmm' needs pythainlp (pip install pythainlp)") from e
    words = tuple(w for w in word_tokenize(run, engine="newmm", keep_whitespace=False) if w)
    return words if "".join(words) == run else (run,)  # never let a segmenter drop/alter characters


import functools
_segment_cached = functools.lru_cache(maxsize=200_000)(_segment_impl)


def split_at_thai_words(text: str, segmenter: str | None) -> list[str]:
    """Cut `text` between the words of every Thai run (nothing else changes; ''.join(result) == text)."""
    if not segmenter or not text:
        return [text]
    cuts = []
    for m in THAI_RUN_RE.finditer(text):
        pos = m.start()
        words = _segment_cached(m.group(0), segmenter)
        for w in words[:-1]:
            pos += len(w)
            cuts.append(pos)
    if not cuts:
        return [text]
    edges = [0, *cuts, len(text)]
    return [text[a:b] for a, b in zip(edges, edges[1:])]


def mark_thai_words(text: str, segmenter: str | None) -> str:
    """Same cuts as split_at_thai_words but as a WORD_MARK-delimited string (for the HF trainer / encoder)."""
    return WORD_MARK.join(split_at_thai_words(text, segmenter))


def word_segmenter_version(segmenter: str | None) -> str | None:
    import importlib.metadata as md
    dist = {"latte": "openthai2.0-latte-wordseg-lite", "newmm": "pythainlp"}.get(segmenter or "")
    try:
        return md.version(dist) if dist else None
    except md.PackageNotFoundError:
        return None


def resolve_pretokenizer(meta: dict) -> dict:
    """kwargs for BPETokenizer from a meta.json dict (or config): name -> pattern + word_segmenter."""
    name = meta.get("pretokenizer", "thai_code_v2")
    pattern, seg = PRETOKENIZERS.get(name, (None, None))
    want = meta.get("word_segmenter_version")
    if want and word_segmenter_version(meta.get("word_segmenter", seg)) != want:
        # a different segmenter version can cut Thai differently -> different ids than the model was trained on
        warnings.warn(f"word segmenter version {word_segmenter_version(meta.get('word_segmenter', seg))} != {want} "
                      "recorded in meta.json; Thai tokenization may differ from training")
    return {
        "pretokenize_pattern": meta.get("pretokenize_pattern") or pattern or LEGACY_GPT2_PRETOKENIZE_PATTERN,
        "word_segmenter": meta.get("word_segmenter", seg),
    }


LEGACY_GPT2_PRETOKENIZE_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+"""
)

PRETOKENIZERS["gpt2"] = (LEGACY_GPT2_PRETOKENIZE_PATTERN, None)


class BPETokenizer(Tokenizer):
    def __init__(self, vocab, merges, special_tokens=None, pretokenize_pattern=None, word_segmenter=None):
        super().__init__()
        self.vocab = vocab
        self.reverse_vocab = {value: key for key, value in vocab.items()}
        self.merges = {merge: idx for idx, merge in enumerate(merges)}
        self.vocab_size = len(vocab)
        self.pretokenize_pattern = pretokenize_pattern or LEGACY_GPT2_PRETOKENIZE_PATTERN
        self._pretokenize_re = re.compile(self.pretokenize_pattern)
        self.word_segmenter = word_segmenter
        
        self.special_tokens = dict(special_tokens) if special_tokens else {}
        # Resolve special token ids from vocab when possible; fall back to legacy enumeration.
        self.special_token_ids = {}
        for token in self.special_tokens.values():
            b = token.encode('utf-8')
            if b in self.reverse_vocab:
                self.special_token_ids[token] = self.reverse_vocab[b]
        if not self.special_token_ids and self.special_tokens:
            self.special_token_ids = {token: idx for idx, token in enumerate(self.special_tokens.values())}
        self.special_tokens_reverse_ids = {v: k for k, v in self.special_token_ids.items()}
        self.eos_token_id = self.special_token_ids.get('<|endoftext|>')
        self.pad_token_id = self.special_token_ids.get('<|pad|>')
        
    @classmethod
    def from_config(cls, config):
        with open(config.vocab_file_path, 'rb') as file:
            vocab = pickle.load(file)
        with open(config.merges_file_path, 'rb') as file:
            merges = pickle.load(file)
        pattern = getattr(config, 'pretokenize_pattern', None)
        seg = getattr(config, 'word_segmenter', None)
        if pattern in PRETOKENIZERS:
            pattern, default_seg = PRETOKENIZERS[pattern]
            seg = seg or default_seg
        elif pattern in (None, 'legacy'):
            pattern = LEGACY_GPT2_PRETOKENIZE_PATTERN
        return BPETokenizer(vocab, merges, config.special_tokens, pretokenize_pattern=pattern, word_segmenter=seg)
    
    def _pretokenize(self, chunk: str) -> list[str]:
        if not self.word_segmenter:
            return self._pretokenize_re.findall(chunk)
        out = []
        for piece in split_at_thai_words(chunk, self.word_segmenter):
            out += self._pretokenize_re.findall(piece)
        return out

    def _get_byte_pairs(self, byt_str):
        byte_pairs = []
        for idx in range(len(byt_str)-1):
            byte_pairs.append(tuple([byt_str[idx], byt_str[idx+1]]))
        return byte_pairs
    
    def encode(self, text: str):
        special_tokens = sorted(self.special_tokens.values(), reverse=True) if self.special_tokens != None else []
        
        if special_tokens:
            pattern = "|".join([re.escape(special_token) for special_token in special_tokens])
            text = re.split(f"({pattern})", text)
        else:
            text = [text]
        
        text = [self._pretokenize(chunk) if (chunk and chunk not in special_tokens) else [chunk] for chunk in text]

        parse_word = lambda word: tuple(bytes([byt])for byt in word)
                    
        text = [[parse_word(word.encode("utf-8")) if not word in special_tokens else word for word in chunk] for chunk in text if chunk != ['']]
        
        new_words = []
          
        for chunk in text:
            for word in chunk:
                if word in special_tokens:
                    new_words.append(word.encode("utf-8"))
                else:
                    merge_exists = True
                    new_word = word
                    while merge_exists:
                        earliest_merge_idx = len(self.merges)
                        earliest_merge = None
                        candidate_merges = self._get_byte_pairs(new_word)
                        for candidate_merge in candidate_merges:
                            if candidate_merge in self.merges and self.merges[candidate_merge] < earliest_merge_idx:
                                earliest_merge = candidate_merge
                                earliest_merge_idx = self.merges[candidate_merge]
                                
                        if earliest_merge != None:
                            merge_exists = True
                            tmp = []
                            idx = 0
                            while idx < len(new_word):
                                if idx < len(new_word) - 1 and new_word[idx:idx+2] == earliest_merge:
                                    tmp.append(earliest_merge[0] + earliest_merge[1])
                                    idx +=2
                                else:
                                    tmp.append(new_word[idx])
                                    idx +=1
                            new_word = tuple(tmp)
                        else:
                            merge_exists = False 
                            earliest_merge = None 
                    new_words+= [w for w in new_word]    
        return [self.reverse_vocab[byte_pair] for byte_pair in new_words]
    
    def decode(self, ids: list[int], skip_special_tokens: bool = False):
        
        if skip_special_tokens and self.special_tokens != None:
            ids = [id for id in ids if id not in self.special_token_ids.values()]
            
        byts_list = [self.vocab[id] for id in ids]
        tmp  = []
        for byts in byts_list:
            tmp += list(byts)
            
        try:
            return bytes(tmp).decode("utf-8", errors="replace")
        except UnicodeDecodeError as e:
            return ''