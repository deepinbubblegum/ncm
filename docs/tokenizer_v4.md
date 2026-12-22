# Tokenizer v4: `thai_code_v3` (identifiers whole + LATTE Thai words)

Decision (2026-12-23): BPE v4 uses `--pretokenizer thai_code_v3`:

- Latin identifiers are one pre-token (`word_freq`, `__init__`): `_` no longer splits names.
- Thai runs are cut into words by OpenThai2.0-LATTE-WordSeg-Lite, unit `short`, before BPE. Merges never cross a word.

## Why

Same 12k training docs, vocab 32768, measured on 600 held-out docs (`scripts/tokenizer_candidates.py`):

| metric | v2 (current) | ident only |
|---|---:|---:|
| tokens / doc | 1768.9 | 1738.1 |
| tokens / snake_case identifier | 4.22 | 3.05 |
| code chars / token | 3.20 | 3.31 |

Thai word segmenter quality, from the LATTE model card (avg. of 7 test sets): boundary F1 LATTE 93.3,
AttaCut-SC 92.4, DeepCut 92.6, newmm 85.7. Our own run with newmm as segmenter halved tokens that start with a
Thai combining mark (6.5% -> 3.1%). The full `ident+latte` BPE comparison was not run (stopped; ~20 min locally).

## Consistency rules (tokens must be identical at training and inference)

- The segmenter runs one line at a time, one thread (`Segmenter(unit="short", threads=1, batch_chars=0)`):
  the int8 model can cut a line differently inside a batch.
- `meta.json` records `word_segmenter`, `word_segmenter_version` (0.1.2) and the unit. Loading with a different
  installed version warns. Pin the wheel (see `requirements.txt`).
- `prepare_text_data.py` segments the corpus once, in parallel (`--seg-workers`, default = CPU count). The output
  does not depend on the worker count (checked: identical `train.bin` with 1 and 3 workers), and
  `BPETokenizer.encode` reproduces the ids in `val.bin` exactly.

## Colab

Install (setup cell):

    !pip install -q onnxruntime "https://huggingface.co/iapp/OpenThai2.0-LATTE-WordSeg-Lite/resolve/main/openthai2_0_latte_wordseg_lite-0.1.2-py3-none-any.whl"

Data cell: use a new `DATA_NAME` (e.g. `thai_en_code_mix_32k_v4`) and `--pretokenizer thai_code_v3`. The model
YAMLs (`configs/train/*_model.yaml`) need `pretokenize_pattern: thai_code_v3`, and the VQ-VAE, generator and SFT data
must all be rebuilt: v2 checkpoints and cached codes are invalid with the new ids.

Segmentation cost: ~120k docs, ~1.1B chars (24% Thai). Locally 300 docs took 11 s on 1 worker and 5 s on 3,
so roughly 40-75 min on a 2-4 core Colab VM.
