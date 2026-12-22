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

## v4 run (controlled ablation: only the BPE changes)

Configs are exact copies of v3 with only data/output folders and `pretokenize_pattern: thai_code_v3` changed:
`configs/data/thai_en_code_mix_v4.jsonl` (identical to v3), `configs/train/thai_en_code_med512_v4_{tokenizer,generator,tok_polish,tok_denoise}.yaml`,
`configs/train/thai_think_med512_v4_{generator,model}.yaml`, `configs/train/thai_code_grpo_med512_v4.yaml`,
`configs/generation/thai_think_med512_v4.yaml`. SFT data must be rebuilt with the v4 BPE into
`data/thai_think_sft_512_r3_2s_v4` (`prepare_sft_data.py --tokenizer-dir data/thai_en_code_mix_32k_v4`).

Data (same manifest, same counts as v3):

    !python scripts/prepare_text_data.py --manifest configs/data/thai_en_code_mix_v4.jsonl \
        --out-dir data/thai_en_code_mix_32k_v4 --vocab-size 32768 --vocab-max-docs 40000 --max-docs 120000 \
        --pretokenizer thai_code_v3 --include-think-tokens

Segmentation speed measured locally: ~59k chars/s per worker (15k docs, 36M chars in 51 s on 12 workers).
For the ~1.1B-char corpus: ~2.5 h on 2 vCPUs, ~25 min on 12.

Sanity check before training (must exit 0):

    !python scripts/validate_dataset_pack.py --compare-bpe data/thai_en_code_mix_32k_v3 data/thai_en_code_mix_32k_v4 --strict

Local result on BPEs trained from the same 4k docs (v2 pattern vs v3+LATTE): 0 round-trip failures,
164/164 humaneval_th programs still parse; Thai chars/token 3.48 -> 3.30 (-5%), code 2.94 -> 3.07 (+4%).

Gates (after each stage; v3 baselines in docs/gates/, base generator + tokenizer_best):

    !python scripts/thai_lang_gate.py --set thai|code|code_th --config <v4 generator_base config.yaml> \
        --tok-ckpt <v4 tokenizer_best.pt> --gen-ckpt <v4 generator_best.pt> --data-dir data/thai_en_code_mix_32k_v4 \
        --ks 10,11 --out-json gate_v4_<set>.json

| gate | v3 baseline | pass (pre-registered) |
|---|---|---|
| 1 all_clean Thai CER | 0.27% | <= 0.5% |
| 2 B(11) Thai CER (thai set) | 28.3% | <= 25.5% pass, > 28.3% fail |
| 2 B(10) Thai CER (thai set) | 62.2% | not worse |
| 3 humaneval_th nodoc all_clean / B(11) raw | 123 / 42 | all_clean >= 123 |
| side: Thai chars invented in pure code (code set) | B(11) 269, B(10) 797 | report |
