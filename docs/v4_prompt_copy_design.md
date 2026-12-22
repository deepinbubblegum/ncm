# v4: prompt-conditioned decoder (copy mechanism) — design

Status: design only, nothing implemented. Evidence: `outputs/analysis/` (he164 diag + copy_report.json), branch `analysis/tok-copy`.

## Evidence this rests on (humaneval_th, 164 items, generator_think_sft_r3_2s + tokenizer_denoised)

Content errors at B(11) whose correct token occurs in the prompt: 55% (no-docstring target; chance 10%), 91% (with docstring; chance 18%).

Oracle: at every wrong content position whose correct token occurs in the prompt, put the correct token back, then score.

| target | level | raw pass | oracle copy | all_clean (ceiling) |
|---|---|---:|---:|---:|
| no docstring | B(11) | 42 | **70** | 123 |
| no docstring | B(10) | 3 | **17** | 123 |
| docstring | B(11) | 60 | 87 | 139 |
| docstring | B(10) | 8 | 16 | 139 |

The oracle picks the right prompt token perfectly, so it is an upper bound. Expect a fraction of it.
It fixes the last stage only: B(k<=9) was ~0 before and nothing here shows copy rescues it.

## Why not the existing CausalTokenRefiner (failed: B(11)+refiner+guard 9/20 < 12)
- Pointer restricted to ASCII identifier tokens (`ident_token_mask`): Thai words and many code tokens cannot be copied.
- Causal over argmax tokens: one wrong token feeds the next position.
- Pointer query comes from decoder hidden state that already absorbed the wrong code.
- 2.7M params, trained on a small cache of real errors; clean CE 0.0087 -> 0.0352 (hurts clean decoding).

## Proposal: prompt cross-attention + pointer inside the VQ-VAE decoder
Keep the encoder and VQ frozen. Codes stay identical, so `generator.pt` stays valid (no weight tying: verified in models/vae.py, models/vqvae.py).

Decoder changes (flag `dec_prompt_copy`):
1. After the decoder blocks add 2 bidirectional cross-attention blocks: queries = decoder hidden [512], keys/values = prompt token embeddings from the frozen encoder `wte` + learned position (256 positions, pad masked). Output projection zero-init => exact identity at step 0.
2. Pointer head over ALL non-pad prompt tokens (no ident mask): p_copy gate * scatter of pointer attention onto token ids, mixed with the vocab distribution (as in refiner.py, but non-causal).
3. `VQVAE.decode(idx, prefix_ids=None)`: prefix None => old behaviour. Old `tokenizer.pt` loads with strict=False for the new keys only (the new keys must be the only missing ones; assert that).

Training (decoder only, `scripts/polish_vqvae_sft.py --denoise-decoder` is the base):
- Pairs: SFT train pairs (prompt prefix + answer target), 10,768.
- Code inputs, mixed per batch: 45% on-policy generator codes (new cache: teacher-force coarse levels, greedy L9/L10/L11 for B(9), B(10), B(11)); 45% existing synthetic kNN/random corruption of L9-L11; 10% clean.
- Loss: CE over all positions + 2x on content tokens whose clean token is in the prompt.
- On-policy codes come from train pairs, which the generator saw (train B(11) error 3.2% vs val 4.6%): log the error rate of the cache and keep the synthetic share to cover that gap. Select checkpoints on val pairs only.
- No eval_data in training.

## Control (required)
Same architecture, same data, same steps, but cross-attention and pointer disabled (prompt input zeroed). Answers: did the prompt help, or just more denoise training.

## Pre-registered criteria (humaneval_th, no-docstring target, raw, tokenizer_denoised codes as baseline)
- PASS: B(11) raw >= 52 (baseline 42; ~1/3 of the oracle gap) AND >= control + 6 AND all_clean >= 121 (baseline 123) AND th20 B(11) raw >= 9/20 (baseline 7) AND B(10) raw >= 7 (baseline 3).
- FAIL: B(11) raw < 47 or not above control + 3 -> copy at the decoder is not enough; consider generator-side change.
- In between: report, do not extend.
Report guard numbers too, but decide on raw.

## Order of work (cheap first)
1. Cache script: generator on-policy codes for train/val pairs (+ error-rate stats).
2. Decoder module + identity test (prefix given, step 0 logits == old decoder) + clean-recon check.
3. Train control and PCD (Colab; decoder-only).
4. Eval with `diag_generator_levels.py` (needs a `--prefix-decoder` path that passes the prefix ids to the decoder).
5. Only if PASS: wire `utils/generation.py` Generator + `assemble_trained_model.py`.

## Not in scope here
- BPE change: only `_` joined to identifiers is worth it later (snake_case = ~17% of B(11) no-docstring content errors, upper bound); newmm pre-segmentation gave 3.94 vs 4.14 chars/token and weak evidence.
- unmask / MaskGIT on v3: closed (drop 4.6% < 30% gate; K=8 == K=1).
- Free generation B(0): untouched by this change.
