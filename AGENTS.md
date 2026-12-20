# AGENTS.md

## Repo scope
- Small Python research repo for Next-Concept Modeling inference/evaluation/benchmarking (no package/build system beyond `requirements.txt`; no CI/lint/typecheck config in repo).
- Entry points: `generate.py` (sample generation), `evaluate.py` (multi-shard eval + scoring), `benchmark.py` (timed inference). Core code: `models/`, `tokenization/`, `utils/`, `evaluation/`, `kernels/`; per-GPU worker/merge: `scripts/eval_shard.py`, `scripts/eval_merge.py`.

## Setup / common commands
- Install: `pip install -r requirements.txt` (README: Python 3.10+, CUDA-capable PyTorch recommended).
- Generate: `python generate.py --config configs/generation/<task>.yaml` (example: `configs/generation/tinystories.yaml`; supports `--trajectory`, `--out samples.jsonl`).
- Evaluate: `python evaluate.py --config config/eval/<task>.yaml --checkpoint-dir artifacts/<task> [--data-dir data/<task>]` (`--checkpoint-dir` is required; conditional tasks need matching `--data-dir`).
- Benchmark: `python benchmark.py --config config/benchmark/<task>.yaml` (optional `--gpu`, `--precision fp32`, `--dry-run`).
- Tests (pytest-style, pytest not pinned in `requirements.txt`): `python -m pytest tests` or a focused file like `python -m pytest tests/test_rope_device.py`.

## Config / execution quirks
- Config dirs are mixed by design: `config/eval/` and `config/benchmark/` (singular) vs `configs/generation/` (plural). Keep task names aligned with README/examples.
- `configs/generation/*.yaml` point at eval configs via `model_config`; `config/benchmark/*.yaml` point at eval configs via `eval_config` (resolved relative to the benchmark config). Eval configs are the released model configs.
- `evaluate.py` launches one shard per visible CUDA GPU (or `--gpus ...`); on non-CUDA it runs one local shard. It writes `eval/<task>/shard_*.pkl` and `shard_*.log`, then runs `scripts/eval_merge.py`.
- `benchmark.py` validates checkpoint/data assets before running, runs one `scripts/eval_shard.py` worker, and writes `outputs/benchmark/<task>/<timestamp>/` (`benchmark.yaml`, `eval.yaml`, `run.log`, `results.json`); `--out` must be empty/new.
- `generate.py` validates requested checkpoint files and refuses to overwrite an existing `--out` path.

## Data / environment notes
- Large/local assets are gitignored: `artifacts/`, `data/`, `eval/`, `outputs/`, `checkpoints/`. README expects HF downloads into `artifacts/` and `data/`.
- Device selection defaults CUDA -> MPS -> CPU; `NCM_DEVICE` overrides. `generate.py`/`evaluate.py` fall back to MPS/CPU in FP32 when no CUDA is available (per README/code path behavior).
- Scripts set `NCM_ROOT`/use `NCM_DATA_ROOT` for path resolution; keep commands runnable from repo root (examples assume repo root).
