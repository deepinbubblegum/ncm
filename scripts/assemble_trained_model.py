"""Assemble a locally trained model directory for generate.py/evaluate.py.

Copies/symlinks-friendly layout by copying small files:
- generator.pt (from generator train out)
- tokenizer.pt (from tokenizer train out)
- bpe_vocab_*.pickle / bpe_merges_*.pickle (from data dir)
- model.yaml (resolved eval-style model config)
"""

from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import shutil
from pathlib import Path

from omegaconf import OmegaConf

from utils.train_utils import load_yaml, resolve_path, validate_generator_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-config", required=True, help="configs/train/thai_tiny_model.yaml")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--tokenizer-ckpt", required=True)
    ap.add_argument("--generator-ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = load_yaml(args.model_config)
    try:
        validate_generator_config(OmegaConf.create({
            "vqvae": cfg.tokenizer.vqvae,
            "model": cfg.model,
            "tokenizer": {"checkpoint_path": "tokenizer.pt"},
        }))
    except Exception as e:
        print(f"warning: config validation: {e}")
    data_dir = resolve_path(root, args.data_dir)
    out_dir = resolve_path(root, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(resolve_path(root, args.tokenizer_ckpt), out_dir / "tokenizer.pt")
    shutil.copy2(resolve_path(root, args.generator_ckpt), out_dir / "generator.pt")

    # optional but useful for unconditional generation
    tok_dir = resolve_path(root, args.tokenizer_ckpt).parent
    unigram = tok_dir / "level0_unigram.pt"
    if unigram.exists():
        shutil.copy2(unigram, out_dir / "level0_unigram.pt")
        # point model config to it so runtime can load
        if not cfg.get("generation"):
            cfg.generation = {}
        cfg.generation["level0_unigram"] = "level0_unigram.pt:level0_unigram"

    # copy bpe files referenced by config
    for key in ("vocab_file_path", "merges_file_path"):
        name = Path(str(cfg.tokenizer.pre_tokenizer[key])).name
        src = data_dir / name
        if not src.exists():
            raise FileNotFoundError(f"Missing {src}")
        shutil.copy2(src, out_dir / name)

    OmegaConf.save(cfg, out_dir / "model.yaml")
    print(f"assembled trained model dir: {out_dir}")
    for p in sorted(out_dir.iterdir()):
        print(" -", p.name)


if __name__ == "__main__":
    main()
