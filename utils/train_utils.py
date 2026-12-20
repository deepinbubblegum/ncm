"""Shared helpers for minimal training scripts."""

from pathlib import Path
import math
import random

import numpy as np
import torch
from omegaconf import OmegaConf


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_bin(path: Path, dtype: str):
    np_dtype = np.uint16 if str(dtype) == "uint16" else np.uint32
    return np.memmap(path, dtype=np_dtype, mode="r")


def sample_batch(data, batch_size, seq_len, device):
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Data too small ({len(data)} tokens) for seq_len={seq_len}")
    starts = np.random.randint(0, max_start, size=int(batch_size))
    x = np.stack([np.asarray(data[s:s + seq_len], dtype=np.int64) for s in starts])
    return torch.from_numpy(x).to(device)


def _cfg_get(cfg, key, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    if hasattr(cfg, "get"):
        try:
            return cfg.get(key, default)
        except Exception:
            pass
    return getattr(cfg, key, default)


def validate_tokenizer_config(cfg):
    model = cfg.model
    levels = list(_cfg_get(_cfg_get(_cfg_get(model, "vector_quantizer_config", {}), "levels", {}), "manual_levels", []))
    if not levels:
        raise ValueError("vqvae.vector_quantizer_config.levels.manual_levels is required")
    vs = list(model.vqvae_vocab_size)
    if len(vs) != len(levels):
        raise ValueError(f"model.vqvae_vocab_size length ({len(vs)}) must match number of levels ({len(levels)})")
    if int(model.context_length) <= 0:
        raise ValueError("model.context_length must be > 0")
    return {"levels": levels, "vqvae_vocab_size": vs}


def validate_generator_config(cfg):
    v = validate_tokenizer_config(OmegaConf.create({"model": cfg.vqvae}))
    levels = v["levels"]
    query_l0 = bool(_cfg_get(cfg.model, "query_level0", False))
    predict_l0 = bool(_cfg_get(cfg.model, "predict_level0", False))
    n_heads = len(levels) - (0 if query_l0 else 1)
    vocab_sizes = list(cfg.model.vocab_size)
    if len(vocab_sizes) != n_heads:
        raise ValueError(
            f"model.vocab_size length ({len(vocab_sizes)}) must equal generator heads ({n_heads}); "
            f"levels={len(levels)} query_level0={query_l0} predict_level0={predict_l0}"
        )
    if predict_l0 and int(cfg.model.prefix_len) < int(levels[0]):
        raise ValueError(f"prefix_len ({cfg.model.prefix_len}) must be >= level0 size ({levels[0]}) when predict_level0=true")
    if int(cfg.vqvae.context_length) != int(cfg.model.context_length) - int(cfg.model.prefix_len) + (0 if predict_l0 else 0):
        # don't hard fail on exotic layouts; basic sanity for current configs
        pass
    if "tokenizer" not in cfg or not _cfg_get(cfg.tokenizer, "checkpoint_path"):
        raise ValueError("tokenizer.checkpoint_path is required for generator training")
    return {"levels": levels, "n_heads": n_heads, "predict_level0": predict_l0, "query_level0": query_l0}


def compute_level0_unigram(model, data, batch_size, seq_len, device, num_batches=64):
    """Estimate level-0 code distribution for unconditional generation."""
    model.eval()
    vq = model.vq
    vocab = int(vq.vqvae_vocab_sizes[0])
    counts = torch.zeros(vocab, dtype=torch.float64)
    with torch.no_grad():
        for _ in range(int(num_batches)):
            x = sample_batch(data, batch_size, seq_len, device)
            z = model._encode_pre_quant(x)
            idx = vq.z_to_idx(z)
            l0 = idx[:, : int(vq.levels[0])].reshape(-1).detach().cpu()
            counts += torch.bincount(l0, minlength=vocab).to(torch.float64)
    total = counts.sum().clamp_min(1.0)
    probs = (counts / total).to(torch.float32)
    return probs


def resolve_path(root: Path, value):
    if value is None:
        return None
    p = Path(str(value))
    return p if p.is_absolute() else (root / p).resolve()


def load_yaml(path):
    return OmegaConf.load(path)


def save_checkpoint(path: Path, model, optimizer=None, step=0, extra=None, scaler=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "step": int(step),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scaler is not None:
        try:
            payload["scaler"] = scaler.state_dict()
        except Exception:
            pass
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: Path, model=None, optimizer=None, map_location="cpu", strict=True, scaler=None):
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if model is not None:
        model.load_state_dict(state, strict=strict)
    if optimizer is not None and isinstance(ckpt, dict) and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and isinstance(ckpt, dict) and "scaler" in ckpt:
        try:
            scaler.load_state_dict(ckpt["scaler"])
        except Exception:
            pass
    return ckpt


def cosine_lr(step, total_steps, base_lr, min_lr=0.0, warmup_steps=0):
    if total_steps <= 0:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = min(max((step - warmup_steps) / max(total_steps - warmup_steps, 1), 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def set_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr


def get_device(requested: str | None = None):
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_autocast(device, enabled, dtype="bf16"):
    if not enabled or device.type != "cuda":
        return torch.autocast(device_type=device.type, enabled=False)
    dt = torch.bfloat16 if dtype == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dt, enabled=True)
