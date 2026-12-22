"""Shared helpers for minimal training scripts."""

from pathlib import Path
import math
import os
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


def load_bin(path: Path, dtype: str, *, device=None, preload_max_mb: int = 1024):
    """Load a token .bin file; preload into GPU/CPU tensor when small for fast vectorized sampling."""
    np_dtype = np.uint16 if str(dtype) == "uint16" else np.uint32
    mm = np.memmap(path, dtype=np_dtype, mode="r")
    size_mb = mm.nbytes / (1024 * 1024)
    if preload_max_mb > 0 and size_mb <= preload_max_mb:
        # uint16 -> int32 on GPU avoids PyTorch lack of uint16 indexing while using half the VRAM of int64.
        t_dtype = torch.int32 if np_dtype == np.uint16 else torch.int64
        arr = np.array(mm, dtype=np.int32 if t_dtype == torch.int32 else np.int64, copy=True)
        tensor = torch.from_numpy(arr)
        if device is not None and torch.device(device).type == "cuda":
            # Only move to GPU if enough free VRAM remains (leave >= 4 GB headroom).
            try:
                free_b, _ = torch.cuda.mem_get_info(device)
                if free_b > arr.nbytes + 4 * (1024 ** 3):
                    return tensor.to(device=device, dtype=t_dtype)
            except Exception:
                pass
        return tensor
    return mm


def sample_batch(data, batch_size, seq_len, device):
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Data too small ({len(data)} tokens) for seq_len={seq_len}")
    if isinstance(data, torch.Tensor):
        starts = torch.randint(0, max_start, (int(batch_size),), device=data.device)
        offs = torch.arange(int(seq_len), device=data.device)
        x = data[starts[:, None] + offs[None, :]]
        return x.to(device=device, dtype=torch.long, non_blocking=(data.device.type != torch.device(device).type))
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
    if query_l0 and predict_l0:
        raise ValueError("query_level0 and predict_level0 cannot both be true")
    n_heads = len(levels) - (0 if query_l0 else 1)
    vocab_sizes = list(cfg.model.vocab_size)
    if len(vocab_sizes) != n_heads:
        raise ValueError(
            f"model.vocab_size length ({len(vocab_sizes)}) must equal generator heads ({n_heads}); "
            f"levels={len(levels)} query_level0={query_l0} predict_level0={predict_l0}"
        )
    if predict_l0 and int(cfg.model.prefix_len) < int(levels[0]):
        raise ValueError(f"prefix_len ({cfg.model.prefix_len}) must be >= level0 size ({levels[0]}) when predict_level0=true")
    data_cfg = _cfg_get(cfg, "data", None)
    data_mode = str(_cfg_get(data_cfg, "mode", "unconditional")) if data_cfg is not None else "unconditional"
    if data_mode not in ("unconditional", "conditional"):
        raise ValueError(f"data.mode must be 'unconditional' or 'conditional', got {data_mode!r}")
    if "tokenizer" not in cfg or not _cfg_get(cfg.tokenizer, "checkpoint_path"):
        raise ValueError("tokenizer.checkpoint_path is required for generator training")
    return {"levels": levels, "n_heads": n_heads, "predict_level0": predict_l0, "query_level0": query_l0, "data_mode": data_mode}


def resolve_special_token_ids(data_dir: Path | None, cfg=None):
    """Resolve EOS and PAD token ids from meta.json or config fallbacks."""
    import json

    eos_id = None
    pad_id = None
    if data_dir is not None:
        meta_path = Path(data_dir) / "meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                st_ids = meta.get("special_token_ids") or {}
                eos_id = meta.get("eos_token_id", st_ids.get("<|endoftext|>"))
                pad_id = meta.get("pad_token_id", st_ids.get("<|pad|>"))
            except Exception:
                pass
    model_cfg = _cfg_get(cfg, "model", None) if cfg is not None else None
    if eos_id is None and model_cfg is not None:
        val = _cfg_get(model_cfg, "prefix_eos_token_id", None)
        if val is not None:
            eos_id = int(val)
    if pad_id is None and model_cfg is not None:
        val = _cfg_get(model_cfg, "prefix_pad_token_id", None)
        if val is not None:
            pad_id = int(val)
    if eos_id is None:
        eos_id = 0
    if pad_id is None:
        pad_id = 1
    return int(eos_id), int(pad_id)


def compute_token_unigram(data, vocab_size: int, max_tokens: int = 2_000_000, ignore_ids: tuple[int, ...] = ()):
    """Estimate pre-tokenizer token unigram distribution for repetition penalty allowance."""
    n = min(len(data), int(max_tokens))
    if n <= 0:
        return torch.full((vocab_size,), 1.0 / max(vocab_size, 1), dtype=torch.float32)
    if isinstance(data, torch.Tensor):
        sample = data[:n].detach().cpu().numpy().astype(np.int64)
    else:
        sample = np.asarray(data[:n], dtype=np.int64)
    sample = sample[(sample >= 0) & (sample < int(vocab_size))]
    counts = np.bincount(sample, minlength=int(vocab_size)).astype(np.float64)
    for tid in ignore_ids:
        if 0 <= int(tid) < int(vocab_size):
            counts[int(tid)] = 0.0
    total = max(float(counts.sum()), 1.0)
    return torch.from_numpy((counts / total).astype(np.float32))


def load_conditional_pairs(path: Path):
    """Load tokenized conditional (prefix_ids, target_ids) pairs saved via torch.save."""
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or "prefix_ids" not in obj or "target_ids" not in obj:
        raise ValueError(f"Expected dict with 'prefix_ids' and 'target_ids' in {path}")
    prefix_ids = obj["prefix_ids"]
    target_ids = obj["target_ids"]
    if len(prefix_ids) != len(target_ids):
        raise ValueError(f"Mismatched prefix/target counts in {path}: {len(prefix_ids)} vs {len(target_ids)}")
    if len(prefix_ids) == 0:
        raise ValueError(f"Empty conditional dataset: {path}")
    return obj


def sample_conditional_batch(dataset: dict, batch_size: int, device, pad_id: int | None = None):
    """Sample a random minibatch of padded (prefix_ids, target_ids, prefix_pad_mask)."""
    prefix_all = dataset["prefix_ids"]
    target_all = dataset["target_ids"]
    mask_all = dataset.get("prefix_pad_mask")
    n = prefix_all.shape[0]
    idx = torch.randint(0, n, (int(batch_size),))
    prefix = prefix_all[idx].to(device=device, dtype=torch.long)
    target = target_all[idx].to(device=device, dtype=torch.long)
    if mask_all is not None:
        pad_mask = mask_all[idx].to(device=device, dtype=torch.bool)
    elif pad_id is not None:
        pad_mask = prefix == int(pad_id)
    else:
        pad_mask = None
    return prefix, target, pad_mask


class EMA:
    """Exponential moving average of trainable model parameters with optional decay warmup."""

    def __init__(self, model, decay: float = 0.999, warmup: bool = True):
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.num_updates = 0
        self.shadow = {
            name: param.detach().clone().float()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def current_decay(self) -> float:
        if not self.warmup:
            return self.decay
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    @torch.no_grad()
    def update(self, model):
        self.num_updates += 1
        d = self.current_decay()
        shadows = []
        params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            shadows.append(self.shadow[name])
            params.append(param.detach())
        if not shadows:
            return
        if all(s.dtype == p.dtype and s.device == p.device for s, p in zip(shadows, params)):
            torch._foreach_mul_(shadows, d)
            torch._foreach_add_(shadows, params, alpha=1.0 - d)
        else:
            torch._foreach_mul_(shadows, d)
            for s, p in zip(shadows, params):
                s.add_(p.float(), alpha=1.0 - d)

    def apply_to(self, model):
        backup = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if not param.requires_grad or name not in self.shadow:
                    continue
                backup[name] = param.detach().clone()
                param.copy_(self.shadow[name].to(param.dtype))
        return backup

    def restore(self, model, backup):
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in backup:
                    param.copy_(backup[name])

    def state_dict(self):
        return {
            "decay": self.decay,
            "warmup": self.warmup,
            "num_updates": self.num_updates,
            "shadow": self.shadow,
        }

    def load_state_dict(self, state):
        if not state:
            return
        self.decay = float(state.get("decay", self.decay))
        self.warmup = bool(state.get("warmup", self.warmup))
        # Older checkpoints lacked num_updates; default high so resumed EMA stays at full decay.
        self.num_updates = int(state.get("num_updates", 1_000_000))
        shadow = state.get("shadow", {})
        for k, v in shadow.items():
            clean_k = _strip_orig_mod_key(k)
            if clean_k in self.shadow:
                self.shadow[clean_k].copy_(v.to(self.shadow[clean_k].device, dtype=self.shadow[clean_k].dtype))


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


def _strip_orig_mod_key(key: str) -> str:
    """Remove torch.compile wrapper segments (._orig_mod.) from a state_dict key."""
    return key.replace("._orig_mod.", ".").removeprefix("_orig_mod.")


def strip_orig_mod_prefix(state: dict) -> dict:
    """Return a state_dict with torch.compile `_orig_mod.` prefixes stripped."""
    if not any("_orig_mod." in k for k in state.keys()):
        return state
    return {_strip_orig_mod_key(k): v for k, v in state.items()}


def save_checkpoint(path: Path, model, optimizer=None, step=0, extra=None, scaler=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": strip_orig_mod_prefix(model.state_dict()),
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
    # write then rename: a disconnect mid-save (Colab/Drive) must not leave a half-written *_best.pt behind
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def prune_step_checkpoints(out_dir: Path, prefix: str, keep_last_k: int = 2) -> list[Path]:
    """Keep only the newest keep_last_k `<prefix>_step_<N>.pt` checkpoints to save Drive/disk space."""
    if keep_last_k <= 0:
        return []
    import re
    pat = re.compile(rf"^{re.escape(prefix)}_step_(\d+)\.pt$")
    numbered = []
    for p in Path(out_dir).iterdir():
        if not p.is_file():
            continue
        m = pat.match(p.name)
        if m:
            numbered.append((int(m.group(1)), p))
    numbered.sort(key=lambda item: item[0])
    removed = []
    if len(numbered) > keep_last_k:
        for _, p in numbered[:-keep_last_k]:
            try:
                p.unlink()
                removed.append(p)
            except OSError:
                pass
    return removed


def load_checkpoint(path: Path, model=None, optimizer=None, map_location="cpu", strict=True, scaler=None):
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    state = strip_orig_mod_prefix(state)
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


_TRANSFER_SKIP_PREFIXES = (
    "attn_mask_for_masking",
    "rope_cos",
    "rope_sin",
    "lvl_1L",
    "flex_lvl_full",
    "wp_prefix",
    "wp_1L",
)


def _remap_level_shifted_key(key: str, src_query_l0: bool, dst_query_l0: bool) -> tuple[str | None, bool]:
    """Remap per-level module keys when transferring between query_level0=False and True.

    Returns (target_key_or_None_if_drop, was_shifted).
    """
    shift = int(dst_query_l0) - int(src_query_l0)
    if shift == 0:
        return key, False
    for prefix in ("lm_heads.", "post_upsample_convs."):
        if key.startswith(prefix):
            rest = key[len(prefix):]
            idx_str, dot, tail = rest.partition(".")
            if idx_str.isdigit():
                new_idx = int(idx_str) + shift
                if new_idx < 0:
                    return None, True
                return f"{prefix}{new_idx}{dot}{tail}", True
    return key, False


def init_generator_from_checkpoint(path: Path, model, dst_cfg, map_location="cpu"):
    """Initialize generator weights from a base checkpoint, safely shifting level-indexed modules."""
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    src_state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    src_state = strip_orig_mod_prefix(src_state)
    src_cfg = ckpt.get("config") if isinstance(ckpt, dict) else None
    src_model_cfg = (src_cfg or {}).get("model", {}) if isinstance(src_cfg, dict) else {}

    src_query_l0 = bool(src_model_cfg.get("query_level0", False)) if src_model_cfg else False
    dst_query_l0 = bool(_cfg_get(dst_cfg.model, "query_level0", False))
    level_shift = int(dst_query_l0) - int(src_query_l0)

    # Guard against inferring wrong shift if checkpoint has no config metadata.
    if not src_model_cfg and "l0_queries" in src_state and not dst_query_l0:
        src_query_l0 = True
        level_shift = -1
    elif not src_model_cfg and "l0_queries" not in src_state and dst_query_l0:
        src_query_l0 = False
        level_shift = 1

    dst_state = model.state_dict()
    loaded = []
    shifted = []
    skipped_buffers = []
    skipped_mismatched = []

    for src_key, src_val in src_state.items():
        if any(src_key.startswith(p) for p in _TRANSFER_SKIP_PREFIXES):
            skipped_buffers.append(src_key)
            continue

        # Handle level encoding embedding table slice shift explicitly.
        if src_key == "transformer.wle.weight" and src_key in dst_state and level_shift != 0:
            dst_val = dst_state[src_key]
            if src_val.shape[1] == dst_val.shape[1]:
                src_start = max(0, -level_shift)
                dst_start = max(0, level_shift)
                n_copy = min(src_val.shape[0] - src_start, dst_val.shape[0] - dst_start)
                if n_copy > 0:
                    dst_clone = dst_val.clone()
                    dst_clone[dst_start:dst_start + n_copy].copy_(src_val[src_start:src_start + n_copy].to(dst_val.dtype))
                    dst_state[src_key] = dst_clone
                    loaded.append(src_key)
                    shifted.append(f"{src_key}[{src_start}:{src_start+n_copy}]->{dst_start}:{dst_start+n_copy}")
                    continue
            skipped_mismatched.append((src_key, tuple(src_val.shape), tuple(dst_val.shape)))
            continue

        # Skip tied codebook buffers (already built from the Stage 1 VQ-VAE) unless shape matches.
        dst_key, was_shifted = _remap_level_shifted_key(src_key, src_query_l0, dst_query_l0)
        if dst_key is None or dst_key not in dst_state:
            skipped_mismatched.append((src_key, tuple(src_val.shape), None))
            continue

        dst_val = dst_state[dst_key]
        if src_val.shape != dst_val.shape:
            skipped_mismatched.append((f"{src_key}->{dst_key}" if was_shifted else src_key, tuple(src_val.shape), tuple(dst_val.shape)))
            continue

        dst_state[dst_key] = src_val.to(device=dst_val.device, dtype=dst_val.dtype)
        loaded.append(dst_key)
        if was_shifted:
            shifted.append(f"{src_key}->{dst_key}")

    model.load_state_dict(dst_state, strict=False)
    loaded_set = set(loaded)
    kept_fresh = [
        k for k in dst_state.keys()
        if k not in loaded_set and not any(k.startswith(p) for p in _TRANSFER_SKIP_PREFIXES)
    ]
    return {
        "src_query_level0": src_query_l0,
        "dst_query_level0": dst_query_l0,
        "level_shift": level_shift,
        "loaded_count": len(loaded),
        "shifted_count": len(shifted),
        "shifted": shifted,
        "skipped_buffers": len(skipped_buffers),
        "skipped_mismatched": skipped_mismatched,
        "kept_fresh": kept_fresh,
    }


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


def is_xla(device) -> bool:
    return getattr(device, "type", str(device)) == "xla"


def _tpu_available() -> bool:
    """True only on a real TPU runtime (Colab TPU v5e-1 / v6e-1): torch_xla present AND TPU hints in the environment.
    A torch_xla install on a GPU/CPU box must not be mistaken for a TPU (it would give an XLA:CPU device)."""
    import importlib.util
    import os
    if importlib.util.find_spec("torch_xla") is None:
        return False
    hints = ("COLAB_TPU_ADDR", "TPU_NAME", "TPU_ACCELERATOR_TYPE", "TPU_WORKER_ID", "KAGGLE_TPU")
    if os.environ.get("PJRT_DEVICE", "").upper() == "TPU" or any(os.environ.get(h) for h in hints) \
            or os.path.exists("/dev/accel0") or os.path.exists("/dev/vfio/0"):
        os.environ.setdefault("PJRT_DEVICE", "TPU")
        try:
            import torch_xla.runtime as xr
            return str(xr.device_type()).upper() == "TPU"
        except Exception:
            return False
    return False


def get_device(requested: str | None = None):
    """Auto order: CUDA > TPU (torch_xla) > MPS > CPU. Override with `requested` or env NCM_DEVICE
    ('cuda', 'cpu', 'mps', 'tpu'/'xla', ...)."""
    import os
    requested = requested or os.environ.get("NCM_DEVICE") or None
    if requested and str(requested).lower() in ("tpu", "xla"):
        try:
            import torch_xla.core.xla_model as xm
        except ImportError as e:
            raise RuntimeError("device 'tpu' needs torch_xla (Colab TPU runtime)") from e
        return xm.xla_device()
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if _tpu_available():
        import torch_xla.core.xla_model as xm
        return xm.xla_device()
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_autocast(device, enabled, dtype="bf16"):
    if enabled and is_xla(device):
        return torch.autocast(device_type="xla", dtype=torch.bfloat16, enabled=True)  # TPUs: bf16 only
    if not enabled or device.type != "cuda":
        return torch.autocast(device_type=device.type, enabled=False)
    dt = torch.bfloat16 if dtype == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dt, enabled=True)


def xla_sync(device):
    """Cut the lazy XLA graph and run it (no-op elsewhere). Call once per optimizer step / eval batch."""
    if not is_xla(device):
        return
    try:
        import torch_xla
        torch_xla.sync()
    except (ImportError, AttributeError):  # older torch_xla
        import torch_xla.core.xla_model as xm
        xm.mark_step()
