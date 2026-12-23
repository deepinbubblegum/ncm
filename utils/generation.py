"""Shared model loading, sampling and decoding for generation and evaluation."""

from pathlib import Path

import torch
from omegaconf import OmegaConf

from models.next_concept import NextConceptTransformer
from tokenization.vqvae_tokenizer import VQVAETokenizer
from utils.fast_generation import CUDAGraphRunner, enable_resize_matmuls, fuse_token_picker
from utils.inference import positive_temperature
from utils.misc import default_device, wide_float
from utils.train_utils import strip_orig_mod_prefix


_ADJ_EXEMPT_PUNCT = set("()[]{},.:;")


def build_adjacency_exempt_mask(pre_tokenizer, vocab_size: int, device, dtype):
    """Return [vocab_size] float mask (1.0=penalize, 0.0=exempt whitespace/newline/brackets/pad/eos)."""
    vocab = getattr(pre_tokenizer, "vocab", None)
    if not isinstance(vocab, dict):
        return None
    mask = torch.ones(int(vocab_size), dtype=dtype, device=device)
    for tid in (getattr(pre_tokenizer, "eos_token_id", None), getattr(pre_tokenizer, "pad_token_id", None)):
        if tid is not None and 0 <= int(tid) < int(vocab_size):
            mask[int(tid)] = 0.0
    for tid, raw in vocab.items():
        if not (0 <= int(tid) < int(vocab_size)):
            continue
        try:
            s = raw.decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else str(raw)
        except Exception:
            continue
        if s and all(ch.isspace() or ch in _ADJ_EXEMPT_PUNCT for ch in s):
            mask[int(tid)] = 0.0
    return mask


def make_token_picker(frequency, deficit, adjacency, allowance, adjacency_exempt_mask=None):
    """Build the reference decoder, also used as the fused kernel's fallback."""
    def pick(logits):
        if frequency <= 0 and not adjacency:
            return logits.argmax(-1)
        batch, length, vocab = logits.shape
        dtype = wide_float(logits.device)
        logits = logits.to(dtype)
        allow = (allowance[:vocab] * length)[None, :] if allowance is not None else None
        exempt = adjacency_exempt_mask[:vocab].to(device=logits.device, dtype=dtype) if adjacency_exempt_mask is not None else None
        strength = adjacency[0] if adjacency else 0.0
        window = int(adjacency[1]) if adjacency and len(adjacency) > 1 else 1
        decay = adjacency[2] if adjacency and len(adjacency) > 2 else 1.0
        counts = torch.zeros(batch, vocab, dtype=dtype, device=logits.device)
        output = torch.empty(batch, length, dtype=torch.long, device=logits.device)
        history = []
        for position in range(length):
            step = logits[:, position, :].clone()
            if frequency > 0:
                excess = (counts - allow).clamp_min(0.0) if allow is not None else counts
                step -= frequency * excess
                if deficit > 0 and allow is not None:
                    step += deficit * ((length - position) / length) * (allow - counts).clamp_min(0.0)
            for distance, token in enumerate(reversed(history[-window:])):
                pen = torch.full((batch, 1), -strength * decay ** distance, dtype=dtype, device=logits.device)
                if exempt is not None:
                    pen = pen * exempt[token][:, None]
                step.scatter_add_(1, token[:, None], pen)
            token = step.argmax(-1)
            output[:, position] = token
            history.append(token)
            counts.scatter_add_(1, token[:, None], torch.ones(
                batch, 1, dtype=dtype, device=logits.device))
        return output
    return pick


class Generator:
    """One frozen codec and generator; no scoring models or dataset dependencies."""

    def __init__(self, config, checkpoint_dir, options, *, trajectory=False):
        self.config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
        self.options = options
        self.trajectory = trajectory
        self.checkpoint_dir = Path(checkpoint_dir)
        config = self.config
        config.tokenizer.vqvae.checkpoint_path = str(self.checkpoint_dir / config.checkpoints.tokenizer)
        for key, name in (('vocab_file_path', 'bpe_vocab'), ('merges_file_path', 'bpe_merges')):
            if config.checkpoints.get(name):
                config.tokenizer.pre_tokenizer[key] = str(self.checkpoint_dir / config.checkpoints[name])
        self.device = default_device()
        is_cuda = self.device.type == 'cuda'
        wide_dtype = wide_float(self.device)
        self._use_bf16 = (options.precision == 'bf16' and is_cuda)
        self.tokenizer = VQVAETokenizer.from_config(config.tokenizer)
        codec = self.tokenizer.vqvae.to(self.device).eval()
        self.model = NextConceptTransformer(vqvae_local=codec, config=config.model).to(self.device).eval()
        checkpoint = torch.load(self.checkpoint_dir / config.checkpoints.generator,
                                map_location='cpu', weights_only=True)
        self.model.load_state_dict(strip_orig_mod_prefix(checkpoint['model']), strict=True)

        def tensor(spec):
            path, _, reference = str(spec).partition(':')
            value = checkpoint if path == config.checkpoints.generator else torch.load(
                self.checkpoint_dir / path, map_location='cpu', weights_only=True)
            for key in reference.split('.') if reference else []:
                if not isinstance(value, dict) or key not in value:
                    return None
                value = value[key]
            return value.to(self.device, wide_dtype)

        settings = config.generation
        self.allowance = tensor(settings.frequency_allowance) if settings.get('frequency_allowance') else None
        if settings.get('frequency_allowance') and self.allowance is None:
            print(f"warning: optional frequency_allowance '{settings.frequency_allowance}' not found; continuing without it")
        level0_spec = settings.get('level0_unigram')
        if not level0_spec:
            # Convenience fallback for locally assembled models.
            default_unigram = self.checkpoint_dir / 'level0_unigram.pt'
            if default_unigram.exists():
                level0_spec = 'level0_unigram.pt:level0_unigram'
        l0_t = tensor(level0_spec) if level0_spec else None
        if level0_spec and l0_t is None:
            print(f"warning: optional level0_unigram '{level0_spec}' not found; continuing without it")
        self.initial_probabilities = l0_t.float() if l0_t is not None else None
        self.eos = self.tokenizer.pre_tokenizer.eos_token_id
        self.pad = self.tokenizer.pre_tokenizer.pad_token_id
        st = getattr(self.tokenizer.pre_tokenizer, 'special_tokens', {}) or {}
        has_think_tags = any(k in st for k in ('think_start', 'think_end', 'answer_start', 'answer_end'))
        self.preserve_special_tags = bool(settings.get('preserve_special_tags', has_think_tags))
        # Existing evaluation configs retain their FLM compatibility default.
        self.cut_at_eos = bool(settings.get('cut_at_eos',
            OmegaConf.select(config, 'eval.metric') != 'genppl_flm'))
        self.sampling = dict(
            temperature=float(settings.get('temperature', 1.0)),
            top_k=int(settings.get('top_k', 1)), top_p=float(settings.get('top_p', 0.0)),
            cfg_scale=float(settings.get('cfg_scale', 0.0)), cfg_null_eos=self.eos,
            soft_decisions=bool(settings.get('soft_decisions', False)),
            soft_temperature=positive_temperature(settings.get('soft_temperature', 1.0)),
            soft_entropy_threshold=float(settings.get('soft_entropy_threshold', 0.0)),
            use_kv_cache=options.kv_cache, return_latent=True, return_trajectory=trajectory,
        )
        frequency = float(settings.get('frequency_penalty', 0.0))
        deficit = float(settings.get('frequency_deficit', 0.0))
        adjacency = [float(v) for v in str(settings.adjacency_penalty).split(',')] if settings.get('adjacency_penalty') else None
        exempt_mask = None
        if adjacency and bool(settings.get('adjacency_exempt_syntax', True)):
            in_vocab = int(config.tokenizer.vqvae.in_vocab_size)
            exempt_mask = build_adjacency_exempt_mask(self.tokenizer.pre_tokenizer, in_vocab, self.device, wide_dtype)
        picker = make_token_picker(frequency, deficit, adjacency, self.allowance, adjacency_exempt_mask=exempt_mask)
        self.decoder = codec.decoder
        if options.resize_matmul:
            enable_resize_matmuls(codec.vq)
        compiled = False
        if options.compile and is_cuda:
            import importlib.util
            if importlib.util.find_spec("triton") is None:
                print("warning: torch.compile disabled because Triton is not installed")
                options.compile = False
        if options.compile and is_cuda:
            try:
                torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)
                torch._dynamo.config.accumulated_cache_size_limit = max(
                    torch._dynamo.config.accumulated_cache_size_limit, 512)
                self.model.transformer.blocks = torch.nn.ModuleList([
                    torch.compile(block, fullgraph=True, dynamic=True)
                    for block in self.model.transformer.blocks
                ])
                self.decoder = torch.compile(self.decoder, fullgraph=True, dynamic=False)
                picker = torch.compile(picker, fullgraph=True, dynamic=False)
                compiled = True
            except Exception as e:
                print(f"warning: torch.compile disabled due to: {e}")
                options.compile = False
        self.pick_tokens = picker if exempt_mask is not None else fuse_token_picker(picker, frequency, deficit, adjacency, self.allowance)
        self.thai_mask = None
        if bool(settings.get('script_guard', False)):  # v4.1: needs the host-side draft text, so no CUDA graphs
            from utils.code_guards import thai_token_mask
            self.thai_mask = thai_token_mask(self.tokenizer.pre_tokenizer, int(config.tokenizer.vqvae.in_vocab_size))
        self.refiner = None
        self.refiner_ident_mask = None
        self.refiner_conf_threshold = float(settings.get('refiner_conf_threshold', 0.0) or 0.0)
        self.refiner_mode = str(settings.get('refiner_mode', 'parallel'))
        ref_spec = settings.get('refiner_checkpoint')
        if ref_spec and self.refiner_mode == 'causal' and self.thai_mask is not None:
            # refine_causal picks tokens itself, so the guard would silently not run
            raise ValueError("generation.script_guard is not supported with refiner_mode: causal (use parallel)")
        if ref_spec:
            from models.refiner import CausalTokenRefiner, build_ascii_ident_token_mask
            ref_path = self.checkpoint_dir / str(ref_spec) if not Path(str(ref_spec)).is_absolute() else Path(str(ref_spec))
            rckpt = torch.load(ref_path, map_location='cpu', weights_only=False)
            rcfg = rckpt['refiner_config']
            self.refiner = CausalTokenRefiner(**rcfg).to(self.device).eval()
            self.refiner.load_state_dict(strip_orig_mod_prefix(rckpt['model']), strict=True)
            if getattr(self.refiner, 'use_prefix_copy', False):
                in_vocab = int(config.tokenizer.vqvae.in_vocab_size)
                self.refiner_ident_mask = build_ascii_ident_token_mask(self.tokenizer.pre_tokenizer, in_vocab, device=self.device)
            print(f"loaded CausalTokenRefiner from {ref_path} (mode={self.refiner_mode}, prefix_copy={self.refiner.use_prefix_copy}, gate={float(self.refiner.gate.item()):.4f})")
        use_graphs = (bool(getattr(options, "cuda_graphs", False)) and is_cuda and compiled and (self.refiner is None)
                      and self.thai_mask is None)
        if bool(getattr(options, "cuda_graphs", False)) and is_cuda and not compiled:
            print("warning: disabling CUDA graphs because compile is disabled/unavailable")
        self.generate_tokens = CUDAGraphRunner(self._generate) if use_graphs else self._generate

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self._use_bf16)

    @torch.inference_mode()
    def _generate(self, prefix, initial_codes=None):
        with self.autocast():
            _, latent = self.model.generate(initial_codes, prefix, **self.sampling)
            final_latent = latent[:, -1] if self.trajectory else latent
            if self.refiner is not None:
                codec = self.tokenizer.vqvae
                dec_h = codec.decoder.forward_hidden(final_latent)
                base_logits = codec.decoder.output_layer(dec_h)
                pfx_pad = (prefix == self.pad) if self.pad is not None else None
                if self.refiner_mode == 'causal':
                    tokens = self.refiner.refine_causal(
                        dec_h, base_logits, codec.encoder.wte, codec.decoder.output_layer,
                        prefix_ids=prefix, prefix_pad_mask=pfx_pad,
                        ident_token_mask=self.refiner_ident_mask, conf_threshold=self.refiner_conf_threshold,
                    )
                else:
                    base_tok = self.pick_tokens(base_logits)
                    ref_logits = self.refiner.refine_parallel(
                        dec_h, base_logits, codec.encoder.wte, codec.decoder.output_layer,
                        base_tokens=base_tok, prefix_ids=prefix, prefix_pad_mask=pfx_pad,
                        ident_token_mask=self.refiner_ident_mask, conf_threshold=self.refiner_conf_threshold,
                    )
                    tokens = self.pick_tokens(self._script_guard(ref_logits))
            else:
                tokens = self.pick_tokens(self._script_guard(self.decoder(final_latent)))
        return (tokens, latent) if self.trajectory else tokens

    def _script_guard(self, logits):
        if self.thai_mask is None:
            return logits
        from utils.code_guards import apply_script_guard
        return apply_script_guard(logits, self.tokenizer.pre_tokenizer, self.thai_mask)

    def decode(self, ids, *, cut_at_eos=None):
        ids = list(ids)
        cut = self.cut_at_eos if cut_at_eos is None else cut_at_eos
        if cut and self.eos in ids:
            ids = ids[:ids.index(self.eos)]
        cleaned = [token for token in ids if token not in (self.eos, self.pad)]
        return self.tokenizer.pre_tokenizer.decode(
            cleaned, skip_special_tokens=not self.preserve_special_tags)

    @torch.inference_mode()
    def decode_trajectory(self, latents, final_tokens):
        """Decode the actual hard or soft latent saved after each level."""
        codec = self.tokenizer.vqvae
        with self.autocast():
            for level, length in enumerate(codec.vq.levels):
                if level == len(codec.vq.levels) - 1:
                    # Reuse the captured output to avoid BF16 differences from a second decode.
                    yield level + 1, int(length), final_tokens.tolist()
                    break
                ids = self.pick_tokens(self.decoder(latents[:, level])).tolist()
                yield level + 1, int(length), ids
