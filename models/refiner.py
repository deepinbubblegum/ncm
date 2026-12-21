"""Lightweight Causal Token Refinement Head for NCM VQ-VAE decoding.

Directly targets NCM's primary parallel decoding artifact (adjacent token doubling like
`== ==`, `sorted(sortedxs)`, `word word`, `เลือกเลือก`) by letting position `t` inspect the
preceding token `t-1` while reusing the frozen VQ-VAE input embeddings (`encoder.wte`) and
output projection (`decoder.output_layer`).

Total new parameters (~1.8M for d_model=256, n_layer=2) and starts at EXACT identity
(`out_proj` zero-initialized and scalar `gate=0.0`), so it can never degrade the base codec.
"""

from __future__ import annotations

import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.common import Block, LayerNorm

_IDENT_TOKEN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def build_ascii_ident_token_mask(
    pre_tokenizer,
    vocab_size: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return bool [vocab_size] mask marking non-special ASCII identifier tokens."""
    vocab = getattr(pre_tokenizer, "vocab", None)
    special_ids = set(int(v) for v in (getattr(pre_tokenizer, "special_token_ids", None) or {}).values())
    mask = torch.zeros(int(vocab_size), dtype=torch.bool, device=device)
    if not isinstance(vocab, dict):
        return mask
    for tid, raw in vocab.items():
        ti = int(tid)
        if not (0 <= ti < int(vocab_size)) or ti in special_ids:
            continue
        try:
            s = raw.decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else str(raw)
        except Exception:
            continue
        st = s.strip()
        if st and _IDENT_TOKEN_RE.match(st):
            mask[ti] = True
    return mask


class CausalTokenRefiner(nn.Module):
    """Tiny causal residual refiner over frozen VQ-VAE decoder hidden states."""

    def __init__(
        self,
        hidden_dim: int = 384,
        d_model: int = 256,
        n_layer: int = 2,
        n_head: int = 4,
        context_length: int = 512,
        dropout: float = 0.1,
        use_prefix_copy: bool = False,
        prefix_context_length: int = 256,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.d_model = int(d_model)
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)
        self.context_length = int(context_length)
        self.use_prefix_copy = bool(use_prefix_copy)
        self.prefix_context_length = int(prefix_context_length)

        self.h_proj = nn.Linear(self.hidden_dim, self.d_model, bias=True)
        self.tok_proj = nn.Linear(self.hidden_dim, self.d_model, bias=False)
        self.bos_emb = nn.Parameter(torch.zeros(1, 1, self.d_model))
        self.pos_emb = nn.Embedding(self.context_length, self.d_model)
        self.drop = nn.Dropout(float(dropout))

        _cfg = type("RefinerCfg", (object,), {
            "n_embd": self.d_model,
            "n_head": self.n_head,
            "bias": True,
            "dropout": float(dropout),
            "use_qk_norm": True,
        })
        self.blocks = nn.ModuleList([Block(config=_cfg) for _ in range(self.n_layer)])
        self.ln_f = LayerNorm(self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.hidden_dim, bias=False)
        # Zero-init out_proj with gate=1.0: exact identity at step 0 without dead zero-times-zero gradients.
        nn.init.zeros_(self.out_proj.weight)
        self.gate = nn.Parameter(torch.tensor(1.0))

        if self.use_prefix_copy:
            self.pfx_proj = nn.Linear(self.hidden_dim, self.d_model, bias=False)
            self.pfx_pos_emb = nn.Embedding(self.prefix_context_length, self.d_model)
            self.copy_ln = LayerNorm(self.d_model)
            self.copy_q = nn.Linear(self.d_model, self.d_model, bias=False)
            self.copy_k = nn.Linear(self.d_model, self.d_model, bias=False)
            self.copy_v = nn.Linear(self.d_model, self.d_model, bias=False)
            self.copy_ctx_proj = nn.Linear(self.d_model, self.d_model, bias=False)
            nn.init.zeros_(self.copy_ctx_proj.weight)
            self.ptr_q = nn.Linear(self.d_model, self.d_model, bias=False)
            self.ptr_k = nn.Linear(self.d_model, self.d_model, bias=False)
            self.copy_gate_proj = nn.Linear(self.d_model, 1, bias=True)
            nn.init.zeros_(self.copy_gate_proj.weight)
            # Small non-zero initial copy prob (~0.047) gives immediate gradients without disturbing base logits.
            nn.init.constant_(self.copy_gate_proj.bias, -3.0)

        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(self.context_length, self.context_length, dtype=torch.bool)).unsqueeze(0).unsqueeze(0),
            persistent=False,
        )

    def _encode_prefix(
        self,
        prefix_ids: torch.Tensor,
        wte: nn.Embedding,
        prefix_pad_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, P = prefix_ids.shape
        P_eff = min(P, self.prefix_context_length)
        p_ids = prefix_ids[:, :P_eff]
        p_pos = torch.arange(P_eff, device=p_ids.device, dtype=torch.long)
        p_h = self.pfx_proj(wte(p_ids)) + self.pfx_pos_emb(p_pos)
        if prefix_pad_mask is None:
            pad_mask = torch.zeros((B, P_eff), dtype=torch.bool, device=p_ids.device)
        else:
            pad_mask = prefix_pad_mask[:, :P_eff].to(device=p_ids.device, dtype=torch.bool)
        return p_h, pad_mask

    def _apply_prefix_copy(
        self,
        x: torch.Tensor,
        gen_logits: torch.Tensor,
        output_layer: nn.Linear,
        prefix_ids: torch.Tensor | None,
        wte: nn.Embedding,
        prefix_pad_mask: torch.Tensor | None = None,
        ident_token_mask: torch.Tensor | None = None,
        return_aux: bool = False,
        conf_threshold: float = 0.0,
    ):
        if not self.use_prefix_copy or prefix_ids is None:
            delta_h = self.out_proj(self.ln_f(x)) * self.gate
            out = gen_logits + output_layer(delta_h)
            return (out, None) if return_aux else out

        B, T, D = x.shape
        p_h, pad_mask = self._encode_prefix(prefix_ids, wte, prefix_pad_mask)
        P = p_h.shape[1]
        p_ids = prefix_ids[:, :P]
        # Avoid NaN softmax when a row is completely padded.
        all_pad = pad_mask.all(dim=-1, keepdim=True)
        safe_pad = pad_mask & (~all_pad)

        # Cross-attention context fusion
        xn = self.copy_ln(x)
        H = self.n_head
        hd = D // H
        q = self.copy_q(xn).view(B, T, H, hd).transpose(1, 2)
        k = self.copy_k(p_h).view(B, P, H, hd).transpose(1, 2)
        v = self.copy_v(p_h).view(B, P, H, hd).transpose(1, 2)
        attn_mask = (~safe_pad)[:, None, None, :]  # True = attend
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        ctx = ctx.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.copy_ctx_proj(ctx)

        xf = self.ln_f(x)
        delta_h = self.out_proj(xf) * self.gate
        vocab_logits = gen_logits + output_layer(delta_h)

        # Restrict pointer-generator copies to non-pad ASCII identifier tokens when mask is provided.
        if ident_token_mask is not None:
            im = ident_token_mask.to(device=p_ids.device, dtype=torch.bool)
            ptr_invalid = pad_mask | (~im[p_ids.clamp(0, im.numel() - 1)])
        else:
            ptr_invalid = pad_mask
        all_invalid = ptr_invalid.all(dim=-1, keepdim=True)
        safe_ptr_invalid = ptr_invalid & (~all_invalid)

        pq = self.ptr_q(xf).float()
        pk = self.ptr_k(p_h).float()
        ptr_logits = torch.bmm(pq, pk.transpose(1, 2)) * (D ** -0.5)
        ptr_logits = ptr_logits.masked_fill(safe_ptr_invalid.unsqueeze(1), float("-inf"))
        attn_probs = F.softmax(ptr_logits, dim=-1)
        attn_probs = attn_probs.masked_fill(all_invalid.unsqueeze(1), 0.0)

        V = vocab_logits.size(-1)
        copy_dist = vocab_logits.new_zeros((B, T, V), dtype=torch.float32)
        copy_dist.scatter_add_(2, p_ids.unsqueeze(1).expand(B, T, P), attn_probs)

        p_copy = torch.sigmoid(self.copy_gate_proj(xf).float())
        p_copy = p_copy.masked_fill(all_invalid.unsqueeze(1), 0.0)
        base_probs = F.softmax(vocab_logits.float(), dim=-1)
        mixed = (1.0 - p_copy) * base_probs + p_copy * copy_dist
        out = mixed.clamp_min(1e-12).log().to(vocab_logits.dtype)

        if conf_threshold and float(conf_threshold) > 0.0:
            raw_base_max = F.softmax(gen_logits.float(), dim=-1).amax(dim=-1, keepdim=True)
            keep_base = raw_base_max >= float(conf_threshold)
            out = torch.where(keep_base, gen_logits, out)

        if return_aux:
            return out, {"p_copy": p_copy, "attn_probs": attn_probs, "p_ids": p_ids, "ptr_valid": ~ptr_invalid}
        return out

    def _causal_hidden(self, dec_hidden: torch.Tensor, prev_tok_emb: torch.Tensor) -> torch.Tensor:
        """Compute causal residual hidden states [B, T, d_model]."""
        B, T, _ = dec_hidden.shape
        pos = torch.arange(T, device=dec_hidden.device, dtype=torch.long)
        x = self.h_proj(dec_hidden) + self.tok_proj(prev_tok_emb) + self.pos_emb(pos)
        x = self.drop(x)
        mask = self.causal_mask[:, :, :T, :T].to(device=dec_hidden.device)
        for blk in self.blocks:
            x = blk(x, attn_mask=mask)
        return x

    def forward(
        self,
        dec_hidden: torch.Tensor,
        base_logits: torch.Tensor,
        prev_ids: torch.Tensor,
        wte: nn.Embedding,
        output_layer: nn.Linear,
        *,
        has_bos: bool = False,
        prefix_ids: torch.Tensor | None = None,
        prefix_pad_mask: torch.Tensor | None = None,
        ident_token_mask: torch.Tensor | None = None,
        return_aux: bool = False,
        conf_threshold: float = 0.0,
    ):
        """Teacher-forced forward pass returning refined logits [B, T, V].

        If `has_bos=False`, `prev_ids` is expected to be the unshifted sequence `[t_0, t_1, ..., t_{T-1}]`
        and a learned BOS vector is prepended while shifting right by 1 position.
        """
        B, T, _ = dec_hidden.shape
        if has_bos:
            x = self._causal_hidden(dec_hidden, wte(prev_ids[:, :T]))
        elif T > 1:
            emb_shifted = wte(prev_ids[:, : T - 1])
            bos = self.bos_emb.to(dtype=emb_shifted.dtype, device=emb_shifted.device).expand(B, 1, -1)
            pos = torch.arange(T, device=dec_hidden.device, dtype=torch.long)
            tok_part = torch.cat([bos, self.tok_proj(emb_shifted)], dim=1)
            x = self.drop(self.h_proj(dec_hidden) + tok_part + self.pos_emb(pos))
            mask = self.causal_mask[:, :, :T, :T].to(device=dec_hidden.device)
            for blk in self.blocks:
                x = blk(x, attn_mask=mask)
        else:
            bos = self.bos_emb.to(dtype=dec_hidden.dtype, device=dec_hidden.device).expand(B, 1, -1)
            pos = torch.arange(1, device=dec_hidden.device, dtype=torch.long)
            x = self.drop(self.h_proj(dec_hidden) + bos + self.pos_emb(pos))
            mask = self.causal_mask[:, :, :1, :1].to(device=dec_hidden.device)
            for blk in self.blocks:
                x = blk(x, attn_mask=mask)
        return self._apply_prefix_copy(
            x, base_logits, output_layer, prefix_ids, wte, prefix_pad_mask,
            ident_token_mask=ident_token_mask, return_aux=return_aux, conf_threshold=conf_threshold,
        )

    @torch.inference_mode()
    def refine_parallel(
        self,
        dec_hidden: torch.Tensor,
        base_logits: torch.Tensor,
        wte: nn.Embedding,
        output_layer: nn.Linear,
        *,
        base_tokens: torch.Tensor | None = None,
        prefix_ids: torch.Tensor | None = None,
        prefix_pad_mask: torch.Tensor | None = None,
        ident_token_mask: torch.Tensor | None = None,
        conf_threshold: float = 0.0,
    ) -> torch.Tensor:
        """One-pass parallel refinement conditioned on base_logits argmax (fast: ~1-2 ms)."""
        toks = base_logits.argmax(dim=-1) if base_tokens is None else base_tokens
        return self.forward(
            dec_hidden, base_logits, toks, wte, output_layer,
            has_bos=False, prefix_ids=prefix_ids, prefix_pad_mask=prefix_pad_mask,
            ident_token_mask=ident_token_mask, conf_threshold=conf_threshold,
        )

    @torch.inference_mode()
    def refine_causal(
        self,
        dec_hidden: torch.Tensor,
        base_logits: torch.Tensor,
        wte: nn.Embedding,
        output_layer: nn.Linear,
        *,
        temperature: float = 0.0,
        top_k: int = 0,
        prefix_ids: torch.Tensor | None = None,
        prefix_pad_mask: torch.Tensor | None = None,
        ident_token_mask: torch.Tensor | None = None,
        conf_threshold: float = 0.0,
    ) -> torch.Tensor:
        """Sequential causal refinement so each token sees the ACTUAL refined predecessor."""
        B, T, _ = dec_hidden.shape
        device = dec_hidden.device
        out_ids = torch.empty((B, T), dtype=torch.long, device=device)
        bos = self.bos_emb.to(dtype=dec_hidden.dtype, device=device).expand(B, 1, -1)
        h_part = self.h_proj(dec_hidden)
        pos_all = self.pos_emb(torch.arange(T, device=device, dtype=torch.long)).unsqueeze(0)
        tok_part = torch.empty((B, T, self.d_model), dtype=dec_hidden.dtype, device=device)
        tok_part[:, :1, :] = bos

        for t in range(T):
            x = h_part[:, : t + 1, :] + tok_part[:, : t + 1, :] + pos_all[:, : t + 1, :]
            mask = self.causal_mask[:, :, : t + 1, : t + 1].to(device=device)
            for blk in self.blocks:
                x = blk(x, attn_mask=mask)
            step_logits = self._apply_prefix_copy(
                x[:, -1:, :], base_logits[:, t : t + 1, :], output_layer, prefix_ids, wte, prefix_pad_mask,
                ident_token_mask=ident_token_mask, conf_threshold=conf_threshold,
            ).squeeze(1)
            if temperature and temperature > 0.0:
                sl = step_logits.float() / float(temperature)
                if top_k and top_k > 0:
                    kth = torch.topk(sl, min(int(top_k), sl.size(-1))).values[:, -1:]
                    sl = sl.masked_fill(sl < kth, float("-inf"))
                tok = torch.multinomial(F.softmax(sl, dim=-1), num_samples=1).squeeze(-1)
            else:
                tok = step_logits.argmax(dim=-1)
            out_ids[:, t] = tok
            if t + 1 < T:
                tok_part[:, t + 1 : t + 2, :] = self.tok_proj(wte(tok).unsqueeze(1))
        return out_ids

    def get_config(self) -> dict:
        cfg = {
            "hidden_dim": self.hidden_dim,
            "d_model": self.d_model,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
            "context_length": self.context_length,
        }
        if self.use_prefix_copy:
            cfg["use_prefix_copy"] = True
            cfg["prefix_context_length"] = self.prefix_context_length
        return cfg
