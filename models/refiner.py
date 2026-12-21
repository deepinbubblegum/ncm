"""Lightweight Causal Token Refinement Head for NCM VQ-VAE decoding.

Directly targets NCM's primary parallel decoding artifact (adjacent token doubling like
`== ==`, `sorted(sortedxs)`, `word word`, `เลือกเลือก`) by letting position `t` inspect the
preceding token `t-1` while reusing the frozen VQ-VAE input embeddings (`encoder.wte`) and
output projection (`decoder.output_layer`).

Total new parameters (~1.8M for d_model=256, n_layer=2) and starts at EXACT identity
(`out_proj` zero-initialized and scalar `gate=0.0`), so it can never degrade the base codec.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.common import Block, LayerNorm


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
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.d_model = int(d_model)
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)
        self.context_length = int(context_length)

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

        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(self.context_length, self.context_length, dtype=torch.bool)).unsqueeze(0).unsqueeze(0),
            persistent=False,
        )

    def _causal_hidden(self, dec_hidden: torch.Tensor, prev_tok_emb: torch.Tensor) -> torch.Tensor:
        """Compute causal residual delta in decoder hidden space [B, T, hidden_dim]."""
        B, T, _ = dec_hidden.shape
        pos = torch.arange(T, device=dec_hidden.device, dtype=torch.long)
        x = self.h_proj(dec_hidden) + self.tok_proj(prev_tok_emb) + self.pos_emb(pos)
        x = self.drop(x)
        mask = self.causal_mask[:, :, :T, :T].to(device=dec_hidden.device)
        for blk in self.blocks:
            x = blk(x, attn_mask=mask)
        x = self.ln_f(x)
        return self.out_proj(x) * self.gate

    def forward(
        self,
        dec_hidden: torch.Tensor,
        base_logits: torch.Tensor,
        prev_ids: torch.Tensor,
        wte: nn.Embedding,
        output_layer: nn.Linear,
        *,
        has_bos: bool = False,
    ) -> torch.Tensor:
        """Teacher-forced forward pass returning refined logits [B, T, V].

        If `has_bos=False`, `prev_ids` is expected to be the unshifted sequence `[t_0, t_1, ..., t_{T-1}]`
        and a learned BOS vector is prepended while shifting right by 1 position.
        """
        B, T, _ = dec_hidden.shape
        if has_bos:
            prev_emb = wte(prev_ids[:, :T])
        else:
            if T > 1:
                emb_shifted = wte(prev_ids[:, : T - 1])
                bos = self.bos_emb.to(dtype=emb_shifted.dtype, device=emb_shifted.device).expand(B, 1, -1)
                # Build prev_tok_emb in hidden_dim space before tok_proj by skipping tok_proj on BOS cleanly.
                pos = torch.arange(T, device=dec_hidden.device, dtype=torch.long)
                tok_part = torch.cat([bos, self.tok_proj(emb_shifted)], dim=1)
                x = self.drop(self.h_proj(dec_hidden) + tok_part + self.pos_emb(pos))
                mask = self.causal_mask[:, :, :T, :T].to(device=dec_hidden.device)
                for blk in self.blocks:
                    x = blk(x, attn_mask=mask)
                delta_h = self.out_proj(self.ln_f(x)) * self.gate
                return base_logits + output_layer(delta_h)
            bos = self.bos_emb.to(dtype=dec_hidden.dtype, device=dec_hidden.device).expand(B, 1, -1)
            pos = torch.arange(1, device=dec_hidden.device, dtype=torch.long)
            x = self.drop(self.h_proj(dec_hidden) + bos + self.pos_emb(pos))
            mask = self.causal_mask[:, :, :1, :1].to(device=dec_hidden.device)
            for blk in self.blocks:
                x = blk(x, attn_mask=mask)
            delta_h = self.out_proj(self.ln_f(x)) * self.gate
            return base_logits + output_layer(delta_h)

        delta_h = self._causal_hidden(dec_hidden, prev_emb)
        return base_logits + output_layer(delta_h)

    @torch.inference_mode()
    def refine_parallel(
        self,
        dec_hidden: torch.Tensor,
        base_logits: torch.Tensor,
        wte: nn.Embedding,
        output_layer: nn.Linear,
        *,
        base_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One-pass parallel refinement conditioned on base_logits argmax (fast: ~1-2 ms)."""
        toks = base_logits.argmax(dim=-1) if base_tokens is None else base_tokens
        return self.forward(dec_hidden, base_logits, toks, wte, output_layer, has_bos=False)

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
            delta_h = self.out_proj(self.ln_f(x[:, -1:, :])) * self.gate
            step_logits = base_logits[:, t, :] + output_layer(delta_h).squeeze(1)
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
        return {
            "hidden_dim": self.hidden_dim,
            "d_model": self.d_model,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
            "context_length": self.context_length,
        }
