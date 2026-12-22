"""Prompt-conditioned head for the VQ-VAE decoder (v4 copy mechanism).

Sits on top of the frozen decoder hidden states `dec_h` [B, T, D] and the frozen decoder output layer.
It attends to the prompt tokens (embedded with the frozen encoder `wte`) and adds a pointer bias:

    logits = output_layer(dec_h + delta) + gate(x) * copy_dist

`copy_dist[b, t, v]` = pointer attention mass on prompt positions holding token v. Every output projection
and the gate are zero-initialised (only these two: the rest of the head trains normally), so at step 0 the
logits equal the plain decoder exactly. Upstream weights get gradient from the second step on, once `out`/`gate`
have moved off zero.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.vae import LayerNorm, MLP


def _cfg(n_embd: int, n_head: int, dropout: float):
    return type("Cfg", (object,), {"n_embd": n_embd, "n_head": n_head, "bias": True, "dropout": dropout,
                                   "use_qk_norm": False})


class _CrossBlock(nn.Module):
    def __init__(self, d: int, n_head: int, dropout: float):
        super().__init__()
        self.n_head = n_head
        self.ln_q, self.ln_kv, self.ln_m = LayerNorm(d, bias=True), LayerNorm(d, bias=True), LayerNorm(d, bias=True)
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.o = nn.Linear(d, d, bias=False)
        self.mlp = MLP(_cfg(d, n_head, dropout))

    def forward(self, x, p, keep):
        """x [B,T,D], p [B,P,D], keep [B,P] bool (True = attendable). Rows with no keep attend to nothing."""
        B, T, D = x.shape
        P, H = p.size(1), self.n_head
        q = self.q(self.ln_q(x)).view(B, T, H, D // H).transpose(1, 2)
        pn = self.ln_kv(p)
        k = self.k(pn).view(B, P, H, D // H).transpose(1, 2)
        v = self.v(pn).view(B, P, H, D // H).transpose(1, 2)
        any_keep = keep.any(dim=-1)
        safe = keep | (~any_keep)[:, None]  # avoid NaN on fully-masked rows; their output is zeroed below
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=safe[:, None, None, :])
        y = y.transpose(1, 2).contiguous().view(B, T, D) * any_keep[:, None, None].to(y.dtype)
        x = x + self.o(y)
        return x + self.mlp(self.ln_m(x))


class PromptCopyHead(nn.Module):
    def __init__(self, dim: int = 512, n_head: int = 8, n_layer: int = 2, prompt_len: int = 256,
                 dropout: float = 0.1, special_ids: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)):
        super().__init__()
        self.dim, self.prompt_len = dim, prompt_len
        self.register_buffer("special_ids", torch.tensor(special_ids, dtype=torch.long), persistent=False)
        self.pos = nn.Embedding(prompt_len, dim)
        nn.init.normal_(self.pos.weight, std=0.02)
        # one bidirectional block so a prompt token knows its own context (e.g. "def name" vs a plain mention)
        from models.vae import Block
        self.prompt_enc = Block(_cfg(dim, n_head, dropout))
        self.blocks = nn.ModuleList([_CrossBlock(dim, n_head, dropout) for _ in range(n_layer)])
        self.ln_f = LayerNorm(dim, bias=True)
        self.out = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.out.weight)
        self.ptr_q = nn.Linear(dim, dim, bias=False)
        self.ptr_k = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim, 1, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, dec_h, base_logits, output_layer, wte, prefix_ids, prefix_pad_mask=None, use_prompt=True):
        """Returns logits [B,T,V]. use_prompt=False masks the whole prompt (the no-prompt control)."""
        B, T, D = dec_h.shape
        P = min(prefix_ids.size(1), self.prompt_len)
        ids = prefix_ids[:, :P]
        keep = ~(ids.unsqueeze(-1) == self.special_ids.view(1, 1, -1)).any(-1)  # drop pad/eos/special positions
        if prefix_pad_mask is not None:
            keep = keep & ~prefix_pad_mask[:, :P].to(torch.bool)
        if not use_prompt:
            keep = torch.zeros_like(keep)
        p = wte(ids) + self.pos(torch.arange(P, device=ids.device))
        p = self.prompt_enc(p)
        x = dec_h
        for blk in self.blocks:
            x = blk(x, p, keep)
        x = self.ln_f(x)
        logits = base_logits + output_layer(self.out(x))

        pq, pk = self.ptr_q(x).float(), self.ptr_k(p).float()
        ptr = torch.bmm(pq, pk.transpose(1, 2)) * (D ** -0.5)
        no_keep = ~keep.any(dim=-1)
        ptr = ptr.masked_fill((~keep | no_keep[:, None])[:, None, :], float("-inf"))
        attn = torch.softmax(ptr, dim=-1).masked_fill(no_keep[:, None, None], 0.0)
        # gate * copy_dist, scattered straight onto the logits (no dense [B,T,V] copy tensor)
        return logits.scatter_add(2, ids.unsqueeze(1).expand(B, T, P), (self.gate(x).float() * attn).to(logits.dtype))
