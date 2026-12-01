"""A small pre-norm decoder-only transformer and a helper to pre-train it.

The autoencoders are trained on the residual stream after block
``HOOK_LAYER``. Everything here is plain PyTorch so the hook point is easy to
move.
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sparselab.config import TransformerConfig

# Index (0-based) of the block whose output we cache. Layer 2 of 4 sits in the
# middle of the network, where features are abstract but not yet task-specific.
HOOK_LAYER = 2


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal mask."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # [b, t, d] -> [b, heads, t, head_dim]
        q, k, v = (z.view(b, t, self.n_heads, self.head_dim).transpose(1, 2) for z in (q, k, v))
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(b, t, d)
        return self.proj(out)


class MLP(nn.Module):
    """Two-layer feed-forward block with GELU."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.up = nn.Linear(cfg.d_model, cfg.d_mlp)
        self.down = nn.Linear(cfg.d_mlp, cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.up(x)))


class Block(nn.Module):
    """Pre-norm residual block: attention then MLP."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyTransformer(nn.Module):
    """Decoder-only language model with a residual-stream hook."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # tie input and output embeddings
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """GPT-style init: small normal weights, zero biases."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, tokens: torch.Tensor, return_hook: bool = False,
                stop_at_hook: bool = False):
        """Run the model.

        With ``return_hook`` the residual stream after block ``HOOK_LAYER`` is
        returned alongside the logits; with ``stop_at_hook`` the forward pass
        ends there (logits is then None), which saves compute during extraction.
        """
        b, t = tokens.shape
        if t > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {t} exceeds max_seq_len {self.cfg.max_seq_len}")
        pos = torch.arange(t, device=tokens.device)
        x = self.tok_emb(tokens) + self.pos_emb(pos)[None, :, :]
        hook = None
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i == HOOK_LAYER:
                hook = x
                if stop_at_hook:
                    return None, hook
        logits = self.head(self.ln_f(x))
        return (logits, hook) if return_hook else logits

    @torch.no_grad()
    def collect_activations(self, tokens: torch.Tensor,
                            valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return hook activations as ``[n_tokens, d_model]``, padding removed."""
        _, hook = self.forward(tokens, stop_at_hook=True)
        flat = hook.reshape(-1, hook.shape[-1])
        if valid_mask is not None:
            flat = flat[valid_mask.reshape(-1)]
        return flat


def language_model_loss(logits: torch.Tensor, tokens: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
    """Next-token cross-entropy that ignores padding targets."""
    pred = logits[:, :-1, :].reshape(-1, logits.shape[-1])
    target = tokens[:, 1:].reshape(-1)
    return F.cross_entropy(pred, target, ignore_index=pad_id)


def train_language_model(
    model: TinyTransformer,
    batch_fn: Callable[[int], Tuple[torch.Tensor, torch.Tensor]],
    steps: int,
    batch_size: int,
    lr: float = 3e-3,
    device: str = "cpu",
) -> float:
    """Pre-train ``model`` on synthetic batches and return the final loss."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    last = math.nan
    for step in range(1, steps + 1):
        tokens, _ = batch_fn(batch_size)
        tokens = tokens.to(device)
        loss = language_model_loss(model(tokens), tokens)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last = float(loss.item())
    model.eval()
    return last
