"""Sparse autoencoders: ReLU+L1, top-k and gated variants.

All variants share one parameterisation::

    pre   = (x - b_dec) @ W_enc + b_enc
    x_hat = features @ W_dec + b_dec

and differ only in how ``features`` is derived from ``pre``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from sparselab.config import SAEConfig

# A feature that has not fired for this many steps is "dead" as far as the
# top-k auxiliary loss is concerned. It is a cheap, short-horizon signal;
# the longer resampling window lives in sparselab.resample.
AUX_DEAD_STEPS = 1000


@dataclass
class SAEOutput:
    """Everything a loss function might need from one forward pass."""

    x_hat: torch.Tensor                       # [b, d_in] reconstruction
    features: torch.Tensor                    # [b, n_features] sparse codes
    pre_acts: torch.Tensor                    # [b, n_features] before the nonlinearity
    aux_x_hat: Optional[torch.Tensor] = None  # reconstruction from dead features (top-k)
    gate_x_hat: Optional[torch.Tensor] = None  # reconstruction through the gate path (gated)


class BaseSAE(nn.Module):
    """Parameters, decoder normalisation and activity tracking shared by all variants."""

    def __init__(self, cfg: SAEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d, n = cfg.d_in, cfg.n_features
        self.W_enc = nn.Parameter(torch.empty(d, n))
        self.b_enc = nn.Parameter(torch.zeros(n))
        self.W_dec = nn.Parameter(torch.empty(n, d))
        self.b_dec = nn.Parameter(torch.zeros(d))
        # Steps since each feature last produced a non-zero code. Not a
        # parameter, but saved with the checkpoint.
        self.register_buffer("steps_since_active", torch.zeros(n, dtype=torch.long))
        self._init_weights()

    @torch.no_grad()
    def _init_weights(self) -> None:
        """Random unit-norm decoder rows; encoder is the transpose when tied."""
        nn.init.kaiming_uniform_(self.W_dec, a=5 ** 0.5)
        self.W_dec.data = self.W_dec.data / self.W_dec.data.norm(dim=1, keepdim=True)
        if self.cfg.tied_init:
            self.W_enc.data = self.W_dec.data.t().clone()
        else:
            nn.init.kaiming_uniform_(self.W_enc, a=5 ** 0.5)

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        """Project every decoder row back to unit norm (call after each step)."""
        norms = self.W_dec.data.norm(dim=1, keepdim=True).clamp_min(1e-8)
        self.W_dec.data = self.W_dec.data / norms

    @torch.no_grad()
    def remove_parallel_grad_(self) -> None:
        """Drop the gradient component along each decoder row.

        Without this, the optimizer fights the unit-norm projection and wastes
        part of every update.
        """
        if self.W_dec.grad is None:
            return
        rows = self.W_dec.data
        parallel = (self.W_dec.grad * rows).sum(dim=1, keepdim=True)
        self.W_dec.grad -= parallel * rows

    @torch.no_grad()
    def update_activity(self, features: torch.Tensor) -> None:
        """Reset the counter of every feature that fired in this batch."""
        fired = (features > 0).any(dim=0)
        self.steps_since_active = torch.where(
            fired, torch.zeros_like(self.steps_since_active), self.steps_since_active + 1
        )

    def decode(self, features: torch.Tensor) -> torch.Tensor:
        """Map sparse codes back to activation space."""
        return features @ self.W_dec + self.b_dec

    def pre_activations(self, x: torch.Tensor) -> torch.Tensor:
        """Linear encoder output, before any sparsity nonlinearity."""
        return (x - self.b_dec) @ self.W_enc + self.b_enc

    def forward(self, x: torch.Tensor) -> SAEOutput:  # pragma: no cover - abstract
        raise NotImplementedError


class ReLUSAE(BaseSAE):
    """Classic autoencoder: ReLU codes, sparsity from an L1 penalty."""

    def forward(self, x: torch.Tensor) -> SAEOutput:
        pre = self.pre_activations(x)
        feats = torch.relu(pre)
        return SAEOutput(x_hat=self.decode(feats), features=feats, pre_acts=pre)


class TopKSAE(BaseSAE):
    """Keep only the ``k`` largest pre-activations per token.

    Sparsity is exact by construction, so no L1 term is needed. An auxiliary
    reconstruction from dead features keeps them trainable.
    """

    def forward(self, x: torch.Tensor) -> SAEOutput:
        pre = self.pre_activations(x)
        k = min(self.cfg.k, pre.shape[-1])
        values, indices = pre.topk(k, dim=-1)
        feats = torch.zeros_like(pre).scatter_(-1, indices, torch.relu(values))

        aux_x_hat = None
        dead = self.steps_since_active >= AUX_DEAD_STEPS
        if self.training and bool(dead.any()):
            # Rank only dead features and reconstruct the residual from them.
            masked = pre.masked_fill(~dead[None, :], float("-inf"))
            aux_k = min(self.cfg.aux_k, int(dead.sum().item()))
            a_vals, a_idx = masked.topk(aux_k, dim=-1)
            aux_feats = torch.zeros_like(pre).scatter_(-1, a_idx, torch.relu(a_vals))
            aux_x_hat = aux_feats @ self.W_dec  # no bias: it models the residual
        return SAEOutput(x_hat=self.decode(feats), features=feats, pre_acts=pre,
                         aux_x_hat=aux_x_hat)


class GatedSAE(BaseSAE):
    """Gated autoencoder: one path decides *which* features, another *how much*.

    Following Rajamanoharan et al., the magnitude path shares the gate path's
    weights up to a learned per-feature rescaling.
    """

    def __init__(self, cfg: SAEConfig) -> None:
        super().__init__(cfg)
        self.r_mag = nn.Parameter(torch.zeros(cfg.n_features))
        self.b_mag = nn.Parameter(torch.zeros(cfg.n_features))

    def forward(self, x: torch.Tensor) -> SAEOutput:
        x_cent = x - self.b_dec
        gate_pre = x_cent @ self.W_enc + self.b_enc
        mag_pre = x_cent @ (self.W_enc * torch.exp(self.r_mag)[None, :]) + self.b_mag
        gate = (gate_pre > 0).to(x.dtype)
        feats = gate * torch.relu(mag_pre)
        # The gate path must reconstruct on its own, through a frozen decoder,
        # otherwise the gate gets no gradient from the reconstruction term.
        gate_feats = torch.relu(gate_pre)
        gate_x_hat = gate_feats @ self.W_dec.detach() + self.b_dec.detach()
        return SAEOutput(x_hat=self.decode(feats), features=feats, pre_acts=gate_pre,
                         gate_x_hat=gate_x_hat)


def build_sae(cfg: SAEConfig) -> BaseSAE:
    """Construct the autoencoder named by ``cfg.variant``."""
    table = {"relu": ReLUSAE, "topk": TopKSAE, "gated": GatedSAE}
    if cfg.variant not in table:
        raise ValueError(f"unknown sae variant {cfg.variant!r}; expected one of {sorted(table)}")
    return table[cfg.variant](cfg)
