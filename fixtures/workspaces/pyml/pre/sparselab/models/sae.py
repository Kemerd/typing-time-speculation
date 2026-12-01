"""Sparse autoencoder with a ReLU nonlinearity and an L1 sparsity penalty."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from sparselab.config import SAEConfig


@dataclass
class SAEOutput:
    """Everything a loss function might need from one forward pass."""

    x_hat: torch.Tensor
    features: torch.Tensor
    pre_acts: torch.Tensor


class BaseSAE(nn.Module):
    """Parameters and decoder normalisation."""

    def __init__(self, cfg: SAEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d, n = cfg.d_in, cfg.n_features
        self.W_enc = nn.Parameter(torch.empty(d, n))
        self.b_enc = nn.Parameter(torch.zeros(n))
        self.W_dec = nn.Parameter(torch.empty(n, d))
        self.b_dec = nn.Parameter(torch.zeros(d))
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
        """Project every decoder row back to unit norm."""
        norms = self.W_dec.data.norm(dim=1, keepdim=True).clamp_min(1e-8)
        self.W_dec.data = self.W_dec.data / norms

    @torch.no_grad()
    def update_activity(self, features: torch.Tensor) -> None:
        """Reset the counter of every feature that fired in this batch."""
        fired = (features > 0).any(dim=0)
        self.steps_since_active = torch.where(
            fired, torch.zeros_like(self.steps_since_active), self.steps_since_active + 1
        )

    def decode(self, features: torch.Tensor) -> torch.Tensor:
        """Map codes back to activation space."""
        return features @ self.W_dec + self.b_dec

    def pre_activations(self, x: torch.Tensor) -> torch.Tensor:
        """Linear encoder output."""
        return (x - self.b_dec) @ self.W_enc + self.b_enc


class ReLUSAE(BaseSAE):
    """Classic autoencoder: ReLU codes, sparsity from an L1 penalty."""

    def forward(self, x: torch.Tensor) -> SAEOutput:
        pre = self.pre_activations(x)
        feats = torch.relu(pre)
        return SAEOutput(x_hat=self.decode(feats), features=feats, pre_acts=pre)


def build_sae(cfg: SAEConfig) -> BaseSAE:
    """Construct the autoencoder named by ``cfg.variant``."""
    if cfg.variant != "relu":
        raise ValueError(f"unsupported sae variant {cfg.variant!r}")
    return ReLUSAE(cfg)
