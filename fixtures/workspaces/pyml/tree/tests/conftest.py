"""Shared pytest fixtures: tiny configs and CPU-only autoencoders."""

import sys
from pathlib import Path

import pytest
import torch

# Make the package importable when pytest is run without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sparselab.config import SAEConfig, TransformerConfig  # noqa: E402
from sparselab.models.sae import build_sae  # noqa: E402


@pytest.fixture
def tiny_sae_cfg() -> SAEConfig:
    """A 16-dim, 64-feature top-k config that trains in milliseconds."""
    return SAEConfig(variant="topk", d_in=16, n_features=64, k=4, aux_k=8)


@pytest.fixture
def tiny_transformer_cfg() -> TransformerConfig:
    """A transformer small enough for CPU unit tests."""
    return TransformerConfig(vocab_size=64, d_model=16, n_layers=3, n_heads=2,
                             d_mlp=32, max_seq_len=16)


@pytest.fixture
def batch() -> torch.Tensor:
    """Deterministic activation batch of 32 rows."""
    g = torch.Generator().manual_seed(0)
    return torch.randn(32, 16, generator=g)


@pytest.fixture(params=["relu", "topk", "gated"])
def any_sae(request, tiny_sae_cfg):
    """One autoencoder of each variant, built from the tiny config."""
    tiny_sae_cfg.variant = request.param
    tiny_sae_cfg.l1_coeff = 0.01
    return build_sae(tiny_sae_cfg)
