"""Run a trained autoencoder over held-out activations and collect metrics."""

from __future__ import annotations

from typing import Dict, Optional

import torch

from sparselab.metrics import (
    accumulate_activity,
    dead_feature_rate,
    explained_variance,
    mean_l0,
    reconstruction_mse,
)
from sparselab.models.sae import BaseSAE
from sparselab.models.transformer import TinyTransformer

# Evaluation reads at most this many rows so metrics stay comparable across
# corpora of different size.
EVAL_MAX_TOKENS = 2_000_000

# Rows pushed through the autoencoder at once during evaluation.
EVAL_CHUNK = 8192


@torch.no_grad()
def evaluate_sae(
    sae: BaseSAE,
    val_acts: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    device: str = "cpu",
) -> Dict[str, float]:
    """Return mse, explained_variance, l0 and dead_rate for ``val_acts``."""
    if val_acts.ndim != 2 or val_acts.shape[0] == 0:
        raise ValueError("val_acts must be a non-empty [n, d_in] tensor")
    was_training = sae.training
    sae.eval()
    acts = val_acts[:EVAL_MAX_TOKENS]
    mask = valid_mask[:EVAL_MAX_TOKENS] if valid_mask is not None else None

    counts = torch.zeros(sae.cfg.n_features, dtype=torch.long, device=device)
    recon_parts, l0_weighted, n_seen = [], 0.0, 0
    for start in range(0, acts.shape[0], EVAL_CHUNK):
        chunk = acts[start:start + EVAL_CHUNK].to(device)
        chunk_mask = mask[start:start + EVAL_CHUNK] if mask is not None else None
        out = sae(chunk)
        recon_parts.append(out.x_hat.cpu())
        l0_weighted += mean_l0(out.features) * chunk.shape[0]
        n_seen += chunk.shape[0]
        counts += accumulate_activity(out.features, chunk_mask)

    x_hat = torch.cat(recon_parts, dim=0)
    if was_training:
        sae.train()
    return {
        "mse": reconstruction_mse(acts, x_hat),
        "explained_variance": explained_variance(acts, x_hat),
        "l0": l0_weighted / max(n_seen, 1),
        "dead_rate": dead_feature_rate(counts),
    }


@torch.no_grad()
def evaluate_on_tokens(
    model: TinyTransformer,
    sae: BaseSAE,
    tokens: torch.Tensor,
    valid_mask: torch.Tensor,
    scale: float = 1.0,
    device: str = "cpu",
) -> Dict[str, float]:
    """Evaluate end to end from raw tokens.

    Activations are taken at the hook layer for every position (padding
    included) and the validity mask is carried through to the activity counts.
    """
    model.eval().to(device)
    _, hook = model(tokens.to(device), stop_at_hook=True)
    flat = hook.reshape(-1, hook.shape[-1]).cpu() * scale
    return evaluate_sae(sae, flat, valid_mask.reshape(-1).cpu(), device=device)
