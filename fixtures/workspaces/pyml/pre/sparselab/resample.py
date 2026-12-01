"""Dead-feature resampling.

Features that have not fired for a fixed number of steps are re-initialised
towards activations the autoencoder currently reconstructs badly.
"""

from __future__ import annotations

import torch

from sparselab.models.sae import BaseSAE


def find_dead_features(sae: BaseSAE, window: int = 2000) -> torch.Tensor:
    """Indices of features inactive for at least ``window`` steps."""
    return torch.nonzero(sae.steps_since_active >= window).flatten()


@torch.no_grad()
def resample_dead_features(sae: BaseSAE, batch: torch.Tensor) -> int:
    """Re-initialise dead features from badly reconstructed examples.

    Returns the number of features that were resampled.
    """
    window = 2000
    dead = find_dead_features(sae, window)
    if dead.numel() == 0:
        return 0

    out = sae(batch)
    err = (out.x_hat - batch).pow(2).sum(dim=-1)
    probs = err / err.sum()
    picks = torch.multinomial(probs, num_samples=dead.numel(), replacement=True)

    # New decoder directions are the chosen examples, centred and normalised.
    directions = batch[picks] - sae.b_dec
    directions = directions / directions.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    sae.W_dec.data[dead] = directions

    # Encoder columns point the same way, at a fraction of the live scale.
    live = sae.steps_since_active < window
    live_norm = sae.W_enc.data[:, live].norm(dim=0).mean()
    sae.W_enc.data[:, dead] = directions.t() * live_norm * 0.2
    sae.b_enc.data[dead] = 0.0
    sae.steps_since_active[dead] = 0
    return int(dead.numel())
