"""Dead-feature resampling.

A feature is dead when it has not fired for ``DEAD_WINDOW_STEPS`` consecutive
training steps. Dead features are re-initialised towards activations the
autoencoder currently reconstructs badly, which gives them something to learn.
"""

from __future__ import annotations

from typing import Optional

import torch

from sparselab.models.sae import BaseSAE

# Length of the inactivity window, in optimizer steps, before a feature is
# eligible for resampling.
DEAD_WINDOW_STEPS = 2500

# Resampled encoder rows are scaled to this fraction of the mean live norm.
RESAMPLE_ENC_SCALE = 0.2


def find_dead_features(sae: BaseSAE, window: int = DEAD_WINDOW_STEPS) -> torch.Tensor:
    """Indices of features inactive for at least ``window`` steps."""
    if window <= 0:
        raise ValueError("window must be positive")
    return torch.nonzero(sae.steps_since_active >= window).flatten()


@torch.no_grad()
def reset_optimizer_state(optimizer: torch.optim.Optimizer, sae: BaseSAE,
                          dead: torch.Tensor) -> None:
    """Zero Adam's moment estimates for the resampled rows and columns.

    Stale momentum would otherwise push a freshly initialised feature straight
    back to where it died.
    """
    state_axes = {sae.W_enc: 1, sae.b_enc: 0, sae.W_dec: 0}
    for param, axis in state_axes.items():
        state = optimizer.state.get(param, {})
        for key in ("exp_avg", "exp_avg_sq"):
            buf = state.get(key)
            if buf is None:
                continue
            if axis == 0:
                buf[dead] = 0.0
            else:
                buf[:, dead] = 0.0


@torch.no_grad()
def resample_dead_features(
    sae: BaseSAE,
    optimizer: Optional[torch.optim.Optimizer],
    batch: torch.Tensor,
    window: int = DEAD_WINDOW_STEPS,
) -> int:
    """Re-initialise dead features from badly reconstructed examples.

    Returns the number of features that were resampled. The examples are drawn
    with probability proportional to their squared reconstruction error.
    """
    if batch.ndim != 2 or batch.shape[0] == 0:
        return 0
    dead = find_dead_features(sae, window)
    if dead.numel() == 0:
        return 0

    out = sae(batch)
    err = (out.x_hat - batch).pow(2).sum(dim=-1)
    if float(err.sum()) <= 0.0:
        return 0
    probs = err / err.sum()
    picks = torch.multinomial(probs, num_samples=dead.numel(), replacement=True)

    # New decoder directions are the chosen examples, centred and normalised.
    directions = batch[picks] - sae.b_dec
    directions = directions / directions.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    sae.W_dec.data[dead] = directions

    # Encoder columns point the same way, at a fraction of the live scale.
    live = sae.steps_since_active < window
    live_norm = sae.W_enc.data[:, live].norm(dim=0).mean() if bool(live.any()) else 1.0
    sae.W_enc.data[:, dead] = directions.t() * live_norm * RESAMPLE_ENC_SCALE
    sae.b_enc.data[dead] = 0.0
    sae.steps_since_active[dead] = 0

    if optimizer is not None:
        reset_optimizer_state(optimizer, sae, dead)
    return int(dead.numel())
