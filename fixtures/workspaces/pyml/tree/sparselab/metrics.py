"""Evaluation metrics for sparse autoencoders.

The three headline numbers in every write-up are reconstruction error,
explained variance, and sparsity (mean L0), plus the dead-feature rate.
"""

from __future__ import annotations

from typing import Optional

import torch


def reconstruction_mse(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    """Mean squared error per element between activations and reconstruction."""
    if x.shape != x_hat.shape:
        raise ValueError(f"shape mismatch: {tuple(x.shape)} vs {tuple(x_hat.shape)}")
    if x.numel() == 0:
        return 0.0
    return float((x_hat - x).pow(2).mean().item())


def total_variance(x: torch.Tensor) -> float:
    """Mean per-element variance of ``x`` around its per-dimension mean."""
    if x.numel() == 0:
        return 0.0
    return float((x - x.mean(dim=0, keepdim=True)).pow(2).mean().item())


def explained_variance(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    """Fraction of variance recovered: ``1 - mse / total_variance``.

    Returns 0.0 for degenerate inputs whose variance is zero.
    """
    var = total_variance(x)
    if var <= 0.0:
        return 0.0
    return 1.0 - reconstruction_mse(x, x_hat) / var


def mean_l0(features: torch.Tensor) -> float:
    """Average number of non-zero codes per token."""
    if features.numel() == 0:
        return 0.0
    return float((features > 0).float().sum(dim=-1).mean().item())


def accumulate_activity(
    features: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Count, per feature, on how many valid tokens it fired.

    ``features`` is ``[n_tokens, n_features]``. ``valid_mask`` is a boolean
    ``[n_tokens]`` vector that is False on padding positions; padding must not
    count as activity, or a feature that only ever fires on padding would look
    alive.
    """
    fired = (features > 0)
    if valid_mask is not None:
        if valid_mask.shape[0] != features.shape[0]:
            raise ValueError("valid_mask length must match the number of tokens")
        fired = fired & valid_mask.to(fired.device)[:, None]
    return fired.sum(dim=0).long()


def dead_feature_rate(active_counts: torch.Tensor) -> float:
    """Fraction of features that never fired over the evaluated tokens."""
    if active_counts.numel() == 0:
        return 0.0
    return float((active_counts == 0).float().mean().item())


def feature_density(active_counts: torch.Tensor, n_tokens: int) -> torch.Tensor:
    """Per-feature firing frequency in [0, 1]."""
    if n_tokens <= 0:
        raise ValueError("n_tokens must be positive")
    return active_counts.float() / float(n_tokens)


def density_histogram(density: torch.Tensor, n_bins: int = 10) -> torch.Tensor:
    """Count features per log10-frequency bin, from 10**-n_bins up to 1.

    Features with zero density are excluded (they are the dead ones, reported
    separately). Returns a long tensor of length ``n_bins``; bin ``i`` covers
    frequencies in ``[10**-(n_bins - i), 10**-(n_bins - i - 1))``.
    """
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    live = density[density > 0]
    if live.numel() == 0:
        return torch.zeros(n_bins, dtype=torch.long)
    logs = torch.log10(live).clamp(min=-float(n_bins), max=-1e-9)
    idx = (logs + n_bins).floor().long().clamp(0, n_bins - 1)
    return torch.bincount(idx, minlength=n_bins)


def ultra_rare_fraction(density: torch.Tensor, threshold: float = 1e-5) -> float:
    """Fraction of live features that fire less often than ``threshold``."""
    live = density[density > 0]
    if live.numel() == 0:
        return 0.0
    return float((live < threshold).float().mean().item())


def max_decoder_cosine(w_dec: torch.Tensor, chunk: int = 1024) -> float:
    """Largest off-diagonal cosine similarity between decoder rows.

    Values near 1 mean two features learned almost the same direction, which is
    a sign of feature duplication in wide dictionaries. The product is done in
    chunks so a 65536-row decoder does not need a full Gram matrix in memory.
    """
    if w_dec.ndim != 2 or w_dec.shape[0] < 2:
        return 0.0
    rows = w_dec / w_dec.norm(dim=1, keepdim=True).clamp_min(1e-8)
    best = -1.0
    for start in range(0, rows.shape[0], chunk):
        block = rows[start:start + chunk] @ rows.t()
        # Mask each row's similarity with itself.
        idx = torch.arange(block.shape[0])
        block[idx, idx + start] = -1.0
        best = max(best, float(block.max().item()))
    return best
