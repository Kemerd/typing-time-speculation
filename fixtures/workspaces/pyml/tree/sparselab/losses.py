"""Loss functions for the three autoencoder variants.

Every loss returns a dict with a ``loss`` entry (the scalar to backprop) plus
detached diagnostics, so the training loop can log them without recomputing.
"""

from __future__ import annotations

from typing import Dict

import torch

from sparselab.config import SAEConfig
from sparselab.models.sae import BaseSAE, SAEOutput


def reconstruction_loss(x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
    """Mean squared error per element."""
    return (x_hat - x).pow(2).mean()


def l1_sparsity_loss(features: torch.Tensor, decoder_norms: torch.Tensor) -> torch.Tensor:
    """L1 norm of the codes, weighted by the decoder row norms.

    Weighting by the norm stops the model cheating by shrinking codes and
    growing decoder rows. With a normalised decoder the weights are all one.
    """
    return (features * decoder_norms[None, :]).sum(dim=-1).mean()


def topk_aux_loss(x: torch.Tensor, out: SAEOutput) -> torch.Tensor:
    """Reconstruct the main model's residual error from dead features.

    Returns zero when no feature is dead (``aux_x_hat`` is None).
    """
    if out.aux_x_hat is None:
        return x.new_zeros(())
    residual = (x - out.x_hat).detach()
    aux_err = (out.aux_x_hat - residual).pow(2).mean()
    # Normalise by the residual's own energy so the term stays O(1) as the
    # main reconstruction improves.
    scale = residual.pow(2).mean().clamp_min(1e-8)
    return aux_err / scale


def gated_aux_loss(x: torch.Tensor, out: SAEOutput) -> torch.Tensor:
    """Gate-path reconstruction error used by the gated autoencoder."""
    if out.gate_x_hat is None:
        return x.new_zeros(())
    return (out.gate_x_hat - x).pow(2).mean()


def compute_losses(
    sae: BaseSAE,
    x: torch.Tensor,
    out: SAEOutput,
    cfg: SAEConfig,
    l1_coeff: float,
) -> Dict[str, torch.Tensor]:
    """Total loss and diagnostics for one batch.

    ``l1_coeff`` is passed in (not read from ``cfg``) because the training loop
    ramps it up during warmup.
    """
    mse = reconstruction_loss(x, out.x_hat)
    norms = sae.W_dec.norm(dim=1)
    l0 = (out.features > 0).float().sum(dim=-1).mean()

    if cfg.variant == "topk":
        aux = topk_aux_loss(x, out)
        total = mse + cfg.aux_coeff * aux
        extra = {"aux": aux.detach()}
    elif cfg.variant == "gated":
        l1 = l1_sparsity_loss(torch.relu(out.pre_acts), norms)
        aux = gated_aux_loss(x, out)
        total = mse + l1_coeff * l1 + aux
        extra = {"l1": l1.detach(), "aux": aux.detach()}
    else:
        l1 = l1_sparsity_loss(out.features, norms)
        total = mse + l1_coeff * l1
        extra = {"l1": l1.detach()}

    result = {"loss": total, "mse": mse.detach(), "l0": l0.detach()}
    result.update(extra)
    return result
