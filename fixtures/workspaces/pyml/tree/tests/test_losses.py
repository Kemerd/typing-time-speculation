"""Tests for the loss functions and the schedules that feed them."""

import pytest
import torch

from sparselab.config import SAEConfig
from sparselab.losses import (
    compute_losses,
    gated_aux_loss,
    l1_sparsity_loss,
    reconstruction_loss,
    topk_aux_loss,
)
from sparselab.models.sae import SAEOutput, build_sae
from sparselab.schedules import l1_coeff_at_step, linear_decay_lr, lr_at_step, warmup_lr


def test_reconstruction_loss_zero_for_perfect_fit():
    x = torch.randn(8, 4)
    assert float(reconstruction_loss(x, x.clone())) == 0.0


def test_reconstruction_loss_matches_manual_mse():
    x = torch.zeros(2, 2)
    x_hat = torch.tensor([[1.0, 0.0], [0.0, 3.0]])
    assert abs(float(reconstruction_loss(x, x_hat)) - 2.5) < 1e-6


def test_l1_loss_weights_by_decoder_norm():
    feats = torch.tensor([[1.0, 2.0]])
    norms = torch.tensor([1.0, 0.5])
    assert abs(float(l1_sparsity_loss(feats, norms)) - 2.0) < 1e-6


def test_topk_aux_loss_zero_without_aux_output():
    x = torch.randn(4, 4)
    out = SAEOutput(x_hat=x, features=x, pre_acts=x)
    assert float(topk_aux_loss(x, out)) == 0.0


def test_topk_aux_loss_is_scale_invariant():
    x = torch.randn(16, 4)
    x_hat = x * 0.5
    aux = (x - x_hat) * 0.8
    out = SAEOutput(x_hat=x_hat, features=x, pre_acts=x, aux_x_hat=aux)
    out_big = SAEOutput(x_hat=10 * x_hat, features=x, pre_acts=x, aux_x_hat=10 * aux)
    a = float(topk_aux_loss(x, out))
    b = float(topk_aux_loss(10 * x, out_big))
    assert abs(a - b) < 1e-5


def test_gated_aux_loss_zero_without_gate_output():
    x = torch.randn(4, 4)
    out = SAEOutput(x_hat=x, features=x, pre_acts=x)
    assert float(gated_aux_loss(x, out)) == 0.0


def test_compute_losses_topk_keys(tiny_sae_cfg, batch):
    sae = build_sae(tiny_sae_cfg)
    out = sae(batch)
    res = compute_losses(sae, batch, out, tiny_sae_cfg, l1_coeff=0.0)
    assert {"loss", "mse", "l0", "aux"} <= set(res)
    assert float(res["l0"]) <= tiny_sae_cfg.k


def test_compute_losses_relu_includes_l1(batch):
    cfg = SAEConfig(variant="relu", d_in=16, n_features=64, l1_coeff=0.5)
    sae = build_sae(cfg)
    out = sae(batch)
    with_l1 = compute_losses(sae, batch, out, cfg, l1_coeff=0.5)
    without = compute_losses(sae, batch, out, cfg, l1_coeff=0.0)
    assert float(with_l1["loss"]) > float(without["loss"])
    assert abs(float(without["loss"]) - float(without["mse"])) < 1e-6


def test_compute_losses_backward_runs_for_gated(batch):
    cfg = SAEConfig(variant="gated", d_in=16, n_features=64, l1_coeff=0.1)
    sae = build_sae(cfg)
    res = compute_losses(sae, batch, sae(batch), cfg, l1_coeff=0.1)
    res["loss"].backward()
    assert sae.W_enc.grad is not None


# ---- schedules ---------------------------------------------------------------


def test_warmup_is_linear():
    assert warmup_lr(100, 0.001, 1000) == pytest.approx(0.0001)
    assert warmup_lr(500, 0.001, 1000) == pytest.approx(0.0005)


def test_warmup_reaches_base_and_stays():
    assert warmup_lr(1000, 0.001, 1000) == 0.001
    assert warmup_lr(5000, 0.001, 1000) == 0.001


def test_warmup_disabled_when_zero_steps():
    assert warmup_lr(1, 0.002, 0) == 0.002


def test_decay_is_flat_before_the_boundary():
    assert linear_decay_lr(100, 1000, 0.01, 0.8) == 0.01
    assert linear_decay_lr(800, 1000, 0.01, 0.8) == 0.01


def test_decay_reaches_zero_at_the_end():
    assert linear_decay_lr(1000, 1000, 0.01, 0.8) == 0.0
    assert linear_decay_lr(900, 1000, 0.01, 0.8) == pytest.approx(0.005)


def test_decay_rejects_bad_fraction():
    with pytest.raises(ValueError):
        linear_decay_lr(1, 10, 0.1, 1.5)


def test_combined_schedule_peaks_at_base_lr():
    peak = max(lr_at_step(s, 30000, 0.0004, 1000, 0.8) for s in range(1, 30001))
    assert peak == pytest.approx(0.0004)


def test_combined_schedule_first_step_is_small_but_positive():
    first = lr_at_step(1, 30000, 0.0004, 1000, 0.8)
    assert 0.0 < first < 1e-6


def test_l1_ramp():
    assert l1_coeff_at_step(0, 0.002, 2000) == 0.0
    assert l1_coeff_at_step(1000, 0.002, 2000) == pytest.approx(0.001)
    assert l1_coeff_at_step(9999, 0.002, 2000) == 0.002
