"""Tests for the evaluation metrics."""

import pytest
import torch

from sparselab.metrics import (
    accumulate_activity,
    dead_feature_rate,
    density_histogram,
    max_decoder_cosine,
    ultra_rare_fraction,
    explained_variance,
    feature_density,
    mean_l0,
    reconstruction_mse,
    total_variance,
)


def test_mse_zero_for_identical_tensors():
    x = torch.randn(10, 3)
    assert reconstruction_mse(x, x) == 0.0


def test_mse_shape_mismatch_raises():
    with pytest.raises(ValueError):
        reconstruction_mse(torch.zeros(2, 3), torch.zeros(2, 4))


def test_total_variance_of_constant_is_zero():
    assert total_variance(torch.ones(5, 4)) == 0.0


def test_explained_variance_perfect_and_mean_predictor():
    x = torch.randn(256, 8)
    assert abs(explained_variance(x, x) - 1.0) < 1e-6
    mean_pred = x.mean(dim=0, keepdim=True).expand_as(x)
    assert abs(explained_variance(x, mean_pred)) < 1e-5


def test_explained_variance_degenerate_input_is_zero():
    x = torch.ones(4, 4)
    assert explained_variance(x, x) == 0.0


def test_mean_l0_counts_positive_entries():
    feats = torch.tensor([[1.0, 0.0, 2.0], [0.0, 0.0, 3.0]])
    assert mean_l0(feats) == 1.5


def test_mean_l0_empty_is_zero():
    assert mean_l0(torch.zeros(0, 5)) == 0.0


def test_dead_feature_rate_counts_zero_columns():
    counts = torch.tensor([0, 3, 0, 1])
    assert dead_feature_rate(counts) == 0.5


def test_accumulate_activity_counts_firing_tokens():
    feats = torch.tensor([[1.0, 0.0], [2.0, 0.0], [0.0, 0.0]])
    assert accumulate_activity(feats).tolist() == [2, 0]


def test_accumulate_activity_ignores_padding_tokens():
    # Feature 1 fires only on the padding row; it must still count as dead.
    feats = torch.tensor([[1.0, 0.0], [0.0, 5.0]])
    valid = torch.tensor([True, False])
    counts = accumulate_activity(feats, valid)
    assert counts.tolist() == [1, 0]
    assert dead_feature_rate(counts) == 0.5


def test_accumulate_activity_mask_length_mismatch_raises():
    with pytest.raises(ValueError):
        accumulate_activity(torch.zeros(3, 2), torch.tensor([True, False]))


def test_feature_density_normalises_by_token_count():
    dens = feature_density(torch.tensor([5, 0]), 10)
    assert dens.tolist() == [0.5, 0.0]


def test_density_histogram_bins_by_decade():
    density = torch.tensor([0.5, 0.05, 0.05, 1e-4, 0.0])
    hist = density_histogram(density, n_bins=5)
    assert int(hist.sum()) == 4
    assert hist.tolist() == [0, 1, 0, 2, 1]


def test_density_histogram_all_dead_is_zeros():
    assert density_histogram(torch.zeros(6), n_bins=4).tolist() == [0, 0, 0, 0]


def test_density_histogram_rejects_bad_bins():
    with pytest.raises(ValueError):
        density_histogram(torch.ones(3), n_bins=0)


def test_ultra_rare_fraction_ignores_dead_features():
    density = torch.tensor([0.0, 1e-7, 1e-3, 0.5])
    assert ultra_rare_fraction(density, 1e-5) == pytest.approx(1 / 3)


def test_max_decoder_cosine_finds_duplicates():
    rows = torch.eye(4)
    assert max_decoder_cosine(rows) == pytest.approx(0.0, abs=1e-6)
    rows = torch.cat([rows, rows[:1]], dim=0)
    assert max_decoder_cosine(rows, chunk=2) == pytest.approx(1.0, abs=1e-6)


def test_max_decoder_cosine_single_row_is_zero():
    assert max_decoder_cosine(torch.ones(1, 4)) == 0.0
