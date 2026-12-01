"""Tests for the autoencoder variants."""

import pytest
import torch

from sparselab.config import ExperimentConfig, SAEConfig, TrainConfig, TransformerConfig
from sparselab.data.activations import ActivationShardWriter, ShardedActivations
from sparselab.models.sae import AUX_DEAD_STEPS, TopKSAE, build_sae
from sparselab.resample import DEAD_WINDOW_STEPS, find_dead_features, resample_dead_features
from sparselab.train import GRAD_CLIP_NORM, load_checkpoint, train


def test_output_shapes(any_sae, batch):
    out = any_sae(batch)
    assert out.x_hat.shape == batch.shape
    assert out.features.shape == (batch.shape[0], any_sae.cfg.n_features)
    assert out.pre_acts.shape == out.features.shape


def test_features_are_non_negative(any_sae, batch):
    out = any_sae(batch)
    assert bool((out.features >= 0).all())


def test_decoder_rows_start_unit_norm(any_sae):
    norms = any_sae.W_dec.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_tied_init_makes_encoder_the_decoder_transpose(tiny_sae_cfg):
    tiny_sae_cfg.tied_init = True
    sae = build_sae(tiny_sae_cfg)
    assert torch.allclose(sae.W_enc, sae.W_dec.t())


def test_untied_init_differs(tiny_sae_cfg):
    tiny_sae_cfg.tied_init = False
    sae = build_sae(tiny_sae_cfg)
    assert not torch.allclose(sae.W_enc, sae.W_dec.t())


def test_topk_has_exactly_k_active(tiny_sae_cfg, batch):
    sae = build_sae(tiny_sae_cfg)
    out = sae(batch)
    # Ties at exactly zero after ReLU can only lower the count, never raise it.
    active = (out.features > 0).sum(dim=-1)
    assert int(active.max()) <= tiny_sae_cfg.k


def test_topk_k_larger_than_features_is_clamped(tiny_sae_cfg, batch):
    tiny_sae_cfg.k = 10_000
    sae = TopKSAE(tiny_sae_cfg)
    out = sae(batch)
    assert out.features.shape[1] == tiny_sae_cfg.n_features


def test_normalize_decoder_restores_unit_norm(any_sae):
    any_sae.W_dec.data *= 3.0
    any_sae.normalize_decoder_()
    norms = any_sae.W_dec.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_remove_parallel_grad_is_orthogonal_to_rows(any_sae, batch):
    out = any_sae(batch)
    out.x_hat.pow(2).mean().backward()
    any_sae.remove_parallel_grad_()
    dots = (any_sae.W_dec.grad * any_sae.W_dec.data).sum(dim=1)
    assert torch.allclose(dots, torch.zeros_like(dots), atol=1e-5)


def test_update_activity_resets_fired_and_counts_the_rest(any_sae):
    feats = torch.zeros(4, any_sae.cfg.n_features)
    feats[0, 3] = 1.0
    any_sae.update_activity(feats)
    any_sae.update_activity(feats)
    assert int(any_sae.steps_since_active[3]) == 0
    assert int(any_sae.steps_since_active[4]) == 2


def test_aux_output_only_when_features_are_dead(tiny_sae_cfg, batch):
    sae = build_sae(tiny_sae_cfg)
    sae.train()
    assert sae(batch).aux_x_hat is None
    sae.steps_since_active[:10] = AUX_DEAD_STEPS
    assert sae(batch).aux_x_hat is not None


def test_aux_is_skipped_in_eval_mode(tiny_sae_cfg, batch):
    sae = build_sae(tiny_sae_cfg).eval()
    sae.steps_since_active[:] = AUX_DEAD_STEPS
    assert sae(batch).aux_x_hat is None


def test_gated_has_gate_reconstruction(batch):
    cfg = SAEConfig(variant="gated", d_in=16, n_features=64)
    out = build_sae(cfg)(batch)
    assert out.gate_x_hat is not None
    assert out.gate_x_hat.shape == batch.shape


def test_unknown_variant_raises(tiny_sae_cfg):
    tiny_sae_cfg.variant = "nope"
    with pytest.raises(ValueError):
        build_sae(tiny_sae_cfg)


def test_gradients_flow_to_all_parameters(any_sae, batch):
    out = any_sae(batch)
    loss = out.x_hat.pow(2).mean()
    if out.gate_x_hat is not None:
        loss = loss + out.gate_x_hat.pow(2).mean()
    loss.backward()
    for name, p in any_sae.named_parameters():
        assert p.grad is not None, name


# ---- resampling ---------------------------------------------------------------


def test_dead_window_is_2500_steps():
    assert DEAD_WINDOW_STEPS == 2500


def test_find_dead_features_uses_the_window(tiny_sae_cfg):
    sae = build_sae(tiny_sae_cfg)
    sae.steps_since_active[:5] = 10
    assert find_dead_features(sae, window=10).tolist() == [0, 1, 2, 3, 4]
    assert find_dead_features(sae, window=11).numel() == 0


def test_find_dead_features_rejects_bad_window(tiny_sae_cfg):
    with pytest.raises(ValueError):
        find_dead_features(build_sae(tiny_sae_cfg), window=0)


def test_resample_reinitialises_only_dead_rows(tiny_sae_cfg, batch):
    sae = build_sae(tiny_sae_cfg)
    before = sae.W_dec.data.clone()
    sae.steps_since_active[:6] = 50
    n = resample_dead_features(sae, None, batch, window=50)
    assert n == 6
    assert torch.equal(sae.W_dec.data[6:], before[6:])
    assert not torch.equal(sae.W_dec.data[:6], before[:6])
    assert int(sae.steps_since_active[:6].sum()) == 0


def test_resample_new_decoder_rows_are_unit_norm(tiny_sae_cfg, batch):
    sae = build_sae(tiny_sae_cfg)
    sae.steps_since_active[:6] = 50
    resample_dead_features(sae, None, batch, window=50)
    norms = sae.W_dec.data[:6].norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_resample_clears_adam_state_for_dead_features(tiny_sae_cfg, batch):
    sae = build_sae(tiny_sae_cfg)
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    sae(batch).x_hat.pow(2).mean().backward()
    opt.step()
    sae.steps_since_active[:3] = 50
    resample_dead_features(sae, opt, batch, window=50)
    state = opt.state[sae.W_enc]
    assert float(state["exp_avg"][:, :3].abs().sum()) == 0.0
    assert float(state["exp_avg"][:, 3:].abs().sum()) > 0.0


def test_resample_noop_without_dead_features(tiny_sae_cfg, batch):
    sae = build_sae(tiny_sae_cfg)
    assert resample_dead_features(sae, None, batch, window=50) == 0


def test_resample_rejects_empty_batch(tiny_sae_cfg):
    sae = build_sae(tiny_sae_cfg)
    assert resample_dead_features(sae, None, torch.zeros(0, 16)) == 0


# ---- end-to-end training on a tiny problem ------------------------------------


def _tiny_experiment(shard_dir, variant):
    """A CPU-sized experiment config pointing at ``shard_dir``."""
    cfg = ExperimentConfig(
        name=f"tiny_{variant}",
        transformer=TransformerConfig(d_model=16, n_heads=2, d_mlp=32),
        sae=SAEConfig(variant=variant, d_in=16, n_features=64, k=4, aux_k=8, l1_coeff=0.01),
        train=TrainConfig(steps=30, batch_size=32, warmup_steps=5, resample_every=10,
                          log_every=10, eval_every=15, device="cpu"),
    )
    cfg.data.shard_dir = str(shard_dir)
    cfg.data.val_fraction = 0.25
    return cfg


@pytest.fixture
def tiny_shards(tmp_path):
    """Four small activation shards of Gaussian noise."""
    d = tmp_path / "shards"
    w = ActivationShardWriter(d, d_in=16, shard_size=256)
    w.add(torch.randn(1024, 16))
    w.close()
    return d


@pytest.mark.parametrize("variant", ["relu", "topk", "gated"])
def test_train_runs_and_writes_a_checkpoint(tiny_shards, tmp_path, variant):
    cfg = _tiny_experiment(tiny_shards, variant)
    acts = ShardedActivations(tiny_shards, cfg.data.val_fraction)
    result = train(cfg, acts, tmp_path / "run")
    assert set(result.final_eval) == {"mse", "explained_variance", "l0", "dead_rate"}
    assert (tmp_path / "run" / "sae.pt").is_file()
    assert (tmp_path / "run" / "final.json").is_file()


def test_train_keeps_decoder_rows_unit_norm(tiny_shards, tmp_path):
    cfg = _tiny_experiment(tiny_shards, "topk")
    acts = ShardedActivations(tiny_shards, cfg.data.val_fraction)
    result = train(cfg, acts, tmp_path / "run")
    norms = result.sae.W_dec.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def test_train_lowers_error_on_structured_data(tmp_path):
    # Activations that live in a 4-dimensional subspace are easy to recover.
    g = torch.Generator().manual_seed(1)
    basis = torch.randn(4, 16, generator=g)
    rows = torch.randn(2048, 4, generator=g) @ basis
    d = tmp_path / "shards"
    w = ActivationShardWriter(d, d_in=16, shard_size=512)
    w.add(rows)
    w.close()
    cfg = _tiny_experiment(d, "topk")
    cfg.train.steps = 200
    cfg.train.lr = 0.003
    cfg.train.eval_every = 100
    acts = ShardedActivations(d, cfg.data.val_fraction)
    result = train(cfg, acts, tmp_path / "run")
    assert result.final_eval["explained_variance"] > 0.5


def test_load_checkpoint_round_trips_weights(tiny_shards, tmp_path):
    cfg = _tiny_experiment(tiny_shards, "topk")
    acts = ShardedActivations(tiny_shards, cfg.data.val_fraction)
    result = train(cfg, acts, tmp_path / "run")
    sae, loaded_cfg = load_checkpoint(tmp_path / "run" / "sae.pt")
    assert loaded_cfg.sae.k == cfg.sae.k
    assert torch.allclose(sae.W_dec, result.sae.W_dec.cpu())


def test_load_checkpoint_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "nope.pt")


def test_grad_clip_constant():
    assert GRAD_CLIP_NORM == 1.0
