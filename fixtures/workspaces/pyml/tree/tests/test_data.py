"""Tests for the corpus generator, shard writer and shard reader."""

import numpy as np
import pytest
import torch

from sparselab.config import SAE_VARIANTS, ExperimentConfig, dump_config, load_config
from sparselab.data.activations import (
    SHARD_SIZE,
    ActivationShardWriter,
    ShardedActivations,
    batch_iterator,
    split_counts,
)
from sparselab.data.corpus import PAD_ID, SyntheticCorpus
from sparselab.models.transformer import HOOK_LAYER, TinyTransformer


def test_shard_size_constant():
    assert SHARD_SIZE == 262144


def test_corpus_is_deterministic():
    a, _ = SyntheticCorpus(64, 16, seed=3).batch(4)
    b, _ = SyntheticCorpus(64, 16, seed=3).batch(4)
    assert torch.equal(a, b)


def test_corpus_mask_matches_padding():
    tokens, mask = SyntheticCorpus(64, 16, seed=1).batch(8)
    assert torch.equal(mask, tokens != PAD_ID)
    assert bool(mask.any())


def test_corpus_rejects_tiny_vocab():
    with pytest.raises(ValueError):
        SyntheticCorpus(4, 16)


def test_writer_splits_into_fixed_size_shards(tmp_path):
    w = ActivationShardWriter(tmp_path, d_in=4, shard_size=10)
    w.add(torch.randn(25, 4))
    w.close()
    assert w.n_shards == 3
    assert w.n_rows == 25
    assert np.load(tmp_path / "shard_00000.npy").shape == (10, 4)
    assert np.load(tmp_path / "shard_00002.npy").shape == (5, 4)


def test_writer_rejects_wrong_width(tmp_path):
    w = ActivationShardWriter(tmp_path, d_in=4, shard_size=10)
    with pytest.raises(ValueError):
        w.add(torch.randn(3, 5))


def test_reader_splits_train_and_val(tmp_path):
    w = ActivationShardWriter(tmp_path, d_in=4, shard_size=8)
    w.add(torch.randn(80, 4))
    w.close()
    acts = ShardedActivations(tmp_path, val_fraction=0.2)
    assert len(acts.val_paths) == 2
    assert len(acts.train_paths) == 8
    assert not set(acts.val_paths) & set(acts.train_paths)


def test_reader_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ShardedActivations(tmp_path / "nothing")


def test_batch_iterator_shapes_and_scale(tmp_path):
    w = ActivationShardWriter(tmp_path, d_in=4, shard_size=64)
    w.add(torch.ones(256, 4))
    w.close()
    acts = ShardedActivations(tmp_path, val_fraction=0.25)
    it = batch_iterator(acts, batch_size=16, seed=0, scale=2.0)
    batch = next(it)
    assert batch.shape == (16, 4)
    assert torch.allclose(batch, torch.full((16, 4), 2.0))


def test_norm_scale_brings_rows_to_sqrt_d(tmp_path):
    w = ActivationShardWriter(tmp_path, d_in=4, shard_size=64)
    w.add(torch.ones(128, 4) * 5.0)
    w.close()
    acts = ShardedActivations(tmp_path, val_fraction=0.25)
    scaled_norm = (torch.ones(4) * 5.0).norm() * acts.norm_scale()
    assert float(scaled_norm) == pytest.approx(2.0, rel=1e-3)


def test_split_counts():
    assert split_counts(100, 0.05) == (95, 5)
    with pytest.raises(ValueError):
        split_counts(0, 0.1)


def test_transformer_hook_drops_padding(tiny_transformer_cfg):
    model = TinyTransformer(tiny_transformer_cfg).eval()
    tokens, mask = SyntheticCorpus(64, 16, seed=2).batch(4)
    acts = model.collect_activations(tokens, mask)
    assert acts.shape == (int(mask.sum()), tiny_transformer_cfg.d_model)
    assert HOOK_LAYER < tiny_transformer_cfg.n_layers


# ---- config loading -----------------------------------------------------------


def _write(path, text):
    path.write_text(text, encoding="utf-8")


def test_extends_merges_nested_mappings(tmp_path):
    _write(tmp_path / "base.yaml", "seed: 3\nsae:\n  d_in: 256\n  n_features: 128\n  k: 8\n")
    _write(tmp_path / "child.yaml", "extends: base.yaml\nname: child\nsae:\n  k: 16\n")
    cfg = load_config(tmp_path / "child.yaml")
    assert cfg.name == "child"
    assert cfg.seed == 3
    assert cfg.sae.k == 16
    assert cfg.sae.n_features == 128


def test_unknown_key_is_rejected(tmp_path):
    _write(tmp_path / "bad.yaml", "sae:\n  d_in: 256\n  n_featurez: 5\n")
    with pytest.raises(ValueError):
        load_config(tmp_path / "bad.yaml")


def test_missing_config_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_validate_rejects_dim_mismatch():
    cfg = ExperimentConfig()
    cfg.sae.d_in = 128
    with pytest.raises(ValueError):
        cfg.validate()


def test_validate_rejects_k_above_feature_count():
    cfg = ExperimentConfig()
    cfg.sae.k = cfg.sae.n_features + 1
    with pytest.raises(ValueError):
        cfg.validate()


def test_variants_listed():
    assert SAE_VARIANTS == ("relu", "topk", "gated")


def test_dump_config_round_trips(tmp_path):
    cfg = ExperimentConfig(name="roundtrip")
    cfg.sae.k = 48
    dump_config(cfg, tmp_path / "out.yaml")
    again = load_config(tmp_path / "out.yaml")
    assert again.name == "roundtrip"
    assert again.sae.k == 48
