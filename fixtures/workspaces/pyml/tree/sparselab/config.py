"""Experiment configuration: dataclasses plus a YAML loader with inheritance.

A config file may name a parent with ``extends: base.yaml``. Mappings are
merged recursively, scalars and lists in the child replace the parent's.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Any, Dict

import yaml

# The three autoencoder families the library knows how to build.
SAE_VARIANTS = ("relu", "topk", "gated")


@dataclass
class TransformerConfig:
    """Shape of the host transformer whose activations we decompose."""

    vocab_size: int = 4096
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_mlp: int = 1024
    max_seq_len: int = 128
    dropout: float = 0.0


@dataclass
class SAEConfig:
    """Autoencoder hyperparameters shared by every variant."""

    variant: str = "topk"
    d_in: int = 256
    n_features: int = 16384
    k: int = 32                      # active features per token (top-k only)
    l1_coeff: float = 0.0            # sparsity penalty (relu and gated)
    aux_k: int = 256                 # dead features revived by the aux loss
    aux_coeff: float = 0.03125       # weight of the aux loss, 1/32
    tied_init: bool = True           # decoder initialised as encoder transpose
    normalize_decoder: bool = True   # keep decoder rows at unit norm


@dataclass
class DataConfig:
    """Where activations live and how they are split."""

    shard_dir: str = "data/shards"
    val_fraction: float = 0.05
    n_tokens: int = 40_000_000
    seed: int = 17


@dataclass
class TrainConfig:
    """Optimisation settings."""

    steps: int = 30000
    batch_size: int = 4096
    lr: float = 0.0004
    warmup_steps: int = 1000
    decay_start: float = 0.8
    resample_every: int = 5000
    log_every: int = 100
    eval_every: int = 1000
    device: str = "auto"


@dataclass
class ExperimentConfig:
    """Everything a single run needs."""

    name: str = "unnamed"
    seed: int = 17
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    sae: SAEConfig = field(default_factory=SAEConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> Dict[str, Any]:
        """Plain nested dict, suitable for JSON or YAML dumping."""
        return asdict(self)

    def validate(self) -> None:
        """Raise ValueError on settings that cannot work together."""
        if self.sae.variant not in SAE_VARIANTS:
            raise ValueError(f"unknown sae variant {self.sae.variant!r}")
        if self.sae.n_features <= 0 or self.sae.d_in <= 0:
            raise ValueError("n_features and d_in must be positive")
        if self.sae.variant == "topk" and not 0 < self.sae.k <= self.sae.n_features:
            raise ValueError("k must be in (0, n_features] for the top-k variant")
        if self.sae.d_in != self.transformer.d_model:
            raise ValueError("sae.d_in must equal transformer.d_model")
        if not 0.0 < self.data.val_fraction < 0.5:
            raise ValueError("val_fraction must be in (0, 0.5)")
        if self.train.steps <= 0 or self.train.batch_size <= 0:
            raise ValueError("steps and batch_size must be positive")


def _deep_merge(parent: Dict[str, Any], child: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``parent`` updated by ``child``, recursing into mappings."""
    out = copy.deepcopy(parent)
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: Path) -> Dict[str, Any]:
    """Parse one YAML file into a dict, resolving ``extends`` recursively."""
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    parent_name = raw.pop("extends", None)
    if parent_name is None:
        return raw
    parent = _read_yaml(path.parent / parent_name)
    return _deep_merge(parent, raw)


def _build(cls, data: Dict[str, Any]):
    """Instantiate dataclass ``cls`` from ``data``, rejecting unknown keys."""
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load, merge and validate an experiment config from ``path``."""
    merged = _read_yaml(Path(path))
    cfg = ExperimentConfig(
        name=merged.get("name", Path(path).stem),
        seed=int(merged.get("seed", 17)),
        transformer=_build(TransformerConfig, merged.get("transformer", {})),
        sae=_build(SAEConfig, merged.get("sae", {})),
        data=_build(DataConfig, merged.get("data", {})),
        train=_build(TrainConfig, merged.get("train", {})),
    )
    cfg.validate()
    return cfg


def dump_config(cfg: ExperimentConfig, path: str | Path) -> None:
    """Write ``cfg`` as a flat (no ``extends``) YAML file that ``load_config`` accepts."""
    cfg.validate()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False)
