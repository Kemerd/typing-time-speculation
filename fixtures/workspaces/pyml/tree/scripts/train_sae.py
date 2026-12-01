"""Train one sparse autoencoder from a YAML config.

Usage:
    python scripts/train_sae.py --config configs/topk_16k.yaml --out runs/topk_16k
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running straight from a checkout without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sparselab.config import load_config  # noqa: E402
from sparselab.data.activations import ShardedActivations  # noqa: E402
from sparselab.train import train  # noqa: E402
from sparselab.utils import count_params, human_count  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Command-line flags, including per-run overrides used by sweeps."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--out", default=None, help="run directory (default runs/<name>)")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--l1-coeff", type=float, default=None)
    p.add_argument("--n-features", type=int, default=None)
    return p.parse_args()


def apply_overrides(cfg, args: argparse.Namespace) -> None:
    """Patch the loaded config with any flags that were given."""
    if args.steps is not None:
        cfg.train.steps = args.steps
    if args.k is not None:
        cfg.sae.k = args.k
    if args.l1_coeff is not None:
        cfg.sae.l1_coeff = args.l1_coeff
    if args.n_features is not None:
        cfg.sae.n_features = args.n_features
    cfg.validate()


def main() -> int:
    """Load config and shards, train, and print the final metrics."""
    args = parse_args()
    cfg = load_config(args.config)
    apply_overrides(cfg, args)
    out_dir = args.out or f"runs/{cfg.name}"

    acts = ShardedActivations(cfg.data.shard_dir, cfg.data.val_fraction)
    print(f"run {cfg.name} variant {cfg.sae.variant} n_features {cfg.sae.n_features}")
    result = train(cfg, acts, out_dir)
    print(f"parameters {human_count(count_params(result.sae))}, resampled {result.n_resampled}")
    for key in ("mse", "explained_variance", "l0", "dead_rate"):
        print(f"final {key} {result.final_eval[key]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
