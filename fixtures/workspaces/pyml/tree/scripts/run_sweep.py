"""Run a hyperparameter sweep and append one CSV row per run.

Two sweeps are defined: the L1 coefficient for ReLU autoencoders (plus the
gated reference point, which shares the coefficient column) and k for top-k
autoencoders. Rows are written in the column layout the tables in ``results/``
use.

Usage:
    python scripts/run_sweep.py --sweep l1 --out results/metrics_l1_sweep.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sparselab.config import load_config  # noqa: E402
from sparselab.data.activations import ShardedActivations  # noqa: E402
from sparselab.train import train  # noqa: E402

# (run name, config file, override key, override value)
L1_POINTS = [
    ("l1_16k_c1", "configs/l1_16k.yaml", "l1_coeff", 0.0005),
    ("l1_16k_c2", "configs/l1_16k.yaml", "l1_coeff", 0.001),
    ("l1_16k_c3", "configs/l1_16k.yaml", "l1_coeff", 0.002),
    ("l1_16k_c4", "configs/l1_16k.yaml", "l1_coeff", 0.004),
    ("l1_16k_c5", "configs/l1_16k.yaml", "l1_coeff", 0.008),
    ("l1_64k_c3", "configs/l1_64k.yaml", "l1_coeff", 0.002),
    ("gated_16k", "configs/gated_16k.yaml", "l1_coeff", 0.002),
]
TOPK_POINTS = [
    ("topk_16k_k16", "configs/topk_16k.yaml", "k", 16),
    ("topk_16k_k32", "configs/topk_16k.yaml", "k", 32),
    ("topk_16k_k64", "configs/topk_16k.yaml", "k", 64),
    ("topk_64k_k32", "configs/topk_64k.yaml", "k", 32),
]

SWEEPS = {"l1": L1_POINTS, "topk": TOPK_POINTS}


def parse_args() -> argparse.Namespace:
    """Command-line flags."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep", choices=sorted(SWEEPS), required=True)
    p.add_argument("--out", required=True, help="CSV file to write")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--steps", type=int, default=None, help="override steps for a quick pass")
    return p.parse_args()


def main() -> int:
    """Train every point of the chosen sweep and write the CSV."""
    args = parse_args()
    points = SWEEPS[args.sweep]
    key = "k" if args.sweep == "topk" else "l1_coeff"
    header = ["run", key, "n_features", "l0", "recon_mse", "explained_variance", "dead_rate"]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for name, cfg_path, field, value in points:
            cfg = load_config(cfg_path)
            cfg.name = name
            setattr(cfg.sae, field, value)
            if args.steps is not None:
                cfg.train.steps = args.steps
            acts = ShardedActivations(cfg.data.shard_dir, cfg.data.val_fraction)
            result = train(cfg, acts, Path(args.runs_dir) / name)
            ev = result.final_eval
            writer.writerow([
                name, value, cfg.sae.n_features,
                f"{ev['l0']:.1f}", f"{ev['mse']:.4f}",
                f"{ev['explained_variance']:.4f}", f"{ev['dead_rate']:.3f}",
            ])
            fh.flush()
            print(f"finished {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
