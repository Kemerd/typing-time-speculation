"""Build ``results/summary.csv`` from the per-sweep metric tables.

For each autoencoder family the summary keeps the run with the lowest
reconstruction error among runs whose mean L0 does not exceed ``--max-l0``.
That is the "best at a sparsity budget" comparison used in the write-ups.

Usage:
    python scripts/make_tables.py --results results --max-l0 64
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List

# Metrics files to read, and the family label for a run, taken from its name
# prefix (the l1 table also holds the gated reference run).
METRICS_FILES = ("metrics_l1_sweep.csv", "metrics_topk_sweep.csv")
FAMILY_PREFIXES = (("l1_", "relu_l1"), ("topk_", "topk"), ("gated_", "gated"))

SUMMARY_HEADER = ["family", "run", "l0", "recon_mse", "explained_variance", "dead_rate"]


def read_rows(path: Path) -> List[Dict[str, str]]:
    """Read a metrics CSV into a list of dict rows."""
    with open(path, "r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def best_under_budget(rows: List[Dict[str, str]], max_l0: float):
    """Row with the lowest recon_mse among rows with l0 <= max_l0, or None."""
    eligible = [r for r in rows if float(r["l0"]) <= max_l0]
    if not eligible:
        return None
    return min(eligible, key=lambda r: float(r["recon_mse"]))


def to_markdown(rows: List[List[str]]) -> str:
    """Render summary rows as a GitHub-flavoured markdown table."""
    header = ["family", "run", "L0", "recon mse", "explained var", "dead rate"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> int:
    """Write the summary table and print it."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default="results")
    p.add_argument("--max-l0", type=float, default=64.0)
    p.add_argument("--markdown", action="store_true", help="also print a markdown table")
    args = p.parse_args()

    results_dir = Path(args.results)

    # Group every run row by family.
    by_family: Dict[str, List[Dict[str, str]]] = {}
    for name in METRICS_FILES:
        path = results_dir / name
        if not path.is_file():
            print(f"skipping {name}: not found")
            continue
        for row in read_rows(path):
            for prefix, family in FAMILY_PREFIXES:
                if row["run"].startswith(prefix):
                    by_family.setdefault(family, []).append(row)
                    break

    summary: List[List[str]] = []
    for _, family in FAMILY_PREFIXES:
        rows = by_family.get(family, [])
        best = best_under_budget(rows, args.max_l0)
        if best is None:
            print(f"skipping {family}: no run with l0 <= {args.max_l0}")
            continue
        summary.append([family, best["run"], best["l0"], best["recon_mse"],
                        best["explained_variance"], best["dead_rate"]])

    out_path = results_dir / "summary.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(SUMMARY_HEADER)
        writer.writerows(summary)
    for row in summary:
        print(" ".join(row))
    if args.markdown:
        print(to_markdown(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
