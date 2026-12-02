#!/usr/bin/env python3
"""The control the review asked for: how much of a file's decode routing the decodes of OTHER projects' files cover,
beside the decodes of the same project's other files (analyze.py's project_decodes). CPU only, from the route files
vectors.py left in work/vectors.

    python analyze_control.py --vectors vectors.json --out analysis-control.json

other_decodes_7: the mean of 7 decodes drawn from the other projects (the same count project_decodes averages), 200 draws
per file; other_decodes_all: all 48 of them. Every generation in vectors.py used one ask, so both rows share it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analyze import HERE, coverage, dense, dist, read_route


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--draws", type=int, default=200)
    a = ap.parse_args()
    meta = json.loads(Path(a.vectors).read_text())
    files = meta["files"]
    index = HERE / "work" / "vectors"
    decs = {f["key"]: dense(read_route(index / f"{f['key']}_g.route"), 1) for f in files}
    norm = {k: v / max(v.sum(), 1.0) for k, v in decs.items()}
    rng = np.random.default_rng(7)
    rows = {f"{p}@{kk}": [] for p in ("project_decodes", "other_decodes_7", "other_decodes_all") for kk in (a.k, 2 * a.k)}
    by_ws: dict[str, dict[str, list[float]]] = {}
    for f in files:
        d = decs[f["key"]]
        same = [g["key"] for g in files if g["ws"] == f["ws"] and g["key"] != f["key"]]
        other = [g["key"] for g in files if g["ws"] != f["ws"]]
        pd = sum(norm[k] for k in same)
        po = sum(norm[k] for k in other)
        w = by_ws.setdefault(f["ws"], {})
        for kk in (a.k, 2 * a.k):
            draws = [coverage(d, sum(norm[k] for k in rng.choice(other, len(same), replace=False)), kk)
                     for _ in range(a.draws)]
            for name, v in (("project_decodes", coverage(d, pd, kk)), ("other_decodes_7", float(np.mean(draws))),
                            ("other_decodes_all", coverage(d, po, kk))):
                rows[f"{name}@{kk}"].append(v)
                w.setdefault(f"{name}@{kk}", []).append(v)
    res = {"k": a.k, "draws": a.draws, "n_files": len(files), "coverage": {c: dist(v) for c, v in rows.items()},
           "coverage_by_ws": {ws: {c: round(float(np.mean(v)), 4) for c, v in d.items()} for ws, d in by_ws.items()}}
    Path(a.out).write_text(json.dumps(res, indent=1))
    for c, v in res["coverage"].items():
        print(f"coverage {c:24s} {v}")
    for ws, d in res["coverage_by_ws"].items():
        print(f"{ws:10s} " + "  ".join(f"{c} {v:.3f}" for c, v in d.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
