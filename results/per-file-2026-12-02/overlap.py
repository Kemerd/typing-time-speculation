#!/usr/bin/env python3
"""What predicts a request's decode routing: the file, the project, or the kind of task?

    python overlap.py

From workplace.py's route files (request A of the record run, request B of the first base run). For each request B,
the share of its decode routing (rows) that lands on the top N experts per layer of a predictor:

    itself                      its own decode (the most a top-N set can cover)
    same file, other task       request A's decode on the same file
    same file, its read         request A's prompt routing on the same file
    same project, other task    request A's decode on the project's other files, summed
    same project, same task     request B's decode on the project's other files, summed
    other project, same task    request B's decode on the files of the other project of the same kind, summed
    other kind, same position   request B's decode on the files of the two projects of the other kind, summed
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, r"L:\models\basalt-speculative")
from serve.engine.process import read_route  # noqa: E402

from workplace import FOLDERS, key, order  # noqa: E402

KIND = {"cpp": "code", "rust": "code", "book": "text", "prose": "text"}
TOPS = (32, 64)


def dense(route: dict, part: int) -> np.ndarray:
    v = np.zeros((route["layers"], route["experts"]))
    for i, c in route["parts"][part]["count"].items():
        v.flat[i] += c
    return v


def covered(target: np.ndarray, predictor: np.ndarray, top: int) -> float:
    """The share of target's rows on the predictor's top experts of each layer."""
    idx = np.argsort(-predictor, axis=1, kind="stable")[:, :top]
    return float(np.take_along_axis(target, idx, axis=1).sum() / target.sum())


def main() -> int:
    files = order()
    a, b = {}, {}
    for ws, _, name in files:
        k = key(ws, name)
        ra = read_route(HERE / "work" / "workplace-record" / f"{k}.route")
        rb = read_route(HERE / "work" / "workplace-base-1" / f"{k}-b.route")
        if ra is None or rb is None:
            print(f"missing route for {k}")
            return 1
        a[(ws, name)] = (dense(ra, 0), dense(ra, 1))
        b[(ws, name)] = dense(rb, 1)
    rows = {}
    for ws, _, name in files:
        t = b[(ws, name)]
        same_proj = [f for f in b if f[0] == ws and f[1] != name]
        other_proj = [f for f in b if f[0] != ws and KIND[f[0]] == KIND[ws]]
        other_kind = [f for f in b if KIND[f[0]] != KIND[ws]]
        preds = {
            "itself": t,
            "same file, other task": a[(ws, name)][1],
            "same file, its read": a[(ws, name)][0],
            "same project, other task": sum(a[f][1] for f in same_proj),
            "same project, same task": sum(b[f] for f in same_proj),
            "other project, same task": sum(b[f] for f in other_proj),
            "other kind of text": sum(b[f] for f in other_kind),
        }
        for label, p in preds.items():
            for top in TOPS:
                rows.setdefault((label, KIND[ws], top), []).append(covered(t, p, top))
    print(f"{'predictor':28s} " + " ".join(f"{kind + ' top' + str(top):>12s}" for kind in ("code", "text") for top in TOPS))
    for label in ("itself", "same file, other task", "same file, its read", "same project, other task",
                  "same project, same task", "other project, same task", "other kind of text"):
        print(f"{label:28s} " + " ".join(f"{statistics.mean(rows[(label, kind, top)]):12.3f}"
                                         for kind in ("code", "text") for top in TOPS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
