#!/usr/bin/env python3
"""(b)/(c) Predictiveness and specificity of routing vectors, from vectors.py's route files.

    python analyze.py --vectors vectors.json --out analysis.json [--k 32]

Per pair of vectors, per layer: the overlap of the top-K experts (|A n B| / K) and the Spearman rank correlation over
all experts, each averaged over the layers. Pairs: a file's read vs its own decode; reads within a folder; reads across
folders of one project; reads across projects; each read and each decode against the stock placement (the engine's
profile ranking). For the decode, also the routing mass the top-K set of a predictor covers (a hit-rate proxy):
its own read, its project's other reads summed (leave-one-out, a per-project entry), and the stock profile.
"""
from __future__ import annotations

import argparse
import itertools
import json
import struct
from pathlib import Path

import numpy as np

from engine_io import WORKTREE, read_route

HERE = Path(__file__).resolve().parent
PROFILE = WORKTREE / "data" / "profiles" / "qwen4exp-48x512.prof"


def dense(route: dict, part: int | None) -> np.ndarray:
    L, E = route["layers"], route["experts"]
    v = np.zeros(L * E, dtype=np.float64)
    parts = route["parts"] if part is None else [route["parts"][part]]
    for p in parts:
        for i, c in p["count"].items():
            v[i] += c
    return v.reshape(L, E)


def stock_scores(L: int, E: int) -> np.ndarray:
    """The profile as a score per pair: higher = ranked earlier (rank order within each layer)."""
    raw = PROFILE.read_bytes()
    _, nl, ne, _, n = struct.unpack_from("<5I", raw, 0)
    assert (nl, ne) == (L, E), (nl, ne)
    pairs = struct.unpack_from(f"<{2 * n}H", raw, 20)
    s = np.full((L, E), -1e9)
    for r in range(n):
        l, e = pairs[2 * r], pairs[2 * r + 1]
        if s[l, e] == -1e9:
            s[l, e] = -r
    return s


def ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks per row (ties share their mean rank)."""
    out = np.empty_like(x, dtype=np.float64)
    for i, row in enumerate(x):
        order = np.argsort(row, kind="mergesort")
        r = np.empty(len(row))
        r[order] = np.arange(len(row), dtype=np.float64)
        vals, inv = np.unique(row, return_inverse=True)
        sums = np.bincount(inv, weights=r)
        cnt = np.bincount(inv)
        out[i] = (sums / cnt)[inv]
    return out


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = ranks(a), ranks(b)
    ra -= ra.mean(axis=1, keepdims=True)
    rb -= rb.mean(axis=1, keepdims=True)
    den = np.sqrt((ra * ra).sum(axis=1) * (rb * rb).sum(axis=1))
    ok = den > 0
    return float(((ra * rb).sum(axis=1)[ok] / den[ok]).mean())


def topk(a: np.ndarray, k: int) -> np.ndarray:
    """Per layer, a mask of the k highest (index order breaks ties, as the engine's place_swaps does)."""
    idx = np.argsort(-a, axis=1, kind="stable")[:, :k]
    m = np.zeros_like(a, dtype=bool)
    np.put_along_axis(m, idx, True, axis=1)
    return m


def overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    return float((topk(a, k) & topk(b, k)).sum(axis=1).mean() / k)


def coverage(target: np.ndarray, predictor: np.ndarray, k: int) -> float:
    """The share of `target`'s routed entries that fall in `predictor`'s top-k per layer."""
    tot = target.sum()
    return float((target * topk(predictor, k)).sum() / tot) if tot > 0 else float("nan")


def dist(xs: list[float]) -> dict:
    a = np.array([x for x in xs if x == x])
    if a.size == 0:
        return {"n": 0}
    q = np.percentile(a, [0, 10, 50, 90, 100])
    return {"n": int(a.size), "mean": round(float(a.mean()), 4), "min": round(float(q[0]), 4),
            "p10": round(float(q[1]), 4), "median": round(float(q[2]), 4), "p90": round(float(q[3]), 4),
            "max": round(float(q[4]), 4)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=32)
    args = ap.parse_args()
    k = args.k
    meta = json.loads(Path(args.vectors).read_text())
    index = HERE / "work" / "vectors"
    files = meta["files"]
    reads, decs = {}, {}
    for f in files:
        rr = read_route(index / f"{f['key']}_r.route")
        rg = read_route(index / f"{f['key']}_g.route")
        reads[f["key"]] = dense(rr, 0)
        decs[f["key"]] = dense(rg, 1)
    L, E = next(iter(reads.values())).shape
    stock = stock_scores(L, E)
    res = {"k": k, "profile": str(PROFILE), "pairs": {}, "coverage": {}, "per_file": []}
    cat = {"file_vs_decode": [], "within_folder": [], "across_folders": [], "across_projects": [],
           "read_vs_stock": [], "decode_vs_stock": [], "decode_vs_other_decode_same_project": [],
           "decode_vs_decode_across_projects": []}
    sp = {c: [] for c in cat}
    for f in files:
        a, d = reads[f["key"]], decs[f["key"]]
        cat["file_vs_decode"].append(overlap(a, d, k)); sp["file_vs_decode"].append(spearman(a, d))
        cat["read_vs_stock"].append(overlap(a, stock, k)); sp["read_vs_stock"].append(spearman(a, stock))
        cat["decode_vs_stock"].append(overlap(d, stock, k)); sp["decode_vs_stock"].append(spearman(d, stock))
    for f, g in itertools.combinations(files, 2):
        a, b = reads[f["key"]], reads[g["key"]]
        if f["ws"] != g["ws"]:
            c = "across_projects"
        elif f["folder"] == g["folder"]:
            c = "within_folder"
        else:
            c = "across_folders"
        cat[c].append(overlap(a, b, k)); sp[c].append(spearman(a, b))
        da, db = decs[f["key"]], decs[g["key"]]
        c2 = "decode_vs_other_decode_same_project" if f["ws"] == g["ws"] else "decode_vs_decode_across_projects"
        cat[c2].append(overlap(da, db, k)); sp[c2].append(spearman(da, db))
    for c in cat:
        res["pairs"][c] = {"topk_overlap": dist(cat[c]), "spearman": dist(sp[c])}
    # the decode's routing mass covered by each predictor's top-K (and top-2K) per layer
    cov = {f"{p}@{kk}": [] for p in ("own_read", "project_reads", "project_decodes", "stock", "own_decode")
           for kk in (k, 2 * k)}
    for f in files:
        d = decs[f["key"]]
        proj = [g for g in files if g["ws"] == f["ws"] and g["key"] != f["key"]]
        pr = sum(reads[g["key"]] / max(reads[g["key"]].sum(), 1.0) for g in proj)
        pd = sum(decs[g["key"]] / max(decs[g["key"]].sum(), 1.0) for g in proj)
        row = {"key": f["key"], "ws": f["ws"], "file": f["file"]}
        for kk in (k, 2 * k):
            for name, pred in (("own_read", reads[f["key"]]), ("project_reads", pr), ("project_decodes", pd),
                               ("stock", stock), ("own_decode", d)):
                v = coverage(d, pred, kk)
                cov[f"{name}@{kk}"].append(v)
                row[f"{name}@{kk}"] = round(v, 4)
        res["per_file"].append(row)
    # the stock placement as loaded: the profile's first `expert_slots` pairs (INFO), not a per-layer top-K
    slots = 0
    for line in meta.get("info", []):
        for kv in line.split():
            if kv.startswith("expert_slots="):
                slots = int(kv.split("=")[1])
    if slots > 0:
        raw = PROFILE.read_bytes()
        n = struct.unpack_from("<5I", raw, 0)[4]
        pairs = struct.unpack_from(f"<{2 * n}H", raw, 20)
        res_mask = np.zeros((L, E), dtype=bool)
        for r in range(min(slots, n)):
            res_mask[pairs[2 * r], pairs[2 * r + 1]] = True
        res["stock_slots"] = slots
        res["stock_slots_per_layer"] = dist(res_mask.sum(axis=1).astype(float).tolist())
        cov["stock_resident"] = [float((decs[f["key"]] * res_mask).sum() / decs[f["key"]].sum()) for f in files]
        cov["stock_resident_read"] = [float((reads[f["key"]] * res_mask).sum() / reads[f["key"]].sum()) for f in files]
        for row, v, w in zip(res["per_file"], cov["stock_resident"], cov["stock_resident_read"]):
            row["stock_resident"], row["stock_resident_read"] = round(v, 4), round(w, 4)
    res["coverage"] = {c: dist(v) for c, v in cov.items()}
    by_ws = {}
    for row in res["per_file"]:
        w = by_ws.setdefault(row["ws"], {})
        for c in cov:
            w.setdefault(c, []).append(row[c])
    res["coverage_by_ws"] = {ws: {c: round(float(np.mean(v)), 4) for c, v in d.items()} for ws, d in by_ws.items()}
    Path(args.out).write_text(json.dumps(res, indent=1))
    for c, v in res["pairs"].items():
        print(f"{c:40s} overlap@{k} {v['topk_overlap']}  spearman {v['spearman']}")
    for c, v in res["coverage"].items():
        print(f"coverage {c:28s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
