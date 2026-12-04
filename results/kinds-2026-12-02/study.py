#!/usr/bin/env python3
"""Which entry of an index best predicts where a request's reply will route? An offline study of traced sessions.

    python study.py TRACE_DIR [--out study.json] [--top 128] [--against project]

TRACE_DIR holds what a server traced during a benchmark cell: trace.jsonl (one line per learned request: project
root, session, whether it opens a turn, a hash of the turn's user message, the paths in play) and NAME.npz per
request (`sig`, what reading the user's message routed to, and `work`, what the reply routed to, both as per-layer
shares).

Each request is a target in the order it ran. Every predictor sees only the requests before it, as a server would,
and names the `--top` experts per layer it would place. The score is the share of the target's reply routing that
falls on the named experts, averaged over the layers: 1.0 means every expert the reply used was named.

Predictors:

    own             the target's own routing: the most any placement of this size can cover
    last            the reply before it in the project (about what the adaptive placement holds)
    project         the project's entry: a moving average of every earlier reply in the project (rate 0.2)
    same place      the same average over only the earlier replies at the target's place in a turn (the ones that
                    open a turn, or the ones after a tool call); "same place, all" over every project
    place + project the same-place average with a quarter of the project's under it
    place both      the same-place averages of the project and of every project, equal weights, over a quarter of
                    the project's
    blend + place   the first-reply blend over every project (T 0.1) and the project's same-place average, equal
                    weights, over a quarter of the project's
    files           the entries of the files in play at halving weights over a quarter of the project's
    nearest         the earlier turn of the project whose message signature is most like the target's
    blend T         earlier turns of the project weighted by exp((likeness - best likeness) / T)
    blend T, all    the same over the earlier turns of every project
    blend + files   the blend at the weight of one named file, then the files, then a quarter of the project's

    prediction      what the speculator's latest reply to the draft routed to (a fork request traced before the
                    target in its session); "predictions" is the mean over the drafts of the turn, and
                    "prediction + place" lays the latest over the place-both entry at equal weights

    everything      the first-reply blend over every project (T 0.1), the same-place averages of the project and
                    of every project and, when there is one, the latest prediction, at equal weights over a
                    quarter of the project's

A fork request is never a target and teaches no entry. A turn's entry is the mean of its replies ("turn") or its first reply alone ("first"). Scores are given for the
requests that open a turn, where a placement made while typing lands, and for the ones after a tool call.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RATE = 0.2                     # the index's learning rate
DECAY, ROOT_WEIGHT = 0.5, 0.25  # a want's weights: each further named path, and the project under them
CODE = ("cpp", "pyml", "rust")


def load(folder: Path) -> list[dict]:
    """The traced requests in the order they ran, with their vectors."""
    rows = []
    with (folder / "trace.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    rows.sort(key=lambda r: r["time"])
    for r in rows:
        with np.load(folder / f"{r['name']}.npz") as z:
            r["work"] = z["work"].astype(np.float32)
            r["sig"] = z["sig"].astype(np.float32) if z["sig"].size else None
        r["ws"] = Path(r["root"]).name
        r["turn"] = (r["root"], r["session"], r["text"])
        r["files"] = [rel for kind, rel in r["paths"] if kind == "file"]
        r["fork"] = bool(r.get("fork"))
    return rows


def dims(n: int) -> tuple[int, int]:
    """(layers, experts) of a vector of n pairs: the model's 512 experts a layer."""
    if n % 512:
        raise SystemExit(f"a vector of {n} pairs is not a whole number of 512-expert layers")
    return n // 512, 512


def cover(want: np.ndarray | None, target: np.ndarray, top: int) -> float:
    """The share of `target` (per-layer shares) on the `top` largest entries of `want` in each layer."""
    if want is None:
        return float("nan")
    layers, experts = dims(target.size)
    grid = want.reshape(layers, experts)
    cols = np.argpartition(-grid, top - 1, axis=1)[:, :top]
    named = np.take_along_axis(grid, cols, axis=1) > 0
    got = np.take_along_axis(target.reshape(layers, experts), cols, axis=1) * named
    return float(got.sum(axis=1).mean())


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(a @ b) / (na * nb) if na > 0 and nb > 0 else 0.0


def blend(sig: np.ndarray, turns: list[dict], key: str, sharp: float) -> np.ndarray | None:
    """Earlier turns' entries weighted by how alike their signature is to `sig`."""
    turns = [t for t in turns if t["sig"] is not None and t[key] is not None]
    if not turns:
        return None
    like = np.array([cosine(sig, t["sig"]) for t in turns])
    w = np.exp((like - like.max()) / sharp)
    return sum(x * t[key] for x, t in zip(w, turns)) / float(w.sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--out")
    ap.add_argument("--top", type=int, default=128)
    ap.add_argument("--against", default="project", help="the predictor every other one is paired with")
    args = ap.parse_args()
    rows = load(Path(args.trace))
    sharps = (0.01, 0.02, 0.05, 0.1)
    project: dict[str, np.ndarray] = {}            # root -> its entry
    files: dict[tuple, np.ndarray] = {}            # (root, rel) -> its entry
    last: dict[str, np.ndarray] = {}               # root -> the reply before
    turns: dict[tuple, dict] = {}                  # turn -> {"root", "sig", "first", "turn", "n"}
    place: dict[tuple, np.ndarray] = {}            # (root or None for every project, opens) -> that place's entry
    forecast: dict[str, list] = {}                 # session -> the speculator's replies since its last real request
    scores: list[dict] = []
    for r in rows:
        root, target = r["root"], r["work"]
        if r["fork"]:
            forecast.setdefault(r["session"], []).append(target)
            continue
        guesses = forecast.pop(r["session"], [])
        sig = r["sig"]
        mine = [t for k, t in turns.items() if t["root"] == root and k != r["turn"]]
        others = [t for k, t in turns.items() if k != r["turn"]]
        s = {"opens": r["opens"], "ws": r["ws"], "code": r["ws"] in CODE, "has_sig": sig is not None,
             "seen": len(mine), "own": cover(target, target, args.top), "last": cover(last.get(root), target, args.top),
             "project": cover(project.get(root), target, args.top)}
        at, at_all = place.get((root, r["opens"])), place.get((None, r["opens"]))
        whole = None                                   # the sum the lookup places, when it has every part
        s["same place"] = cover(at, target, args.top)
        s["same place, all"] = cover(at_all, target, args.top)
        s["place + project"] = cover(None if at is None else at + ROOT_WEIGHT * project[root], target, args.top)
        if guesses:
            s["prediction"] = cover(guesses[-1], target, args.top)
            s["predictions"] = cover(sum(guesses) / len(guesses), target, args.top)
            s["guesses"] = len(guesses)
        if at is not None and at_all is not None:
            s["place both"] = cover(at + at_all + ROOT_WEIGHT * project[root], target, args.top)
            if guesses:
                s["prediction + place"] = cover(guesses[-1] + (at + at_all + ROOT_WEIGHT * project[root]) / 2.25,
                                                target, args.top)
            mix = blend(sig, others, "first", 0.1) if sig is not None else None
            if mix is not None:
                s["blend + place"] = cover(mix + at + ROOT_WEIGHT * project[root], target, args.top)
                whole = mix + at + at_all + ROOT_WEIGHT * project[root] + (guesses[-1] if guesses else 0.0)
                s["everything"] = cover(whole, target, args.top)
        named = [files[(root, rel)] for rel in r["files"] if (root, rel) in files]
        if whole is not None:
            # the same sum with the entries of the files in play laid over it, weighted as the per-file lookup does
            total, weight = whole.copy(), 1.0
            for vec in named:
                total += weight * vec
                weight *= DECAY
            s["everything + files"] = cover(total, target, args.top)

        def with_files(first: np.ndarray | None) -> np.ndarray | None:
            parts = ([first] if first is not None else []) + named
            if not parts:
                return project.get(root)
            total, weight = np.zeros_like(target), 1.0
            for vec in parts:
                total += weight * vec
                weight *= DECAY
            if root in project:
                total += ROOT_WEIGHT * project[root]
            return total

        s["files"] = cover(with_files(None), target, args.top)
        if sig is not None:
            with_sig = [t for t in mine if t["sig"] is not None]
            if with_sig:
                best = max(with_sig, key=lambda t: cosine(sig, t["sig"]))
                s["nearest turn"] = cover(best["turn"], target, args.top)
                s["nearest first"] = cover(best["first"], target, args.top)
                s["best likeness"] = cosine(sig, best["sig"])
            for sharp in sharps:
                for key in ("turn", "first"):
                    s[f"blend {sharp} {key}"] = cover(blend(sig, mine, key, sharp), target, args.top)
                    s[f"blend {sharp} {key}, all"] = cover(blend(sig, others, key, sharp), target, args.top)
                s[f"blend {sharp} turn + files"] = cover(with_files(blend(sig, mine, "turn", sharp)), target, args.top)
                s[f"blend {sharp} first + files"] = cover(with_files(blend(sig, mine, "first", sharp)), target,
                                                          args.top)
        scores.append(s)
        # the request is now history: every entry learns from it
        project[root] = target.copy() if root not in project else (1 - RATE) * project[root] + RATE * target
        for rel in r["files"]:
            k = (root, rel)
            files[k] = target.copy() if k not in files else (1 - RATE) * files[k] + RATE * target
        last[root] = target
        for k in ((root, r["opens"]), (None, r["opens"])):
            place[k] = target.copy() if k not in place else (1 - RATE) * place[k] + RATE * target
        t = turns.setdefault(r["turn"], {"root": root, "sig": sig, "first": None, "turn": None, "n": 0})
        if t["sig"] is None:
            t["sig"] = sig
        if t["first"] is None and r["opens"]:
            t["first"] = target
        t["turn"] = target.copy() if t["turn"] is None else (t["turn"] * t["n"] + target) / (t["n"] + 1)
        t["n"] += 1

    names = [k for k in dict.fromkeys(k for s in scores for k in s)
             if k not in ("opens", "ws", "code", "has_sig", "seen", "best likeness", "guesses")]
    out = {"requests": len(rows), "turns": len(turns), "top": args.top, "groups": {}}
    print(f"{len(scores)} requests in {len(turns)} turns and {len(rows) - len(scores)} forks; "
          f"{sum(s['has_sig'] for s in scores)} with a signature; "
          f"{args.top} experts a layer named")
    groups = [("opens a turn", lambda s: s["opens"]), ("after a tool call", lambda s: not s["opens"]),
              ("opens a turn, code", lambda s: s["opens"] and s["code"]),
              ("opens a turn, prose", lambda s: s["opens"] and not s["code"]),
              ("opens a turn, 3+ earlier turns", lambda s: s["opens"] and s["seen"] >= 3),
              ("opens a turn after a prediction", lambda s: s["opens"] and "prediction + place" in s)]
    for title, pick in groups:
        # the same requests for every predictor: a signature, and an earlier turn of the project to compare with
        sel = [s for s in scores if pick(s) and "nearest turn" in s and not np.isnan(s["same place"])
               and args.against in s]
        if not sel:
            continue
        print(f"\n{title}: {len(sel)} requests (of {sum(1 for s in scores if pick(s))}); "
              f"likeness to the nearest earlier turn, median {np.median([s['best likeness'] for s in sel]):.3f}")
        out["groups"][title] = {"requests": len(sel)}
        for name in names:
            vals = [s[name] for s in sel if name in s and not np.isnan(s[name])]
            if len(vals) != len(sel):
                continue
            base = [s[args.against] for s in sel]
            diff = np.array(vals) - np.array(base)
            se = float(diff.std(ddof=1) / len(diff) ** 0.5) if len(diff) > 1 else float("nan")
            out["groups"][title][name] = {"mean": float(np.mean(vals)), "against": args.against,
                                          "difference": float(diff.mean()), "se": se}
            print(f"  {name:28s} {np.mean(vals):.3f}   against {args.against} {diff.mean():+.3f} ± {se:.3f}")
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
