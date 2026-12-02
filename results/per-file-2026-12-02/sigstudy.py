#!/usr/bin/env python3
"""What do the signatures of real messages look like, read the way the server reads a draft?

    python sigstudy.py --out sigstudy.json

kindsig.py read each ask alone. A server reads a draft inside a conversation: the system prompt is already read, and
the draft's read (`GENT 0 draft=1 route=NAME`) reports only the message's own rows. This does that for every user
message of the benchmark's sessions and for kindsig.py's asks, each whole and cut to its first half (a message still
being typed), and writes each read's routing as per-layer shares to sigstudy.npz.

It then prints, for the session messages and for the asks:

    how alike two messages of the same kind are against two of different kinds (the session's kind is in its name:
    qa, edit, write, nofile; an ask's kind is kindsig.py's), under the plain cosine and with the pool's mean taken out
    how often a message's nearest other message is of its kind, and how often of its workspace
    how often a half-typed message's nearest whole message is itself

The numbers decide how the index tells kinds apart and where its thresholds go; nothing here measures speed.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stop-latency-2026-12-02"))
from engine_io import ENGINE, WORKSPACES, Engine, say, wait_gpu_free  # noqa: E402

sys.path.insert(0, r"L:\models\basalt-speculative")
from serve.engine.process import read_route  # noqa: E402

from kindsig import KINDS  # noqa: E402

SYSTEM = (HERE.parent.parent / "harness" / "specbench" / "prompts" / "agent_system.md")


def opening(system: str) -> str:
    """The conversation up to where a user's message starts."""
    return f"<|im_start|>system\n{system.strip()}<|im_end|>\n<|im_start|>user\n"


def messages() -> list[dict]:
    """Every user message of the benchmark's sessions, then kindsig.py's asks."""
    out = []
    for folder in sorted(p for p in WORKSPACES.iterdir() if (p / "sessions.json").is_file()):
        data = json.loads((folder / "sessions.json").read_text(encoding="utf-8"))
        for s in data["sessions"] if isinstance(data, dict) else data:
            sid = s.get("id") or s.get("name")
            for i, t in enumerate(s.get("turns", [])):
                text = t.get("text") or t.get("user") or t.get("message")
                if not isinstance(text, str) or not text.strip():
                    raise RuntimeError(f"{sid} turn {i}: no message text found")
                out.append({"pool": "sessions", "name": f"{sid}-t{i}", "ws": folder.name,
                            "kind": sid.split("-")[1], "text": text.strip()})
    for kind, (text_kind, original, more) in KINDS.items():
        for i, ask in enumerate([original] + more):
            out.append({"pool": "asks", "name": f"ask-{kind}-{i}", "ws": text_kind, "kind": kind, "text": ask})
    return out


def half(text: str) -> str:
    """The first half of a message's words: the message while it is still being typed."""
    words = text.split()
    return " ".join(words[:max(1, len(words) // 2)])


def shares(route: dict) -> np.ndarray:
    """A read's routing as dense per-layer shares."""
    layers, experts = route["layers"], route["experts"]
    dense = np.zeros(layers * experts, np.float64)
    for i, c in route["parts"][0]["count"].items():
        dense[i] = c
    grid = dense.reshape(layers, experts)
    sums = grid.sum(axis=1, keepdims=True)
    np.divide(grid, sums, out=grid, where=sums > 0)
    return grid.reshape(-1)


def likeness(vectors: np.ndarray, centre: bool) -> np.ndarray:
    """Every pair's cosine, with the mean of all the vectors taken out first when `centre`."""
    v = vectors - vectors.mean(axis=0, keepdims=True) if centre else vectors
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    v = v / np.where(norm > 0, norm, 1.0)
    return v @ v.T


def report(title: str, rows: list[dict], whole: np.ndarray, halves: np.ndarray) -> dict:
    out = {}
    kinds = np.array([r["kind"] for r in rows])
    places = np.array([r["ws"] for r in rows])
    n = len(rows)
    off = ~np.eye(n, dtype=bool)
    print(f"\n{title}: {n} messages, kinds {sorted(set(kinds))}")
    for label, centre in (("plain", False), ("mean taken out", True)):
        sim = likeness(whole, centre)
        same = sim[(kinds[:, None] == kinds[None, :]) & off]
        other = sim[kinds[:, None] != kinds[None, :]]
        nearest = np.where(off, sim, -np.inf).argmax(axis=1)
        by_kind = float((kinds[nearest] == kinds).mean())
        by_place = float((places[nearest] == places).mean())
        # a half-typed message against every whole one, centred with the whole ones' mean
        mean = whole.mean(axis=0, keepdims=True) if centre else 0.0
        a, b = halves - mean, whole - mean
        a = a / np.where(np.linalg.norm(a, axis=1, keepdims=True) > 0, np.linalg.norm(a, axis=1, keepdims=True), 1.0)
        b = b / np.where(np.linalg.norm(b, axis=1, keepdims=True) > 0, np.linalg.norm(b, axis=1, keepdims=True), 1.0)
        cross = a @ b.T
        itself = float((cross.argmax(axis=1) == np.arange(n)).mean())
        half_kind = float((kinds[np.where(off, cross, -np.inf).argmax(axis=1)] == kinds).mean())
        q = lambda x: [round(float(v), 3) for v in np.percentile(x, [5, 25, 50, 75, 95])]
        out[label] = {"same_kind": q(same), "other_kind": q(other), "nearest_same_kind": by_kind,
                      "nearest_same_place": by_place, "half_finds_itself": itself, "half_nearest_other_same_kind": half_kind,
                      "half_to_itself": q(np.diag(cross))}
        print(f"  {label:15s} same kind p5/25/50/75/95 {q(same)}  other kind {q(other)}")
        print(f"  {'':15s} nearest other message: same kind {by_kind:.2f}, same workspace {by_place:.2f}; a half-typed "
              f"message: nearest whole one is itself {itself:.2f} (likeness to itself {q(np.diag(cross))}), nearest "
              f"other whole one is its kind {half_kind:.2f}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", default=ENGINE)
    args = ap.parse_args()
    rows = messages()
    start = opening(SYSTEM.read_text(encoding="utf-8"))
    index = HERE / "work" / "sigstudy"
    shutil.rmtree(index, ignore_errors=True)
    wait_gpu_free()
    eng = Engine(index, HERE / "sigstudy-engine.log", engine=args.engine)
    say(f"loaded in {eng.load_s:.0f} s")
    whole, halves = [], []
    try:
        r = eng.gent(start, 0, "draft=1")
        say(f"conversation opened: {r['prompt']} tokens")
        for k, row in enumerate(rows):
            for part, text, into in (("w", row["text"], whole), ("h", half(row["text"]), halves)):
                name = f"m{k}{part}"
                r = eng.gent(start + text, 0, f"draft=1 route={name}")
                route = read_route(index / f"{name}.route")
                if route is None or not route["parts"] or not route["parts"][0]["count"]:
                    raise RuntimeError(f"no routing recorded for {row['name']} ({part})")
                row[f"rows_{part}"], row[f"read_{part}"] = int(route["parts"][0]["rows"]), r["read"]
                row[f"reused_{part}"] = r["reused"]
                into.append(shares(route))
            say(f"{row['name']}: whole {row['rows_w']} rows (reused {row['reused_w']}), half {row['rows_h']} rows")
    finally:
        eng.stop()
    whole, halves = np.stack(whole), np.stack(halves)
    np.savez_compressed(HERE / "sigstudy.npz", whole=whole.astype(np.float32), halves=halves.astype(np.float32))
    out = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "messages": rows, "pools": {}}
    for pool, title in (("sessions", "session messages"), ("asks", "kindsig asks")):
        pick = [i for i, r in enumerate(rows) if r["pool"] == pool]
        out["pools"][pool] = report(title, [rows[i] for i in pick], whole[pick], halves[pick])
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
