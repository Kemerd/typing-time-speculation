#!/usr/bin/env python3
"""Per-config figures of a matrix run, led by time per generated token and first-token latency.

    python summarize.py [RUN_DIR ...]

With no argument it reads the run folder this file is in. Several run folders are printed one after the other, so a
run can be set beside an earlier one. Everything is computed from turns.jsonl and speculation.jsonl.

Per config and repetition:

    turns          turns run, and how many of their checks passed
    ttft           median and 90th percentile of the turn's time to first token, ms
    ms/token       wall time of the turns divided by the tokens they generated
    decode         generated tokens divided by decode time, over every request (tokens per second)
    hit            mean VRAM hit rate of the requests' decodes
    requests       requests sent (a turn is one or more round trips with tools between them)
    wall           summed wall time of the turns, s
    worst          the slowest turn's wall time, s
    enter wait     the longest any turn's Enter waited on speculative work, ms
    wasted         speculative work that was thrown away, summed, s
    J/turn         mean energy per turn

Then, per config against the baseline, the turns paired by (repetition, session, turn): the median of the per-turn
change in first-token time and in wall time per generated token.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = "B0"


def load(path: Path) -> list[dict]:
    """One JSON object per line; a missing file is an empty list."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(xs: list[float], q: float) -> float:
    """The q-th percentile by linear interpolation; nan for an empty list."""
    xs = sorted(xs)
    if not xs:
        return float("nan")
    pos = (len(xs) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def turn_key(t: dict) -> tuple:
    return t["rep"], t["session"], t["turn"]


def figures(turns: list[dict], spec: dict) -> dict:
    """The figures of one group of turns."""
    reqs = [r for t in turns for r in t.get("requests") or []]
    tokens = sum(r.get("completion_tokens") or 0 for r in reqs)
    decode_ms = sum(r.get("decode_ms") or 0.0 for r in reqs)
    hits = [r["hit_rate"] for r in reqs if r.get("hit_rate") is not None]
    wall = sum(t["wall_ms"] for t in turns)
    passed = sum((t.get("checks") or {}).get("passed", 0) for t in turns)
    total = sum((t.get("checks") or {}).get("total", 0) for t in turns)
    waits, wasted = [], 0.0
    for t in turns:
        s = spec.get((t["config"],) + turn_key(t))
        if not s:
            continue
        waits.append(((s.get("enter") or {}).get("waited_ms")) or 0.0)
        wasted += ((s.get("speculation") or {}).get("wasted_ms")) or 0.0
    energy = [t["energy_j"] for t in turns if t.get("energy_j") is not None]
    return {"turns": len(turns), "passed": passed, "total": total,
            "ttft50": pct([t["ttft_ms"] for t in turns], 50), "ttft90": pct([t["ttft_ms"] for t in turns], 90),
            "ms_token": wall / tokens if tokens else float("nan"),
            "tok_s": 1000.0 * tokens / decode_ms if decode_ms else float("nan"),
            "hit": statistics.mean(hits) if hits else float("nan"), "requests": len(reqs), "tokens": tokens,
            "wall_s": wall / 1000.0, "worst_s": max(t["wall_ms"] for t in turns) / 1000.0,
            "wait_ms": max(waits) if waits else 0.0, "wasted_s": wasted / 1000.0,
            "j_turn": statistics.mean(energy) if energy else float("nan")}


def checks_shape(turns: list[dict]) -> str:
    """How a turn's checks are stored, so a changed harness is noticed instead of printing zeros."""
    for t in turns:
        c = t.get("checks")
        if isinstance(c, dict):
            return ",".join(sorted(c))
    return ""


def line(label: str, f: dict) -> str:
    return (f"{label:<10} {f['turns']:>3} {f['passed']:>4}/{f['total']:<4} {f['ttft50']:>7.0f} {f['ttft90']:>7.0f} "
            f"{f['ms_token']:>8.2f} {f['tok_s']:>7.1f} {f['hit']:>6.3f} {f['requests']:>5} {f['tokens']:>7} "
            f"{f['wall_s']:>7.1f} {f['worst_s']:>6.1f} {f['wait_ms']:>7.0f} {f['wasted_s']:>7.1f} {f['j_turn']:>6.0f}")


def report(run: Path) -> None:
    turns = load(run / "turns.jsonl")
    if not turns:
        print(f"{run}: no turns.jsonl")
        return
    spec = {(s["config"],) + turn_key(s): s for s in load(run / "speculation.jsonl")}
    configs = list(dict.fromkeys(t["config"] for t in turns))
    reps = sorted({t["rep"] for t in turns})
    print(f"\n{run.name}: {len(turns)} turns, configs {' '.join(configs)}, reps {reps}, "
          f"checks stored as [{checks_shape(turns)}]")
    print(f"{'config':<10} {'n':>3} {'checks':>9} {'ttft50':>7} {'ttft90':>7} {'ms/token':>8} {'tok/s':>7} "
          f"{'hit':>6} {'reqs':>5} {'tokens':>7} {'wall s':>7} {'worst':>6} {'wait ms':>7} {'wasted':>7} {'J/turn':>6}")
    for c in configs:
        mine = [t for t in turns if t["config"] == c]
        for rep in reps:
            sel = [t for t in mine if t["rep"] == rep]
            if sel:
                print(line(f"{c} r{rep}", figures(sel, spec)))
        print(line(f"{c} all", figures(mine, spec)))
    # paired against the baseline: the same turn of the same session in the same repetition
    base = {turn_key(t): t for t in turns if t["config"] == BASELINE}
    if not base:
        return
    print(f"\npaired with {BASELINE} by (rep, session, turn): median per-turn change")
    print(f"{'config':<10} {'pairs':>5} {'ttft ms':>9} {'ttft %':>8} {'ms/token %':>11} {'faster':>7}")
    for c in configs:
        if c == BASELINE:
            continue
        d_ms, d_pct, d_tok, faster = [], [], [], 0
        for t in (t for t in turns if t["config"] == c):
            b = base.get(turn_key(t))
            if b is None or not b["ttft_ms"]:
                continue
            d_ms.append(t["ttft_ms"] - b["ttft_ms"])
            d_pct.append(100.0 * (t["ttft_ms"] - b["ttft_ms"]) / b["ttft_ms"])
            faster += t["ttft_ms"] < b["ttft_ms"]
            tok_t = sum(r.get("completion_tokens") or 0 for r in t.get("requests") or [])
            tok_b = sum(r.get("completion_tokens") or 0 for r in b.get("requests") or [])
            if tok_t and tok_b:
                per_t, per_b = t["wall_ms"] / tok_t, b["wall_ms"] / tok_b
                d_tok.append(100.0 * (per_t - per_b) / per_b)
        if d_ms:
            print(f"{c:<10} {len(d_ms):>5} {pct(d_ms, 50):>+9.0f} {pct(d_pct, 50):>+7.1f}% {pct(d_tok, 50):>+10.1f}% "
                  f"{faster:>4}/{len(d_ms)}")


def main() -> int:
    runs = [Path(a) for a in sys.argv[1:]] or [HERE]
    for run in runs:
        report(run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
