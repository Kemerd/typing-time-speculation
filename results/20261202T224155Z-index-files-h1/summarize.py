#!/usr/bin/env python3
"""Per-config figures of the whole-session run with the expert index, in absolute numbers.

    python summarize.py [--json OUT]

Everything is computed from turns.jsonl and index.jsonl in this folder. A turn that failed in any cell (the model
wrote a tool call the server could not parse) is left out of every config, so each config is measured on the same
turns; the count is printed.

Per config, each repetition and both together:

    ttft           median and 90th percentile of the turn's time to first token, ms
    ms/token       wall time of the turns divided by the tokens they generated
    tok/s          generated tokens divided by decode time, over every request
    first          the same for the first request of each turn (the one a placement made while typing serves)
    later          the same for the requests after a tool call
    hit            mean VRAM hit rate of the decodes, all requests and first requests
    read ms        mean time the first request spent reading its prompt
    wall           summed wall time of the turns, s
    J/turn         mean energy per turn

Then the same tok/s split by the kind of session (qa, edit, write, nofile) and by code against prose workspaces, and
what the index did in each cell (placements, experts moved, seconds spent placing).
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = ("cpp", "pyml", "rust")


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


def speed(reqs: list[dict]) -> float:
    """Generated tokens per second of decode time over a group of requests."""
    tokens = sum(r.get("completion_tokens") or 0 for r in reqs)
    ms = sum(r.get("decode_ms") or 0.0 for r in reqs)
    return 1000.0 * tokens / ms if ms else float("nan")


def mean(xs: list[float]) -> float:
    return statistics.mean(xs) if xs else float("nan")


def figures(turns: list[dict]) -> dict:
    """The figures of one group of turns."""
    reqs = [r for t in turns for r in t["requests"]]
    first = [t["requests"][0] for t in turns]
    later = [r for t in turns for r in t["requests"][1:]]
    tokens = sum(r.get("completion_tokens") or 0 for r in reqs)
    wall = sum(t["wall_ms"] for t in turns)
    energy = [t["energy_j"] for t in turns if t.get("energy_j") is not None]
    return {"turns": len(turns), "requests": len(reqs), "tokens": tokens,
            "first_tokens": sum(r.get("completion_tokens") or 0 for r in first),
            "passed": sum(t["checks"]["passed"] for t in turns), "total": sum(t["checks"]["total"] for t in turns),
            "ttft50": pct([t["ttft_ms"] for t in turns], 50), "ttft90": pct([t["ttft_ms"] for t in turns], 90),
            "ms_token": wall / tokens if tokens else float("nan"),
            "tok_s": speed(reqs), "first_tok_s": speed(first), "later_tok_s": speed(later),
            "hit": mean([r["hit_rate"] for r in reqs if r.get("hit_rate") is not None]),
            "first_hit": mean([r["hit_rate"] for r in first if r.get("hit_rate") is not None]),
            "first_read_ms": mean([r["prompt_ms"] for r in first if r.get("prompt_ms") is not None]),
            "wall_s": wall / 1000.0, "j_turn": mean(energy)}


HEAD = (f"{'config':<10} {'n':>3} {'checks':>7} {'ttft50':>7} {'ttft90':>7} {'ms/token':>8} {'tok/s':>6} {'first':>6} "
        f"{'later':>6} {'hit':>6} {'hit 1st':>7} {'read ms':>7} {'reqs':>5} {'tokens':>7} {'wall s':>7} {'J/turn':>6}")


def line(label: str, f: dict) -> str:
    return (f"{label:<10} {f['turns']:>3} {f['passed']:>3}/{f['total']:<3} {f['ttft50']:>7.0f} {f['ttft90']:>7.0f} "
            f"{f['ms_token']:>8.2f} {f['tok_s']:>6.1f} {f['first_tok_s']:>6.1f} {f['later_tok_s']:>6.1f} "
            f"{f['hit']:>6.3f} {f['first_hit']:>7.3f} {f['first_read_ms']:>7.0f} {f['requests']:>5} {f['tokens']:>7} "
            f"{f['wall_s']:>7.1f} {f['j_turn']:>6.0f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="also write the figures here")
    args = ap.parse_args()
    turns = load(HERE / "turns.jsonl")
    if not turns:
        print("no turns.jsonl")
        return 1
    key = lambda t: (t["session"], t["turn"])
    failed = sorted({key(t) for t in turns if t.get("ttft_ms") is None or t.get("wall_ms") is None
                     or not t.get("requests")})
    kept = [t for t in turns if key(t) not in failed]
    configs = list(dict.fromkeys(t["config"] for t in turns))
    reps = sorted({t["rep"] for t in turns})
    print(f"{HERE.name}: {len(turns)} turns, {len(kept)} kept; left out of every config because they failed "
          f"somewhere: {', '.join(f'{s} turn {n}' for s, n in failed) or 'none'}")
    out = {"left_out": failed, "configs": {}, "splits": {}, "index": []}
    print(HEAD)
    for c in configs:
        mine = [t for t in kept if t["config"] == c]
        out["configs"][c] = {}
        for rep in reps:
            sel = [t for t in mine if t["rep"] == rep]
            if sel:
                out["configs"][c][f"r{rep}"] = figures(sel)
                print(line(f"{c} r{rep}", out["configs"][c][f"r{rep}"]))
        out["configs"][c]["all"] = figures(mine)
        print(line(f"{c} all", out["configs"][c]["all"]))

    # the same speeds by the kind of session and by code against prose
    kinds = list(dict.fromkeys(t["session"].split("-")[1] for t in kept))
    groups = [(f"kind {k}", lambda t, k=k: t["session"].split("-")[1] == k) for k in kinds]
    groups += [("code", lambda t: t["workspace"] in CODE), ("prose", lambda t: t["workspace"] not in CODE)]
    groups += [("visit 1", lambda t: t["session"].endswith("-1")), ("visit 2", lambda t: t["session"].endswith("-2"))]
    for what, label in (("tok_s", "tok/s over every request"), ("first_tok_s", "tok/s of each turn's first request"),
                        ("first_hit", "VRAM hit rate of each turn's first request"),
                        ("ttft50", "median first-token time, ms"), ("ms_token", "wall ms per generated token")):
        print(f"\n{label}")
        print(f"{'group':<12} {'turns':>5} " + " ".join(f"{c:>8}" for c in configs))
        for name, pick in groups:
            row, n = [], 0
            for c in configs:
                sel = [t for t in kept if t["config"] == c and pick(t)]
                n = len(sel)
                f = figures(sel) if sel else {}
                row.append(f.get(what, float("nan")))
                out["splits"].setdefault(what, {}).setdefault(name, {})[c] = row[-1]
            fmt = "{:>8.3f}" if what == "first_hit" else "{:>8.2f}" if what == "ms_token" else "{:>8.0f}"
            print(f"{name:<12} {n:>5} " + " ".join(fmt.format(v) for v in row))

    # what the index did in each cell
    cells = [r for r in load(HERE / "index.jsonl") if r.get("kind") == "end"]
    if cells:
        print(f"\n{'cell':<14} {'placements':>10} {'moved':>8} {'place s':>8} {'stopped':>8} {'learned':>8}")
        for r in cells:
            s = r.get("server") or {}
            out["index"].append({"cell": r["cell"], **{k: s.get(k) for k in
                                                       ("placements", "moved", "place_s", "stopped", "learned")}})
            print(f"{r['cell']:<14} {s.get('placements', 0):>10} {s.get('moved', 0):>8} {s.get('place_s', 0.0):>8.1f} "
                  f"{s.get('stopped', 0):>8} {s.get('learned', 0):>8}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
