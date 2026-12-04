#!/usr/bin/env python3
"""Per-config figures of a whole-session run with prediction or Prediction++, in absolute numbers.

    python summarize.py [RUN_FOLDER ...] [--json OUT]

The figures and their definitions are those of results/20261202T224155Z-index-files-h1/summarize.py (its functions
are used as they are, so two runs are always summarized the same way). With no folder given, this one. Several
folders are pooled: a config's cells from every folder, and a turn that failed in any cell of any of them is left
out of all, so every config of the pooled table is measured on the same turns.

Added here, per config, what the prediction requests did (the speculator's guesses, or the rehearsed replies):

    runs/turn      prediction requests sent per turn, and how many of them finished
    tokens         mean tokens a finished one generated
    ms/turn        time spent in them per turn
    calls ahead    tool calls run ahead per turn
    cache          tool-cache hits over lookups of the real turns
    opens same     turns whose rehearsed opening reply made the same tool calls as the real one, over the turns that
                   had a finished rehearsal (rehearsals only)
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261202T224155Z-index-files-h1"))
from summarize import HEAD, figures, line, load  # noqa: E402


def mean(xs: list) -> float:
    return statistics.mean(xs) if xs else float("nan")


def prediction(turns: list[dict], details: dict) -> dict:
    """What the prediction requests of a group of turns did; ``details`` maps a turn's key to its speculation.jsonl
    record (the per-run facts live there, the record in turns.jsonl holds only counts)."""
    runs = finished = ahead = hits = lookups = 0
    ms, tokens = 0.0, []
    same = had = 0
    for t in turns:
        spec = t["speculation"]
        runs += spec["speculator_runs"]
        ms += spec["speculator_ms"]
        hits += spec["cache_hits"]
        lookups += spec["cache_hits"] + spec["cache_misses"]
        d = details.get((t["config"], t["rep"], t["session"], t["turn"]))
        st = (d or {}).get("speculation") or {}
        done = [r for r in (st.get("speculator") or {}).get("runs") or [] if r.get("status") == "ok"]
        finished += len(done)
        tokens += [r["completion_tokens"] for r in done if isinstance(r.get("completion_tokens"), int)]
        calls = (st.get("tool_cache") or {}).get("prefetch_calls") or []
        ahead += len(calls)
        # -- a rehearsal: did its last finished run make the calls the real opening reply made? --------------
        last = (st.get("speculator") or {}).get("latest")
        if isinstance(last, dict) and isinstance(last.get("calls"), list):
            had += 1
            first = [c for c in (d.get("tool_calls") or []) if c.get("round_trip") == 0]
            real = [(c.get("tool"), json.dumps(c.get("args"), sort_keys=True)) for c in first]
            guess = [(c.get("name"), json.dumps(c.get("args"), sort_keys=True)) for c in last["calls"]]
            # a rehearsal keeps only read tools: compare on those
            real = [c for c in real if c[0] in ("read", "grep", "glob", "ls")]
            same += int(bool(real) and real == guess)
    n = len(turns) or 1
    return {"runs_turn": runs / n, "finished_turn": finished / n, "tokens": mean(tokens), "ms_turn": ms / n,
            "ahead_turn": ahead / n, "hits": hits, "lookups": lookups, "same": same, "had": had}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="*", help="run folders (default: this one)")
    ap.add_argument("--json", help="also write the figures here")
    args = ap.parse_args()
    folders = [Path(f).resolve() for f in args.folders] or [HERE]
    every, details, left = [], {}, []
    key = lambda t: (t["session"], t["turn"])
    for folder in folders:
        turns = load(folder / "turns.jsonl")
        if not turns:
            print(f"{folder.name}: no turns.jsonl")
            return 1
        failed = sorted({key(t) for t in turns if t.get("ttft_ms") is None or t.get("wall_ms") is None
                         or not t.get("requests")})
        every += turns
        left += [(folder.name, s, n) for s, n in failed]
        for d in load(folder / "speculation.jsonl"):
            details[(d["config"], d["rep"], d["session"], d["turn"])] = d
        print(f"{folder.name}: {len(turns)} turns; failed somewhere in it: "
              f"{', '.join(f'{s} turn {n}' for s, n in failed) or 'none'}")
    # one set of turns for every config: whatever failed in any cell of any folder is out of all of them
    out_of_all = {(s, n) for _, s, n in left}
    kept = [t for t in every if key(t) not in out_of_all]
    left = [f"{name}: {s} turn {n}" for name, s, n in left]
    print(f"left out of every config: {len(out_of_all)} turn(s); {len(kept)} of {len(every)} turns kept")
    configs = list(dict.fromkeys(t["config"] for t in kept))
    reps = sorted({t["rep"] for t in kept})
    out = {"left_out": left, "configs": {}, "prediction": {}}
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

    print(f"\n{'config':<10} {'runs/turn':>9} {'finished':>8} {'tokens':>7} {'ms/turn':>8} {'calls ahead':>11} "
          f"{'cache':>9} {'opens same':>10}")
    for c in configs:
        mine = [t for t in kept if t["config"] == c]
        p = out["prediction"][c] = prediction(mine, details)
        print(f"{c:<10} {p['runs_turn']:>9.2f} {p['finished_turn']:>8.2f} {p['tokens']:>7.0f} {p['ms_turn']:>8.0f} "
              f"{p['ahead_turn']:>11.2f} {p['hits']:>4}/{p['lookups']:<4} "
              + (f"{p['same']:>5}/{p['had']:<4}" if p["had"] else f"{'':>10}"))

    # the opening reply by whether a finished prediction came before it, per config
    print(f"\nthe opening reply of a turn, by whether a finished prediction request came before it")
    print(f"{'config':<10} {'with':>5} {'tok/s':>7} {'hit':>6} {'ttft50':>7}   {'without':>7} {'tok/s':>7} {'hit':>6} "
          f"{'ttft50':>7}")
    for c in configs:
        mine = [t for t in kept if t["config"] == c]
        groups = {True: [], False: []}
        for t in mine:
            d = details.get((t["config"], t["rep"], t["session"], t["turn"])) or {}
            runs = ((d.get("speculation") or {}).get("speculator") or {}).get("runs") or []
            groups[any(r.get("status") == "ok" for r in runs)].append(t)
        cells = []
        for flag in (True, False):
            f = figures(groups[flag]) if groups[flag] else None
            cells.append(f"{len(groups[flag]):>5} " + (f"{f['first_tok_s']:>7.1f} {f['first_hit']:>6.3f} {f['ttft50']:>7.0f}"
                                                        if f else f"{'':>22}"))
        print(f"{c:<10} {cells[0]}   {cells[1]:>30}")
        out["prediction"][c]["with"] = figures(groups[True]) if groups[True] else None
        out["prediction"][c]["without"] = figures(groups[False]) if groups[False] else None
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
