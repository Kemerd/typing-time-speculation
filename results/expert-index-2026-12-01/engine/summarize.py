#!/usr/bin/env python3
"""Tables from cost.json and ceiling.json (raw records from cost.py and ceiling.py).

    python summarize.py [--cost cost.json] [--ceiling ceiling.json]
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def mean(xs):
    xs = [x for x in xs if x is not None and x == x]
    return st.mean(xs) if xs else float("nan")


def cost(path: Path) -> None:
    d = json.loads(path.read_text())
    print("## (e) placement cost: book top=64 capped at N, then cpp top=64 back")
    print("| cap | moved | steps | MB | ms | GB/s | back moved | back ms |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    by = defaultdict(list)
    for r in d["place"]:
        by[r["cap"]].append(r)
    for cap, rs in sorted(by.items()):
        a = [r["there"] for r in rs]
        b = [r["back"] for r in rs]
        mb = mean([x["bytes"] / 1e6 for x in a])
        ms = mean([x["ms"] for x in a])
        print(f"| {cap} | {mean([x['moved'] for x in a]):.0f} | {mean([x['steps'] for x in a]):.1f} | {mb:.0f} | "
              f"{ms:.1f} (min {min(x['ms'] for x in a):.1f}, max {max(x['ms'] for x in a):.1f}) | "
              f"{mb / ms if ms else float('nan'):.1f} | {mean([x['moved'] for x in b]):.0f} | {mean([x['ms'] for x in b]):.1f} |")
    print()
    print("## (e) time to first token of R (max_new 1)")
    print("| kind | n | TTFT ms mean | min | max | prompt_ms mean | placement steps before R | moved |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for kind in ("idle", "mid"):
        rs = [r for r in d["ttft"] if r["kind"] == kind]
        t = [r["ttft_ms"] for r in rs]
        steps = [int(r["place"]["steps"]) for r in rs]
        moved = [int(r["place"]["moved"]) for r in rs]
        print(f"| {kind} | {len(rs)} | {mean(t):.1f} | {min(t):.1f} | {max(t):.1f} | {mean([r['prompt_ms'] for r in rs]):.1f} | "
              f"{steps} | {moved} |")
    print()


def ceiling(path: Path) -> None:
    d = json.loads(path.read_text())
    runs = d["runs"]
    print("## (a) ceiling: each request after PLACE of its own recorded vector (top=%d) vs none" % d["args"]["top"])
    print("| mode | rep | n | hit | tok/s first 64 | tok/s whole | PLACE moved | PLACE ms |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for mode in ("base", "place"):
        for rep in sorted({r["rep"] for r in runs}):
            rs = [r for r in runs if r["mode"] == mode and r["rep"] == rep]
            if not rs:
                continue
            pl = [r["place"] for r in rs if "place" in r]
            print(f"| {mode} | {rep} | {len(rs)} | {mean([r['hit'] for r in rs]):.3f} | {mean([r['tok_s_64'] for r in rs]):.1f} | "
                  f"{mean([r['tok_s'] for r in rs]):.1f} | {mean([p['moved'] for p in pl]) if pl else '-'} | "
                  f"{mean([p['ms'] for p in pl]) if pl else '-'} |")
    print()
    print("| request | ws | base hit | place hit | base tok/s64 | place tok/s64 | base tok/s | place tok/s | text vs base (same rep) |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    key = {(r["mode"], r["rep"], r["name"]): r for r in runs}
    names = [s[0] for s in d["sequence"]]
    differs, base_differs, total = 0, 0, 0
    for name in names:
        reps = sorted({r["rep"] for r in runs if r["name"] == name})
        b = [key[("base", rep, name)] for rep in reps if ("base", rep, name) in key]
        p = [key[("place", rep, name)] for rep in reps if ("place", rep, name) in key]
        same = []
        for rep in reps:
            if ("base", rep, name) in key and ("place", rep, name) in key:
                total += 1
                eq = key[("base", rep, name)]["tokens"] == key[("place", rep, name)]["tokens"]
                differs += not eq
                same.append("same" if eq else "differs")
        if len(b) > 1:
            base_differs += b[0]["tokens"] != b[1]["tokens"]
        print(f"| {name} | {b[0]['ws']} | {mean([r['hit'] for r in b]):.3f} | {mean([r['hit'] for r in p]):.3f} | "
              f"{mean([r['tok_s_64'] for r in b]):.1f} | {mean([r['tok_s_64'] for r in p]):.1f} | "
              f"{mean([r['tok_s'] for r in b]):.1f} | {mean([r['tok_s'] for r in p]):.1f} | {', '.join(same)} |")
    print()
    print(f"text: place differs from base in {differs} of {total} request pairs; base rep 1 vs base rep 2 differs in "
          f"{base_differs} of {len(names)}")
    for ws in ("cpp", "book"):
        for mode in ("base", "place"):
            rs = [r for r in runs if r["mode"] == mode and r["ws"] == ws]
            print(f"{ws} {mode}: hit {mean([r['hit'] for r in rs]):.3f}, tok/s64 {mean([r['tok_s_64'] for r in rs]):.1f}, "
                  f"tok/s {mean([r['tok_s'] for r in rs]):.1f}, generated {mean([r['generated'] for r in rs]):.0f}")
    print()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost", default=str(HERE / "cost.json"))
    ap.add_argument("--ceiling", default=str(HERE / "ceiling.json"))
    a = ap.parse_args()
    if Path(a.cost).is_file():
        cost(Path(a.cost))
    if Path(a.ceiling).is_file():
        ceiling(Path(a.ceiling))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
