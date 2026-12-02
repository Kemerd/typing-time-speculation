#!/usr/bin/env python3
"""Tables of this folder's runs: python summarize.py

readplace*.json: per workspace, the median read time with nothing placed, with the folder's entry placed and with
the file's own entry placed. workplace.json: per mode and kind of text, the medians of the decode's VRAM hit rate,
tokens per second, read time and draft acceptance, and the mean change of each request against the same request of
the base run of the same repetition.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIND = {"cpp": "code", "rust": "code", "pyml": "code", "book": "text", "prose": "text"}


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else float("nan")


def reads(name: str) -> None:
    path = HERE / name
    if not path.is_file():
        return
    data = json.loads(path.read_text())
    print(f"{name} (top {data['args']['top']} per layer): second read of each pair, median ms")
    print(f"{'workspace':10s} {'files':>5s} {'tokens':>7s} {'routed':>7s} {'base':>6s} {'folder':>7s} {'own':>6s} "
          f"{'own vs base':>11s} {'moved':>6s} {'place ms':>8s}")
    routed = {(r["ws"], r["file"]): r["routed"] for r in data["record"]}
    for ws in sorted({r["ws"] for r in data["rows"]}):
        rows = [r for r in data["rows"] if r["ws"] == ws]
        base = [r["base"][1]["prompt_ms"] for r in rows]
        own = [r["own"][1]["prompt_ms"] for r in rows]
        sib = [r["sibling"][1]["prompt_ms"] for r in rows if "sibling" in r]
        change = med([100.0 * (o - b) / b for b, o in zip(base, own)])
        print(f"{ws:10s} {len({r['file'] for r in rows}):5d} {med([r['base'][1]['prompt'] for r in rows]):7.0f} "
              f"{med([routed[(r['ws'], r['file'])] for r in rows]):7.0f} {med(base):6.0f} {med(sib):7.0f} "
              f"{med(own):6.0f} {change:10.1f}% {med([r['place_own']['moved'] for r in rows]):6.0f} "
              f"{med([r['place_own']['ms'] for r in rows]):8.0f}")
    print()


def decodes(name: str, more: str = "") -> None:
    path = HERE / name
    if not path.is_file():
        return
    runs = [r for r in json.loads(path.read_text())["runs"] if r["mode"] != "record"]
    if more and (HERE / more).is_file():   # modes added later with --reuse, against the same base runs
        runs += json.loads((HERE / more).read_text())["runs"]
    base = {(r["rep"], r["ws"], r["file"]): r for r in runs if r["mode"] == "base"}
    print(f"{name}: request B per file, medians; changes are means of per-request differences against base")
    print(f"{'mode':8s} {'kind':5s} {'n':>3s} {'hit':>6s} {'d hit':>7s} {'tok/s64':>8s} {'d %':>6s} {'tok/s':>6s} "
          f"{'d %':>6s} {'read ms':>8s} {'accept':>7s} {'moved':>6s} {'place ms':>8s}")
    named = ("base", "project", "folder", "work", "read", "task", "kind", "own")
    for mode in named + tuple(sorted({r["mode"] for r in runs} - set(named))):
        for kind in ("code", "text"):
            rows = [r for r in runs if r["mode"] == mode and KIND[r["ws"]] == kind]
            if not rows:
                continue
            pairs = [(r, base[(r["rep"], r["ws"], r["file"])]) for r in rows if (r["rep"], r["ws"], r["file"]) in base]
            d_hit = statistics.mean([r["hit"] - b["hit"] for r, b in pairs]) if pairs else float("nan")
            d64 = statistics.mean([100.0 * (r["tok_s_64"] - b["tok_s_64"]) / b["tok_s_64"] for r, b in pairs])
            dall = statistics.mean([100.0 * (r["tok_s"] - b["tok_s"]) / b["tok_s"] for r, b in pairs])
            acc = sum(r["drafts_accepted"] for r in rows) / max(1, sum(r["drafts_offered"] for r in rows))
            moved = med([r["place"]["moved"] for r in rows if "place" in r])
            pms = med([r["place"]["ms"] for r in rows if "place" in r])
            print(f"{mode:8s} {kind:5s} {len(rows):3d} {med([r['hit'] for r in rows]):6.3f} {d_hit:+7.3f} "
                  f"{med([r['tok_s_64'] for r in rows]):8.1f} {d64:+6.1f} {med([r['tok_s'] for r in rows]):6.1f} "
                  f"{dall:+6.1f} {med([r['prompt_ms'] for r in rows]):8.0f} {acc:7.3f} {moved:6.0f} {pms:8.0f}")
    print()


def main() -> int:
    reads("readplace.json")
    reads("readplace-top192.json")
    decodes("workplace.json", "workplace-task.json")
    # the same with two different edits of each file as requests A and B
    decodes("editplace.json")
    # every entry again with the whole card asked for, and the request's own entry at smaller sizes beside it
    for name in ("workplace-top192.json", "editplace-top192.json"):
        decodes(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
