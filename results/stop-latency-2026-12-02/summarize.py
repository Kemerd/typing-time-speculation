#!/usr/bin/env python3
"""Tables of the stop-latency runs in this folder: python summarize.py

Engine runs (stoplat.py): per build and prompt size, the median STOP-to-DONE time, the next request's first
token, and their sum (what the user waits after Enter), in ms. Server runs (httpstop.py): hang-up to the real
request's first token.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = (("before.json", "upstream stop (chunk end)"), ("layer-stop.json", "stop at the next layer"),
          ("kept-loan.json", "+ loan kept, filled by the next request"),
          ("background-return.json", "+ loan filled beside the reply"),
          ("gpu-flag.json", "+ stop seen inside a layer, kernel flag"))
SERVER = (("http-upstream.json", "upstream server and engine"),
          ("http-engine-fast-server-poll.json", "engine changes, server still polling"),
          ("http-after.json", "engine and server changes"))


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else float("nan")


def main() -> int:
    print("engine (STOP on the pipe): median ms over the repetitions and both STOP delays")
    print(f"{'build':42s} {'fresh tokens':>12s} {'stop':>7s} {'next first':>10s} {'sum':>7s} {'max sum':>8s}")
    for name, label in ENGINE:
        path = HERE / name
        if not path.is_file():
            continue
        rows = [r for r in json.loads(path.read_text())["rows"] if r["kind"] == "stopped"]
        ctl = [r["ttft_ms"] for r in json.loads(path.read_text())["rows"] if r["kind"] == "control"]
        print(f"{label:42s} {'control':>12s} {'':>7s} {med(ctl):10.0f}")
        for extra in sorted({r["extra_target"] for r in rows}):
            sel = [r for r in rows if r["extra_target"] == extra and r["stop_ms"] is not None]
            fresh = med([r["pred_prompt"] - r["pred_reused"] for r in sel])
            sums = [r["enter_ms"] for r in sel if r["enter_ms"] is not None]
            print(f"{label:42s} {fresh:12.0f} {med([r['stop_ms'] for r in sel]):7.0f} "
                  f"{med([r['real']['ttft_ms'] for r in sel]):10.0f} {med(sums):7.0f} {max(sums):8.0f}")
    print()
    print("server (the client hangs up, then sends the real request): ms from the hang-up to its first token")
    print(f"{'build':42s} {'extra tokens':>12s} {'at 40 ms':>9s} {'at 300 ms':>10s}")
    for name, label in SERVER:
        path = HERE / name
        if not path.is_file():
            continue
        data = json.loads(path.read_text())["rows"]
        print(f"{label:42s} {'control':>12s} {med([r['first_ms'] for r in data if r['kind'] == 'control']):9.0f}")
        rows = [r for r in data if r["kind"] == "stopped"]
        for extra in sorted({r["extra_target"] for r in rows}):
            cell = lambda d: med([r["enter_ms"] for r in rows if r["extra_target"] == extra and r["delay_ms"] == d])
            print(f"{label:42s} {extra:12d} {cell(40):9.0f} {cell(300):10.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
