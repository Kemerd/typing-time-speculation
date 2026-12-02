#!/usr/bin/env python3
"""(e) The cost of a placement: time and bytes by the number of experts moved, and the time to the first token of a
request that arrives while a placement runs, against the same request with no placement running.

    python cost.py --out cost.json [--reps 3]

One fresh engine (empty index). Two vectors are recorded first: a cpp request and a book request (route=). Then:
  * for each cap N, PLACE book top=64 max=N, then PLACE cpp top=64 (moving the tier back), `reps` times: each PLACE
    line's moved, bytes and ms;
  * TTFT: a short fixed request R (max_new 1) after a completed PLACE book top=128 (`idle`), and R sent 10 ms after a
    PLACE cpp top=128 (`mid`), which is then completed, `reps` x 2 each.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from engine_io import Engine, chat, file_prompt, say, vram_used_gib, wait_gpu_free

HERE = Path(__file__).resolve().parent
CAPS = [8, 24, 48, 96, 192, 384, 768, 1536]
TTFT_TOP = 128   # the TTFT trials' wants: wide enough that each placement has several steps of work
R = chat("In one sentence: what is a file watcher's debouncer for?")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    index = HERE / "work" / "cost"
    shutil.rmtree(index, ignore_errors=True)
    wait_gpu_free()
    eng = Engine(index, HERE / "cost-engine.log")
    out = {"load_s": eng.load_s, "info": eng.info, "place": [], "ttft": [], "warm": []}
    say(f"loaded in {eng.load_s:.0f} s, VRAM {vram_used_gib():.1f} GiB")
    try:
        for name, ws, rel, ask in (("cpp", "cpp", "src/watcher.cpp", "Explain what this file does."),
                                   ("book", "book", "chapters/ch01.md", "Continue this chapter with the next scene.")):
            r = eng.gent(file_prompt(ws, rel, ask), 128, f"route={name}")
            out["warm"].append({"name": name, "generated": r["generated"], "prompt": r["prompt"]})
            (index / f"{name}.want").write_bytes((index / f"{name}.route").read_bytes())   # a route is a valid want
        for cap in CAPS:
            for rep in range(args.reps):
                a = eng.place("book", f"top=64 max={cap}")
                b = eng.place("cpp", "top=64")
                out["place"].append({"cap": cap, "rep": rep, "there": a, "back": b})
                say(f"cap {cap}: moved {a['moved']} in {a['ms']:.1f} ms ({a['bytes'] / 1e6:.0f} MB, {a['steps']} steps)"
                    f"; back {b['moved']} in {b['ms']:.1f} ms")
        eng.gent(R, 1)   # R's own conversation, read once
        body = R.encode("utf-8")
        line = f"GENT 1 temperature=0 seed=1 {len(body)}"
        for rep in range(args.reps * 2):
            # idle: book's placement completes (moving the tier off cpp's), then R
            p = eng.place("book", f"top={TTFT_TOP}")
            r = eng.collect(eng.send(line, body))
            out["ttft"].append({"kind": "idle", "rep": rep, "place": p, "ttft_ms": r["t"][0] * 1000.0,
                                "reused": r["reused"], "prompt_ms": r["prompt_ms"]})
            # mid: R 10 ms behind a PLACE of cpp's vector, which has the same work to do every rep
            other = "cpp"
            eng.send(f"PLACE {other} top={TTFT_TOP}")
            time.sleep(0.010)
            t0 = eng.send(line, body)
            facts = None
            while facts is None:
                ln = eng.readline()
                if ln.startswith("ERR"):
                    raise RuntimeError(ln)
                if ln.startswith("PLACE "):
                    facts = {kv.partition("=")[0]: kv.partition("=")[2] for kv in ln.split()[2:]}
            r = eng.collect(t0)
            out["ttft"].append({"kind": "mid", "rep": rep, "place": facts, "ttft_ms": r["t"][0] * 1000.0,
                                "reused": r["reused"], "prompt_ms": r["prompt_ms"]})
            say(f"ttft rep {rep}: idle {out['ttft'][-2]['ttft_ms']:.1f} ms, mid {out['ttft'][-1]['ttft_ms']:.1f} ms "
                f"(placement stopped={facts['stopped']} after {facts['steps']} steps, {facts['moved']} moved)")
            eng.place(other, f"top={TTFT_TOP}")   # the rest of that placement, so the next trial starts alike
    finally:
        eng.stop()
    say(f"stopped, VRAM {vram_used_gib():.1f} GiB")
    Path(args.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
