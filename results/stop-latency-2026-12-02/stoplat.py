#!/usr/bin/env python3
"""How long the engine takes to let go of a request it is told to stop while it reads a prompt.

    python stoplat.py --out before.json [--engine PATH\\basalt.exe] [--reps 3]

The case is the one the benchmark's prediction config hits when Enter comes just after a predictor run starts:

    1. a read (GENT 0) of the conversation so far: a system prompt and a draft, about 3,600 tokens
    2. the "predictor": the same text and E more tokens, then a generation; STOP is sent D ms after it
    3. the "real" request: the conversation and a short ending, sent the moment the predictor's DONE arrives

Measured per (E, D): STOP to DONE (the stop latency), the real request's time to its first token, and their sum,
which is what the user waits. `control` rows run step 3 right after step 1 with no predictor between them. Every
request is greedy with a fixed seed, thinking off, on the H1 flags (engine_io.FLAGS), one card.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

from engine_io import ENGINE, WORKSPACES, Engine, say, vram_used_gib, wait_gpu_free

HERE = Path(__file__).resolve().parent
TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
EXTRA_TOKENS = (250, 500, 1000, 2000, 4000, 8000)
CHARS_PER_TOKEN = 3.6   # a rough cut; the DONE line gives the real count


def corpus() -> str:
    """Fixture text to cut prompts from: every workspace's markdown and source, in a fixed order."""
    parts = []
    for ws in sorted(p.name for p in WORKSPACES.iterdir() if p.is_dir()):
        for f in sorted((WORKSPACES / ws / "tree").rglob("*")):
            if f.is_file() and f.suffix in (".md", ".cpp", ".hpp", ".rs", ".py") and f.stat().st_size < 12000:
                parts.append(f"## {ws}/{f.name}\n" + f.read_text(encoding="utf-8", errors="replace"))
    return "\n\n".join(parts)


def stopped_run(eng: Engine, text: str, max_new: int, delay_s: float) -> dict:
    """One GENT with a STOP sent `delay_s` after it; the times of the STOP and of DONE."""
    mark = {}

    def stop() -> None:
        mark["t_stop"] = eng.send("STOP")

    body = text.encode("utf-8")
    t0 = eng.send(f"GENT {max_new} temperature=0 seed=1 {len(body)}", body)
    timer = threading.Timer(delay_s, stop)
    timer.start()
    try:
        r = eng.collect(t0)
    finally:
        timer.cancel()
    t_done = time.perf_counter()
    r["t_done"] = t_done
    # a STOP that the timer did not send in time means the request ended by itself first
    r["stop_ms"] = (t_done - mark["t_stop"]) * 1000.0 if "t_stop" in mark else None
    r["stop_at_ms"] = (mark["t_stop"] - t0) * 1000.0 if "t_stop" in mark else None
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", default=ENGINE)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--delays", default="40,300", help="ms after the predictor is sent that STOP follows")
    args = ap.parse_args()
    delays = [int(x) for x in args.delays.split(",") if x.strip()]
    if not Path(args.engine).is_file():
        say(f"no engine at {args.engine}")
        return 2

    text = corpus()
    sys_chars = int(3500 * CHARS_PER_TOKEN)
    head = f"<|im_start|>system\nYou are a coding assistant. Project notes follow.\n\n{text[:sys_chars]}<|im_end|>\n" \
           f"<|im_start|>user\n"
    rest = text[sys_chars:]
    draft = "Look at the watcher and tell me why the debounce test is flaky"

    wait_gpu_free()
    name = Path(args.out).stem
    eng = Engine(None, HERE / f"{name}-engine.log", engine=args.engine)
    say(f"loaded {args.engine} in {eng.load_s:.0f} s, VRAM {vram_used_gib():.1f} GiB")
    out = {"args": vars(args), "info": eng.info, "rows": [], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        seq = 0

        def conversation() -> str:
            # a fresh draft each time, so step 1 always reads a few new tokens and step 3 is never a pure replay
            nonlocal seq
            seq += 1
            return head + f"{draft} (attempt {seq})"

        def real(conv: str) -> dict:
            r = eng.gent(conv + ", please." + TAIL, 16)
            return {"ttft_ms": r["t"][0] * 1000.0 if r["t"] else None, "prompt": r["prompt"], "reused": r["reused"],
                    "read": r["read"], "prompt_ms": r["prompt_ms"], "finish": r["finish"]}

        # warm-up: the first requests after a load are slower
        for _ in range(2):
            conv = conversation()
            eng.gent(conv, 0)
            real(conv)

        for rep in range(1, args.reps + 1):
            # -- control: the real request right after the read, nothing in the way ------------
            conv = conversation()
            eng.gent(conv, 0)
            c = real(conv)
            out["rows"].append({"rep": rep, "kind": "control", **c})
            say(f"[{rep}] control: first token {c['ttft_ms']:.0f} ms (read {c['read']}, reused {c['reused']})")
            for extra in EXTRA_TOKENS:
                for d in delays:
                    conv = conversation()
                    read = eng.gent(conv, 0)
                    more = rest[: int(extra * CHARS_PER_TOKEN)]
                    t_enter = time.perf_counter()
                    p = stopped_run(eng, conv + "\n\nContext:\n" + more + TAIL, 128, d / 1000.0)
                    r = real(conv)
                    row = {"rep": rep, "kind": "stopped", "extra_target": extra, "delay_ms": d,
                           "read_prompt": read["prompt"], "pred_prompt": p["prompt"], "pred_reused": p["reused"],
                           "pred_read": p["read"], "pred_generated": p["generated"], "pred_finish": p["finish"],
                           "pred_prompt_ms": p["prompt_ms"], "stop_at_ms": p["stop_at_ms"], "stop_ms": p["stop_ms"],
                           "real": r,
                           # what the user waits: from the STOP to the real request's first token
                           "enter_ms": (p["stop_ms"] + r["ttft_ms"]) if p["stop_ms"] is not None and r["ttft_ms"]
                           else None}
                    out["rows"].append(row)
                    fresh = p["prompt"] - p["reused"]
                    say(f"[{rep}] +{fresh} tokens, STOP at {d} ms: finish {p['finish']}, read {p['read']}, "
                        f"stop {row['stop_ms'] if row['stop_ms'] is None else round(row['stop_ms'])} ms, then first "
                        f"token {r['ttft_ms']:.0f} ms (reused {r['reused']} of {r['prompt']})")
            Path(args.out).write_text(json.dumps(out, indent=1))
    finally:
        eng.stop()
    out["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
    Path(args.out).write_text(json.dumps(out, indent=1))
    say(f"stopped, VRAM {vram_used_gib():.1f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
