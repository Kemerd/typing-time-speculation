#!/usr/bin/env python3
"""(a) The ceiling: a request run after PLACE of its own recorded routing vector, against the same request without.

    python ceiling.py --out ceiling.json [--reps 2] [--max-new 256] [--top 32]

Alternates the cpp and book workspaces (c1 b1 c2 b2 c3 b3 c4 b4 c5: four switches each way), one file per request,
greedy, seed 1, thinking off. Each rep runs `base` on a fresh engine (route=NAME records each request's vector), then
`place` on another fresh engine: before each request its want is the base run's vector of the same request (prompt and
decode summed) and PLACE moves it in. The index directory of each engine starts empty. Raw records go to --out.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from engine_io import Engine, file_prompt, first_n_tok_s, hit_rate, read_route, say, vram_used_gib, wait_gpu_free, \
    whole_tok_s, write_want

HERE = Path(__file__).resolve().parent
CPP = ["src/watcher.cpp", "src/glob.cpp", "src/debouncer.cpp", "src/platform/win32_backend.cpp", "src/event.cpp"]
BOOK = ["chapters/ch01.md", "chapters/ch03.md", "chapters/ch05.md", "chapters/ch07.md"]
ASK = {"cpp": "Explain what this file does, then suggest three concrete improvements, each with a short code sketch.",
       "book": "Continue this chapter with the next scene, about four paragraphs, in the same voice and tense."}


def sequence() -> list[tuple[str, str, str]]:
    seq = []
    for i in range(len(CPP)):
        seq.append((f"c{i + 1}", "cpp", CPP[i]))
        if i < len(BOOK):
            seq.append((f"b{i + 1}", "book", BOOK[i]))
    return seq


def run(mode: str, rep: int, args, oracle: dict | None) -> list[dict]:
    index = HERE / "work" / f"ceiling-{mode}-{rep}"
    shutil.rmtree(index, ignore_errors=True)
    wait_gpu_free()
    eng = Engine(index, HERE / f"ceiling-{mode}-{rep}-engine.log")
    say(f"[{mode} {rep}] loaded in {eng.load_s:.0f} s, VRAM {vram_used_gib():.1f} GiB")
    rows = []
    try:
        for name, ws, rel in sequence():
            rec = {"mode": mode, "rep": rep, "name": name, "ws": ws, "file": rel}
            if oracle is not None:
                o = oracle[name]
                counts = {}
                for part in o["parts"]:
                    for i, c in part["count"].items():
                        counts[i] = counts.get(i, 0.0) + c
                write_want(index / f"{name}.want", o["layers"], o["experts"], counts)
                rec["place"] = eng.place(name, f"top={args.top}")
            r = eng.gent(file_prompt(ws, rel, ASK[ws]), args.max_new, f"route={name}")
            rec.update({k: v for k, v in r.items() if k not in ("t",)})
            rec["t_first"] = r["t"][0] if r["t"] else None
            rec["hit"] = hit_rate(r)
            rec["tok_s_64"] = first_n_tok_s(r, 64)
            rec["tok_s"] = whole_tok_s(r)
            rec["route"] = str(index / f"{name}.route")
            rows.append(rec)
            say(f"[{mode} {rep}] {name} {ws}/{rel}: prompt {r['prompt']} gen {r['generated']} hit {rec['hit']:.3f} "
                f"tok/s64 {rec['tok_s_64'] or float('nan'):.1f} tok/s {rec['tok_s']:.1f}"
                + (f" | PLACE moved {rec['place']['moved']} kept {rec['place']['kept']}/{rec['place']['wanted']} "
                   f"{rec['place']['ms']:.0f} ms" if "place" in rec else ""))
    finally:
        eng.stop()
    say(f"[{mode} {rep}] stopped, VRAM {vram_used_gib():.1f} GiB")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--top", type=int, default=32)
    args = ap.parse_args()
    out = {"args": vars(args), "sequence": sequence(), "runs": [], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    oracle = None
    for rep in range(1, args.reps + 1):
        base = run("base", rep, args, None)
        out["runs"] += base
        if oracle is None:   # every place run uses the first base run's vectors: one fixed oracle
            oracle = {r["name"]: read_route(Path(r["route"])) for r in base}
        out["runs"] += run("place", rep, args, oracle)
        Path(args.out).write_text(json.dumps(out, indent=1))
    out["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
    Path(args.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
