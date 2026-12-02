#!/usr/bin/env python3
"""Does placing a file's experts in VRAM before the engine reads that file make the read faster?

    python readplace.py --out readplace.json [--top 64] [--reps 2]

This is the best case for a per-file expert index on the read side. A read through the batched prompt path streams,
over PCIe, every expert its chunk routes to that is not in VRAM; an expert that is in VRAM is read in place.

Pass 1 (record): every file is read once as a throwaway request (`keep=0`) with `route=NAME`, which writes the
read's routing vector. Pass 2 (measure), per file and repetition:

    base    two more throwaway reads, placement as it happens to be
    folder  PLACE the summed vectors of the other files of the same folder, then two reads
            (what a folder entry would give a file the index has never seen)
    own     PLACE the file's own recorded vector, then two reads (the ceiling for a per-file entry)

Each read's time is the engine's own prompt time (DONE line). The second read of each pair is the one reported: the
first also pays whatever the placement left in flight. PLACE's own reply gives how many of the wanted experts were
already in VRAM (`kept`) and how many it moved, which is the transfer the read no longer does.

One engine, one card, adaptive tier on, no saved profile. Reads leave no conversation, so every read starts at
token 0. Files alternate between workspaces so that each one's base is taken after other files' placements.
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stop-latency-2026-12-02"))
from engine_io import ENGINE, WORKSPACES, Engine, say, vram_used_gib, wait_gpu_free  # noqa: E402

sys.path.insert(0, r"L:\models\basalt-speculative")
from serve.engine.process import read_route, write_want  # noqa: E402

# (workspace, folder, files of that folder): three folders of code, two of prose
FOLDERS = (
    ("cpp", "src/platform", ["inotify_backend.cpp", "win32_backend.cpp", "kqueue_backend.cpp"]),
    ("rust", "crates/quillkv-core/src", ["db.rs", "version.rs", "block.rs", "compaction.rs"]),
    ("pyml", "sparselab/models", ["sae.py", "transformer.py"]),
    ("book", "chapters", ["ch01.md", "ch03.md", "ch04.md", "ch06.md"]),
    ("prose", "essays", ["the-last-repair-bench.md", "seed-libraries.md", "the-quiet-hour.md", "why-we-queue.md"]),
)
SYSTEM = "You are a coding and writing assistant working in the user's project."


def read_text(ws: str, folder: str, name: str) -> str:
    return (WORKSPACES / ws / "tree" / folder / name).read_text(encoding="utf-8", errors="replace")


def prompt(ws: str, folder: str, name: str) -> str:
    """The conversation up to the end of a tool result that holds the file: what a read of it puts in the slot."""
    body = read_text(ws, folder, name)
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\nHere is `{folder}/{name}`:\n\n```\n{body}\n```\n")


def key(ws: str, name: str) -> str:
    return f"{ws}-{name}".replace(".", "-").replace("_", "-")


def order() -> list[tuple[str, str, str]]:
    """Every file once, one folder after another in turn, so neighbours in the order are from different folders."""
    out, i = [], 0
    while True:
        row = [(ws, folder, files[i]) for ws, folder, files in FOLDERS if i < len(files)]
        if not row:
            return out
        out += row
        i += 1


def prompt_counts(route: dict) -> dict:
    """The prompt part of a recorded vector (its first part): expert index -> rows."""
    parts = route.get("parts") or []
    return dict(parts[0]["count"]) if parts else {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=64, help="experts per layer a PLACE asks for")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--engine", default=ENGINE)
    args = ap.parse_args()
    index = HERE / "work" / Path(args.out).stem
    shutil.rmtree(index, ignore_errors=True)
    wait_gpu_free()
    eng = Engine(index, HERE / f"{Path(args.out).stem}-engine.log", engine=args.engine)
    say(f"loaded in {eng.load_s:.0f} s, VRAM {vram_used_gib():.1f} GiB")
    out = {"args": vars(args), "info": eng.info, "record": [], "rows": [], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    files = order()

    def read(ws: str, folder: str, name: str, keys: str = "") -> dict:
        r = eng.gent(prompt(ws, folder, name), 0, ("keep=0 " + keys).strip())
        return {"prompt": r["prompt"], "reused": r["reused"], "read": r["read"], "prompt_ms": r["prompt_ms"],
                "finish": r["finish"]}

    try:
        # ---- pass 1: each file's read vector ------------------------------------------------------
        routes = {}
        for ws, folder, name in files:
            k = key(ws, name)
            r = read(ws, folder, name, f"route={k}")
            routes[k] = read_route(index / f"{k}.route")
            out["record"].append({"ws": ws, "folder": folder, "file": name, **r,
                                  "routed": len(prompt_counts(routes[k]))})
            say(f"record {ws}/{folder}/{name}: {r['prompt']} tokens in {r['prompt_ms']:.0f} ms, routed to "
                f"{out['record'][-1]['routed']} experts")
        # ---- pass 2: base, folder entry, own entry ------------------------------------------------
        for rep in range(1, args.reps + 1):
            for ws, folder, name in files:
                k = key(ws, name)
                own = routes[k]
                row = {"rep": rep, "ws": ws, "dir": folder, "file": name}
                row["base"] = [read(ws, folder, name) for _ in range(2)]
                # the folder's entry without this file: the other files' prompt vectors, summed
                others = {}
                for ws2, folder2, name2 in files:
                    if (ws2, folder2) == (ws, folder) and name2 != name:
                        for i, c in prompt_counts(routes[key(ws2, name2)]).items():
                            others[i] = others.get(i, 0.0) + c
                if others:
                    write_want(index / f"{k}-folder.want", own["layers"], own["experts"], others)
                    row["place_folder"] = eng.place(f"{k}-folder", f"top={args.top}")
                    row["sibling"] = [read(ws, folder, name) for _ in range(2)]
                write_want(index / f"{k}-own.want", own["layers"], own["experts"], prompt_counts(own))
                row["place_own"] = eng.place(f"{k}-own", f"top={args.top}")
                row["own"] = [read(ws, folder, name) for _ in range(2)]
                out["rows"].append(row)
                b, o = row["base"][1]["prompt_ms"], row["own"][1]["prompt_ms"]
                f = row["sibling"][1]["prompt_ms"] if "sibling" in row else float("nan")
                po = row["place_own"]
                say(f"[{rep}] {ws}/{name}: {row['base'][1]['prompt']} tokens; base {b:.0f} ms, folder {f:.0f} ms, "
                    f"own {o:.0f} ms ({100.0 * (o - b) / b:+.0f}%); own PLACE wanted {po['wanted']} kept "
                    f"{po['kept']} moved {po['moved']} in {po['ms']:.0f} ms")
            Path(args.out).write_text(json.dumps(out, indent=1))
    finally:
        eng.stop()
    out["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
    Path(args.out).write_text(json.dumps(out, indent=1))
    base = [r["base"][1]["prompt_ms"] for r in out["rows"]]
    own = [r["own"][1]["prompt_ms"] for r in out["rows"]]
    fold = [(r["base"][1]["prompt_ms"], r["sibling"][1]["prompt_ms"]) for r in out["rows"] if "sibling" in r]
    say(f"median read: base {statistics.median(base):.0f} ms, own entry placed {statistics.median(own):.0f} ms; "
        f"median change own {100.0 * statistics.median([(o - b) / b for b, o in zip(base, own)]):+.1f}%, folder "
        f"{100.0 * statistics.median([(f - b) / b for b, f in fold]):+.1f}%")
    say(f"stopped, VRAM {vram_used_gib():.1f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
