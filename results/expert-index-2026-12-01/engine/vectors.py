#!/usr/bin/env python3
"""(b)/(c) Collect routing vectors: a read vector (GENT 0 keep=0, as an indexer would read a file) and a generation's
decode vector for 8 files of each of the 7 workspaces.

    python vectors.py --out vectors.json [--files 8] [--max-new 200]

Files: per workspace, round-robin over its folders, the largest first, skipping files under 300 bytes. One fresh engine,
an empty index; the route files stay in work/vectors for analyze.py.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

from engine_io import WORKSPACES, Engine, chat, file_prompt, say, vram_used_gib, wait_gpu_free

HERE = Path(__file__).resolve().parent
ASK = "Explain what this file is for and suggest one concrete improvement."


def pick(ws: str, n: int) -> list[str]:
    root = WORKSPACES / ws / "tree"
    by_dir = defaultdict(list)
    for f in root.rglob("*"):
        if f.is_file() and f.stat().st_size >= 300:
            rel = f.relative_to(root).as_posix()
            by_dir[rel.rsplit("/", 1)[0] if "/" in rel else "."].append((f.stat().st_size, rel))
    for d in by_dir:
        by_dir[d].sort(key=lambda x: (-x[0], x[1]))
    out, dirs = [], sorted(by_dir)
    while len(out) < n and any(by_dir[d] for d in dirs):
        for d in dirs:
            if by_dir[d] and len(out) < n:
                out.append(by_dir[d].pop(0)[1])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=200)
    args = ap.parse_args()
    index = HERE / "work" / "vectors"
    shutil.rmtree(index, ignore_errors=True)
    wait_gpu_free()
    eng = Engine(index, HERE / "vectors-engine.log")
    out = {"args": vars(args), "info": eng.info, "load_s": eng.load_s, "files": [],
           "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    say(f"loaded in {eng.load_s:.0f} s, VRAM {vram_used_gib():.1f} GiB")
    try:
        for ws in sorted(p.name for p in WORKSPACES.iterdir() if p.is_dir()):
            for i, rel in enumerate(pick(ws, args.files)):
                key = f"{ws}__{i}"
                text = (WORKSPACES / ws / "tree" / rel).read_text(encoding="utf-8", errors="replace")
                read = eng.gent(chat(f"This is `{rel}` from my project:\n\n```\n{text}\n```"), 0,
                                f"route={key}_r keep=0")
                gen = eng.gent(file_prompt(ws, rel, ASK), args.max_new, f"route={key}_g")
                rec = {"key": key, "ws": ws, "file": rel, "folder": rel.rsplit("/", 1)[0] if "/" in rel else ".",
                       "read_prompt": read["prompt"], "read_tokens": read["read"], "read_ms": read["prompt_ms"],
                       "gen_prompt": gen["prompt"], "generated": gen["generated"], "gen_reused": gen["reused"],
                       "hit": gen["hits"] / gen["lookups"] if gen["lookups"] else None}
                out["files"].append(rec)
                say(f"{key} {ws}/{rel}: read {read['read']} tok in {read['prompt_ms']:.0f} ms; gen {gen['generated']} "
                    f"tok (reused {gen['reused']})")
            Path(args.out).write_text(json.dumps(out, indent=1))
    finally:
        eng.stop()
    out["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
    say(f"stopped, VRAM {vram_used_gib():.1f} GiB")
    Path(args.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
