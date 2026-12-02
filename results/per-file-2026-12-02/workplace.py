#!/usr/bin/env python3
"""Which index entry, placed before a request on a file, helps that request's decode most?

    python workplace.py --out workplace.json [--reps 2] [--max-new 256] [--top 32]

The question behind a per-file expert index on the decode side. For each file there are two different requests: A
(asked first, the one the index learns from) and B (asked later, the one measured).

Record run, one engine: every file's request A with `route=NAME`, which writes the routing of its prompt and of its
decode. From these come the entries a later request could find in an index:

    project   the decode routing of request A on every other file of the same workspace, summed
              (what a per-project entry holds; the file's own request is left out)
    folder    the same over the other files of the same folder only
    work      the decode routing of request A on this file (a per-file work entry)
    read      the prompt routing of request A on this file (a per-file read entry)

Measured runs, one fresh engine per mode and repetition, each running request B on every file in the same order:

    base      nothing placed
    project / folder / work / read
              before each request, PLACE the entry (top N experts per layer), then the request
    own       PLACE request B's own decode routing, recorded by the base run of repetition 1 (the ceiling)
    task      PLACE the decode routing of request B on the other files of the same workspace, summed
              (an entry keyed by project and kind of request, the file's own request left out)
    kind      PLACE the decode routing of request B on the files of the other workspace of the same kind
              (code or prose): the same kind of request in a project the index has never seen

`--set edit` asks two different edits of the file instead (A an earlier edit, B the edit measured): the case of a
file that is edited again. `--tag` names the run's work folders and engine logs, so a second set does not write over
the first.

`--reuse` skips the record run and the base runs and takes their route files from an earlier run's work folder,
so later modes can be added to a finished run; its --out then holds only the new modes. `--routes TAG` names the
run those route files come from when this run has a tag of its own (a second pass with another --top, for
instance), and `--base-again` runs the base requests again in that pass, so its modes are set against a base of
the same sitting. `--extra own:64,own:128` adds modes at other sizes to every repetition; their rows are named
by mode and size (`own64`).

Per request: VRAM hit rate of the decode, tokens per second over the first 64 tokens and over the whole reply, the
prompt's read time, draft acceptance, and what the PLACE moved. Every engine starts with the stock placement and an
empty index directory, so each mode sees the same history apart from its own placements.

Placement changes which experts run on the GPU and so the rounding: the greedy text can differ between modes. The
hit rate does not depend on the text much; tokens per second does (through draft acceptance), so both are kept.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stop-latency-2026-12-02"))
from engine_io import ENGINE, Engine, file_prompt, first_n_tok_s, hit_rate, say, vram_used_gib, wait_gpu_free, \
    whole_tok_s  # noqa: E402

sys.path.insert(0, r"L:\models\basalt-speculative")
from serve.engine.process import read_route, write_want  # noqa: E402

# (workspace, folder, files): two folders of code and two of prose, three files each
FOLDERS = (
    ("cpp", "src/platform", ["inotify_backend.cpp", "win32_backend.cpp", "kqueue_backend.cpp"]),
    ("rust", "crates/quillkv-core/src", ["version.rs", "block.rs", "compaction.rs"]),
    ("book", "chapters", ["ch01.md", "ch03.md", "ch04.md"]),
    ("prose", "essays", ["the-last-repair-bench.md", "seed-libraries.md", "the-quiet-hour.md"]),
)
CODE_A = "Explain what this file does, then suggest three concrete improvements, each with a short code sketch."
CODE_B = "Write unit tests for the two most error-prone functions in this file. Give the complete test code."
TEXT_A = "Continue this piece with the next section, about four paragraphs, in the same voice and tense."
TEXT_B = "Edit the weakest three paragraphs of this piece: quote each one, then give your rewrite of it."
ASKS = {"cpp": (CODE_A, CODE_B), "rust": (CODE_A, CODE_B), "book": (TEXT_A, TEXT_B), "prose": (TEXT_A, TEXT_B)}
# the edit set: both requests change the file, in different ways
CODE_EDIT_A = ("Add input validation and clear error messages to the function in this file that needs them most. "
               "Give the complete revised function.")
CODE_EDIT_B = ("Split the longest function in this file into smaller helpers without changing what it does. "
               "Give the complete new code.")
TEXT_EDIT_A = "Tighten the first three paragraphs of this piece: give each one rewritten in full, shorter and plainer."
ASK_SETS = {
    "work": ASKS,
    "edit": {"cpp": (CODE_EDIT_A, CODE_EDIT_B), "rust": (CODE_EDIT_A, CODE_EDIT_B),
             "book": (TEXT_EDIT_A, TEXT_B), "prose": (TEXT_EDIT_A, TEXT_B)},
}
MODES = ("base", "project", "folder", "work", "read", "own", "task", "kind")
KIND = {"cpp": "code", "rust": "code", "book": "text", "prose": "text"}


def key(ws: str, name: str) -> str:
    return f"{ws}-{name}".replace(".", "-").replace("_", "-")


def order() -> list[tuple[str, str, str]]:
    """Every file once, the folders taken in turn, so two requests in a row are never on the same project."""
    out = []
    for i in range(max(len(files) for _, _, files in FOLDERS)):
        out += [(ws, folder, files[i]) for ws, folder, files in FOLDERS if i < len(files)]
    return out


def part_counts(route: dict, part: int) -> dict:
    parts = route.get("parts") or []
    return dict(parts[part]["count"]) if len(parts) > part else {}


def summed(vectors: list[dict]) -> dict:
    total = {}
    for v in vectors:
        for i, c in v.items():
            total[i] = total.get(i, 0.0) + c
    return total


def request(eng: Engine, ws: str, folder: str, name: str, ask: str, max_new: int, keys: str) -> dict:
    r = eng.gent(file_prompt(ws, f"{folder}/{name}", ask), max_new, keys)
    return {"prompt": r["prompt"], "reused": r["reused"], "generated": r["generated"], "prompt_ms": r["prompt_ms"],
            "decode_ms": r["decode_ms"], "finish": r["finish"], "drafts_accepted": r["drafts_accepted"],
            "drafts_offered": r["drafts_offered"], "hits": r["hits"], "lookups": r["lookups"],
            "hit": hit_rate(r), "tok_s_64": first_n_tok_s(r, 64), "tok_s": whole_tok_s(r),
            "t_first": r["t"][0] if r["t"] else None, "tokens": r["tokens"]}


def record(args, files) -> dict:
    """Request A on every file: its prompt and decode routing, by file key."""
    index = HERE / "work" / f"{args.tag}-record"
    shutil.rmtree(index, ignore_errors=True)
    wait_gpu_free()
    eng = Engine(index, HERE / f"{args.tag}-record-engine.log", engine=args.engine)
    say(f"[record] loaded in {eng.load_s:.0f} s")
    routes, rows = {}, []
    try:
        for ws, folder, name in files:
            k = key(ws, name)
            r = request(eng, ws, folder, name, args.asks[ws][0], args.max_new, f"route={k}")
            routes[k] = read_route(index / f"{k}.route")
            if routes[k] is None or len(routes[k]["parts"]) < 2:
                raise RuntimeError(f"no decode routing recorded for {k}")
            rows.append({"mode": "record", "ws": ws, "dir": folder, "file": name, **r})
            say(f"[record] {ws}/{name}: prompt {r['prompt']} gen {r['generated']} hit {r['hit']:.3f} "
                f"tok/s {r['tok_s']:.1f}")
    finally:
        eng.stop()
    return {"routes": routes, "rows": rows}


def entry(mode: str, files, routes: dict, own: dict, ws: str, folder: str, name: str) -> dict | None:
    """The expert counts an index would hold for this request under `mode`; None when the mode places nothing."""
    k = key(ws, name)
    if mode == "work":
        return part_counts(routes[k], 1)
    if mode == "read":
        return part_counts(routes[k], 0)
    if mode == "own":
        return part_counts(own[k], 1)
    if mode == "task":
        return summed([part_counts(own[key(w, n)], 1) for w, f, n in files if w == ws and n != name])
    if mode == "kind":
        return summed([part_counts(own[key(w, n)], 1) for w, f, n in files if w != ws and KIND[w] == KIND[ws]])
    if mode in ("project", "folder"):
        others = [part_counts(routes[key(w, n)], 1) for w, f, n in files
                  if w == ws and n != name and (mode == "project" or f == folder)]
        return summed(others)
    return None


def measure(mode: str, rep: int, args, files, routes: dict, own: dict | None, top: int = 0) -> list[dict]:
    # a mode at a size other than the run's own is a row of its own name, so the two are never pooled
    label = f"{mode}{top}" if top else mode
    top = top or args.top
    index = HERE / "work" / f"{args.tag}-{label}-{rep}"
    shutil.rmtree(index, ignore_errors=True)
    wait_gpu_free()
    eng = Engine(index, HERE / f"{args.tag}-{label}-{rep}-engine.log", engine=args.engine)
    say(f"[{label} {rep}] loaded in {eng.load_s:.0f} s, VRAM {vram_used_gib():.1f} GiB")
    rows = []
    try:
        for ws, folder, name in files:
            k = key(ws, name)
            row = {"mode": label, "top": top, "rep": rep, "ws": ws, "dir": folder, "file": name}
            want = entry(mode, files, routes, own or {}, ws, folder, name)
            if want:
                shape = routes[k]
                write_want(index / f"{k}.want", shape["layers"], shape["experts"], want)
                row["place"] = eng.place(k, f"top={top}")
            # the base run of the first repetition records request B's own routing for the ceiling
            keys = f"route={k}-b" if mode == "base" and rep == 1 else ""
            row.update(request(eng, ws, folder, name, args.asks[ws][1], args.max_new, keys))
            if keys:
                row["route"] = str(index / f"{k}-b.route")
            rows.append(row)
            placed = (f" | placed: wanted {row['place']['wanted']} kept {row['place']['kept']} moved "
                      f"{row['place']['moved']} in {row['place']['ms']:.0f} ms") if "place" in row else ""
            say(f"[{label} {rep}] {ws}/{name}: read {row['prompt_ms']:.0f} ms, hit {row['hit']:.3f}, tok/s64 "
                f"{row['tok_s_64'] or float('nan'):.1f}, tok/s {row['tok_s']:.1f}, drafts "
                f"{row['drafts_accepted']}/{row['drafts_offered']}{placed}")
    finally:
        eng.stop()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--top", type=int, default=32, help="experts per layer a PLACE asks for")
    ap.add_argument("--engine", default=ENGINE)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--reuse", action="store_true", help="take the record and base routes from the work folder")
    ap.add_argument("--set", default="work", choices=sorted(ASK_SETS), help="which pair of requests A and B")
    ap.add_argument("--tag", default="workplace", help="prefix of this run's work folders and engine logs")
    ap.add_argument("--routes", default="", help="with --reuse: the tag of the run whose routes are taken")
    ap.add_argument("--extra", default="", help="more modes at other sizes, as mode:top,mode:top")
    ap.add_argument("--base-again", action="store_true", help="with --reuse: run the base requests again too")
    args = ap.parse_args()
    asks = ASK_SETS[args.set]
    src = args.routes or args.tag            # the run whose record and base routes a --reuse pass takes
    run_base = not args.reuse or args.base_again
    extra = []
    for item in filter(None, args.extra.split(",")):
        mode, _, size = item.partition(":")
        if mode not in MODES or mode == "base" or not size.isdigit() or int(size) < 1:
            raise SystemExit(f"--extra: {item!r} is not mode:top")
        extra.append((mode, int(size)))
    modes = [m for m in args.modes.split(",") if m in MODES]
    files = order()
    out = {"args": dict(vars(args)), "files": files, "asks": asks, "runs": [], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    args.asks = asks
    if args.reuse:
        routes = {key(ws, n): read_route(HERE / "work" / f"{src}-record" / f"{key(ws, n)}.route") for ws, _, n in files}
        own = {key(ws, n): read_route(HERE / "work" / f"{src}-base-1" / f"{key(ws, n)}-b.route") for ws, _, n in files}
        if any(v is None or len(v["parts"]) < 2 for v in list(routes.values()) + list(own.values())):
            raise RuntimeError("--reuse: a route file of the earlier run is missing")
        modes = [m for m in modes if m != "base"]
    else:
        rec = record(args, files)
        out["runs"] += rec["rows"]
        routes, own = rec["routes"], None
        Path(args.out).write_text(json.dumps(out, indent=1))
    for rep in range(1, args.reps + 1):
        # base first: its first repetition is where the ceiling's vectors come from
        for mode in (["base"] if run_base else []) + [m for m in modes if m != "base"]:
            if mode in ("own", "task", "kind") and own is None:
                continue
            rows = measure(mode, rep, args, files, routes, own)
            out["runs"] += rows
            if mode == "base" and own is None:
                own = {key(r["ws"], r["file"]): read_route(Path(r["route"])) for r in rows}
                if any(v is None or len(v["parts"]) < 2 for v in own.values()):
                    raise RuntimeError("the base run did not record every request's decode routing")
            Path(args.out).write_text(json.dumps(out, indent=1))
        for mode, top in extra:
            if mode in ("own", "task", "kind") and own is None:
                continue
            out["runs"] += measure(mode, rep, args, files, routes, own, top)
            Path(args.out).write_text(json.dumps(out, indent=1))
    out["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
    Path(args.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
