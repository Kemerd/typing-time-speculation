#!/usr/bin/env python3
"""The size study of results/per-file-2026-12-02/workplace.py on another card.

    python smallcard.py --gpu 0 --out sizes.json --tag sizes --modes base,own --top 27 --extra own:41,own:54,own:81

How many experts per layer should a placement ask for when the card holds far fewer of them? workplace.py answered
that for the card the benchmark ran on (128 of about 191 slots a layer). This runs the same requests, the same
record and base passes and the same `own` ceiling (each request's own decode routing, placed before it) with the
engine on the CUDA device given by --gpu. Every other argument is workplace.py's and is passed through unchanged.

Nothing of workplace.py is copied: its module is loaded and run with three things redirected, the engine's device,
the device the VRAM line reads, and the folder its work files and engine logs go to (this one).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stop-latency-2026-12-02"))
sys.path.insert(0, str(HERE.parent / "per-file-2026-12-02"))
import engine_io  # noqa: E402
import workplace  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--gpu", required=True, help="CUDA device index the engine runs on")
    args, rest = ap.parse_known_args()
    # -- a device index only: anything else would reach the engine's command line as it is -----------------
    if not args.gpu.isdigit():
        raise SystemExit(f"--gpu: a device index, not {args.gpu!r}")
    device = int(args.gpu)
    # -- the engine's flags are engine_io's, but for the device --------------------------------------------
    if "--gpu" not in engine_io.FLAGS:
        raise SystemExit("engine_io.FLAGS names no --gpu: its layout changed, check it before running")
    engine_io.FLAGS[engine_io.FLAGS.index("--gpu") + 1] = str(device)
    # -- workplace's VRAM line and its work folder follow -----------------------------------------------------
    workplace.vram_used_gib = lambda: engine_io.vram_used_gib(device)
    workplace.HERE = HERE
    (HERE / "work").mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], *rest]
    return workplace.main()


if __name__ == "__main__":
    raise SystemExit(main())
