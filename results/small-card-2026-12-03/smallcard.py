#!/usr/bin/env python3
"""The size study of results/per-file-2026-12-02/workplace.py on another card.

    python smallcard.py --gpu 0 --resident-budget-gib 50 --out sizes.json --tag sizes --modes base,own --top 23         --extra own:34,own:46,own:69

How many experts per layer should a placement ask for when the card holds far fewer of them? workplace.py answered
that for the card the benchmark ran on (128 of about 191 slots a layer). This runs the same requests, the same
record and base passes and the same `own` ceiling (each request's own decode routing, placed before it) with the
engine on the CUDA device given by --gpu. Every other argument is workplace.py's and is passed through unchanged.

--resident-budget-gib N caps the experts the engine holds in page-locked RAM, as the hardware profile of that card
does (configs/hw/H3.json): alone on a 16 GB card the engine would lock more RAM than the driver allows here and
every CUDA call after it fails. The experts past the cap, the coldest by the profile's rank, are read from the file.

--hot V adds `hot=V` to every PLACE (an engine built with that setting; name it with workplace's --engine): the
routing count under which an expert in VRAM may be given up for a wanted one. The engine's own bar is 2, and on a
card whose every slot holds an expert routed lately it leaves a placement almost nothing to take.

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
    ap.add_argument("--resident-budget-gib", type=int, default=0, help="cap on page-locked experts, GiB (0: the engine's)")
    ap.add_argument("--hot", default=None, help="hot=V for every PLACE: a count at least 0, or inf")
    args, rest = ap.parse_known_args()
    # -- a device index only: anything else would reach the engine's command line as it is -----------------
    if not args.gpu.isdigit():
        raise SystemExit(f"--gpu: a device index, not {args.gpu!r}")
    device = int(args.gpu)
    # -- the engine's flags are engine_io's, but for the device --------------------------------------------
    if "--gpu" not in engine_io.FLAGS:
        raise SystemExit("engine_io.FLAGS names no --gpu: its layout changed, check it before running")
    engine_io.FLAGS[engine_io.FLAGS.index("--gpu") + 1] = str(device)
    if args.resident_budget_gib < 0:
        raise SystemExit("--resident-budget-gib: a size in GiB, or 0 for the engine's own")
    if args.resident_budget_gib:
        engine_io.FLAGS += ["--resident-budget-gib", str(args.resident_budget_gib)]
    # -- every placement with the bar given: the study's own call, its settings one longer -------------------
    if args.hot is not None:
        try:
            bar = float(args.hot)
        except ValueError:
            raise SystemExit(f"--hot: a number or inf, not {args.hot!r}") from None
        if not bar >= 0.0:
            raise SystemExit("--hot: at least 0")
        place = engine_io.Engine.place

        def place_with_bar(self, name, settings="", then=None, then_payload=None):
            return place(self, name, f"{settings} hot={args.hot}".strip(), then, then_payload)

        engine_io.Engine.place = place_with_bar
    # -- workplace's VRAM line and its work folder follow -----------------------------------------------------
    workplace.vram_used_gib = lambda: engine_io.vram_used_gib(device)
    workplace.HERE = HERE
    (HERE / "work").mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], *rest]
    return workplace.main()


if __name__ == "__main__":
    raise SystemExit(main())
