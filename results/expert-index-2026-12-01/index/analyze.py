#!/usr/bin/env python3
"""Tables of switch.json and open.json: per arm and workspace, the first request after each switch.

    python analyze.py switch.json [open.json]
"""
from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict


def whole_tok_s(r: dict) -> float:
    """Generated tokens over the whole request (client TTFT plus decode)."""
    return r["completion_tokens"] * 1000.0 / (r["ttft_ms"] + r["decode_ms"])


def table(runs: list[dict], key: str, ref: str) -> None:
    groups = defaultdict(list)
    for r in runs:
        groups[(r[key], r["ws"])].append(r)
        groups[(r[key], "all")].append(r)
    cols = ("hit_rate", "first64_tok_s", "decode_tok_s", "whole", "ttft_ms", "acc")
    print(f"{key:9} {'ws':5} {'n':>3} " + " ".join(f"{c:>14}" for c in cols) + "   place ms  moved")
    for (arm, ws), rs in sorted(groups.items(), key=lambda x: (x[0][1], x[0][0])):
        vals = {
            "hit_rate": [r["hit_rate"] for r in rs],
            "first64_tok_s": [r["first64_tok_s"] for r in rs if r["first64_tok_s"]],
            "decode_tok_s": [r["decode_tok_s"] for r in rs],
            "whole": [whole_tok_s(r) for r in rs],
            "ttft_ms": [r["ttft_ms"] for r in rs],
            "acc": [r["drafts_accepted"] / r["drafts_offered"] for r in rs if r.get("drafts_offered")],
        }
        pl = [p for r in rs for p in [r.get("draft", {}).get("placement") or r.get("announce") or {}] if p.get("ms")]
        cells = []
        for c in cols:
            v = vals[c]
            m = st.mean(v) if v else float("nan")
            fmt = ".3f" if c in ("hit_rate", "acc") else ".1f"
            cells.append(f"{format(m, fmt):>8} ±{format(st.pstdev(v) if len(v) > 1 else 0, fmt):>5}")
        place = f"{st.mean(p['ms'] for p in pl):9.0f} {st.mean(p['moved'] for p in pl):6.0f}" if pl else ""
        print(f"{arm:9} {ws:5} {len(rs):3} " + " ".join(cells) + "  " + place)
    # paired per request against the reference arm (same name, same rep)
    by = {(r[key], r["rep"], r["name"]): r for r in runs}
    print(f"\npaired against {ref}: mean delta per request (same position, same rep)")
    for arm in sorted({r[key] for r in runs} - {ref}):
        for ws in ("cpp", "book"):
            ds = [(by[(arm, rep, n)], by[(ref, rep, n)]) for (a, rep, n) in by if a == arm and by[(a, rep, n)]["ws"] == ws
                  and (ref, rep, n) in by]
            if not ds:
                continue
            dh = st.mean(a["hit_rate"] - b["hit_rate"] for a, b in ds)
            d64 = st.mean((a["first64_tok_s"] or 0) - (b["first64_tok_s"] or 0) for a, b in ds)
            dd = st.mean(a["decode_tok_s"] - b["decode_tok_s"] for a, b in ds)
            dt = st.mean(a["ttft_ms"] - b["ttft_ms"] for a, b in ds)
            same = sum(a["text_sha"] == b["text_sha"] for a, b in ds)
            print(f"  {arm:9} {ws:5} n {len(ds):2}  hit {dh:+.3f}  tok/s64 {d64:+6.1f}  tok/s {dd:+6.1f}  "
                  f"ttft {dt:+6.0f} ms  same text {same}/{len(ds)}")
    # run-to-run spread: the same request in rep 1 and rep 2
    reps = defaultdict(list)
    for r in runs:
        reps[(r[key], r["name"])].append(r["decode_tok_s"])
    spread = [abs(v[0] - v[1]) / v[0] for v in reps.values() if len(v) == 2]
    if spread:
        print(f"\nrep-to-rep |delta| of tok/s: mean {100 * st.mean(spread):.2f}%  max {100 * max(spread):.2f}%")


def main() -> int:
    for path in sys.argv[1:]:
        d = json.load(open(path, encoding="utf-8"))
        print(f"==== {path} ({d['phase']}, {len(d['runs'])} requests, GPU {d.get('gpu')})")
        if d["phase"] == "switch":
            table(d["runs"], "arm", "off")
        else:
            table(d["runs"], "mode", "none")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
