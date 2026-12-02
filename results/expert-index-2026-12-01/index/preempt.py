#!/usr/bin/env python3
"""What a placement in flight costs the request that interrupts it, through the real server (port 8090, device 1).

    python preempt.py --out preempt.json [--trials 40]

One fresh `basalt serve` with measure.py's H1 config and the indexer's index (work/idx restored from work/idx-built,
so cpp and book are indexed; it learns only from these requests). The indexer then reads five more fixture projects
(general, planning, prose, pyml, rust), so a placement has a project the tier does not hold yet to move in. Each trial
first opens the cpp project (POST /v1/project/open, waited for), waits a second, then runs one of two arms, ABBA:

  quiet   a chat request in the cpp project, nothing in flight
  placing POST /v1/project/open of the next of the six other projects from a thread (its 64 experts a layer), and 10
          to 50 ms later the same chat request; the open's reply says whether the request stopped it

The chat request is one fixed message (the prompt cache holds it after the first), streamed, 16 tokens, greedy:
its time to the first token is mostly the server's wait for the engine. TTFT is the client's, from send to the first
content chunk.
"""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import time

import subprocess
import sys

from measure import BASE, HERE, ROOTS, WORKTREE, WS, ProjectClient, call, config, restore_index, say, start, stop

MSG = "Name one standard C++ container and say in one sentence when to use it."
DELAYS_MS = (10, 20, 30, 40, 50)
EXTRA = ("general", "planning", "prose", "pyml", "rust")          # indexed in this run
OTHERS = [ROOTS["book"]] + [WS / w / "tree" for w in EXTRA]


def chat() -> dict:
    c = ProjectClient(str(ROOTS["cpp"]))
    r = c.chat([{"role": "user", "content": MSG}], max_tokens=16, temperature=0, seed=1, enable_thinking=False)
    if r.error:
        raise RuntimeError(f"chat: {r.error}")
    row = r.server_row or {}
    return {"ttft_ms": r.ttft_ms, "server_ttft_s": row.get("ttft_s"), "completion_tokens": (r.usage or {}).get("completion_tokens")}


def dist(xs: list[float]) -> dict:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return {}
    q = lambda p: xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]
    return {"n": len(xs), "mean": round(statistics.fmean(xs), 1), "min": round(xs[0], 1), "p50": round(q(0.5), 1),
            "p90": round(q(0.9), 1), "max": round(xs[-1], 1), "sd": round(statistics.pstdev(xs), 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--trials", type=int, default=40)
    a = ap.parse_args()
    path = HERE / a.out
    plan = [("quiet", "placing", "placing", "quiet")[i % 4] for i in range(a.trials)]
    out = {"args": vars(a), "plan": plan, "message": MSG, "runs": [], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    restore_index()
    srv = start(WORKTREE, config("preempt", index=True))
    try:
        out["indexer"] = []
        for w in EXTRA:
            t = time.perf_counter()
            r = subprocess.run([sys.executable, "-m", "serve.index", str(WS / w / "tree"), "--url", BASE],
                               cwd=str(WORKTREE), capture_output=True, text=True, timeout=1800)
            last = r.stdout.strip().splitlines()[-1:] if r.stdout.strip() else r.stderr.strip().splitlines()[-1:]
            out["indexer"].append({"ws": w, "rc": r.returncode, "wall_s": time.perf_counter() - t, "last": last})
            say(f"indexed {w}: rc {r.returncode} {time.perf_counter() - t:.1f} s {last}")
            if r.returncode != 0:
                raise RuntimeError(f"the indexer failed on {w}: {r.stderr[-400:]}")
        warm = chat()
        say(f"warm-up {warm}")
        n_placing = 0
        for i, arm in enumerate(plan):
            st, prep, _ = call("POST", "/v1/project/open", {"path": str(ROOTS["cpp"])})
            if st != 200:
                raise RuntimeError(f"open cpp: {st} {prep}")
            time.sleep(1.0)
            rec = {"trial": i + 1, "arm": arm, "prep": {k: prep.get(k) for k in ("status", "moved", "kept", "ms")}}
            if arm == "quiet":
                rec.update(chat())
            else:
                delay = DELAYS_MS[n_placing % len(DELAYS_MS)]
                other = OTHERS[n_placing % len(OTHERS)]
                n_placing += 1
                box = {}

                def opener():
                    box["reply"] = call("POST", "/v1/project/open", {"path": str(other)})

                th = threading.Thread(target=opener)
                th.start()
                time.sleep(delay / 1000.0)
                rec.update(chat())
                th.join(60)
                st2, rep, rep_ms = box.get("reply", (None, {}, None))
                rec.update(delay_ms=delay, other=other.parent.name, open_status=st2, open_ms=rep_ms,
                           open={k: rep.get(k) for k in ("status", "moved", "kept", "wanted", "ms", "stopped")})
            out["runs"].append(rec)
            say(f"[{i + 1} {arm}] ttft {rec['ttft_ms']:.0f} ms" +
                (f" | delay {rec['delay_ms']} {rec['other']} {rec['open']}" if arm == "placing" else "") +
                f" | prep {rec['prep']}")
            path.write_text(json.dumps(out, indent=1), encoding="utf-8")
        out["v1_status"] = call("GET", "/v1/status")[1].get("expert_index")
    finally:
        stop(srv)
    runs = out["runs"]
    quiet = [r["ttft_ms"] for r in runs if r["arm"] == "quiet"]
    plac = [r["ttft_ms"] for r in runs if r["arm"] == "placing"]
    stopped = [r["ttft_ms"] for r in runs if r["arm"] == "placing" and (r["open"] or {}).get("status") == "stopped"]
    out["summary"] = {"quiet": dist(quiet), "placing": dist(plac), "placing_stopped": dist(stopped),
                      "open_status": {s: sum(1 for r in runs if r["arm"] == "placing" and (r["open"] or {}).get("status") == s)
                                      for s in {(r.get("open") or {}).get("status") for r in runs if r["arm"] == "placing"}},
                      "moved_before_stop": dist([(r["open"] or {}).get("moved") for r in runs
                                                 if r["arm"] == "placing" and (r["open"] or {}).get("status") == "stopped"])}
    out["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, v in out["summary"].items():
        say(f"{k:18s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
