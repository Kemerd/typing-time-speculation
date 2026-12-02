#!/usr/bin/env python3
"""Can the kind of work be told from a draft before the reply exists?

    python kindsig.py --out kindsig.json

workplace.py found that the entry worth placing before a request is one learned from the same kind of work. An
index can only use that if it can tell, from the draft alone, which of its entries is the same kind. This reads
each ask of workplace.py and four rewordings of it as a draft would be read (the opened user turn, nothing after
it, no file) and records what the read routed to. A reworded ask is then matched to the nearest original ask in
two ways:

    routing   cosine between the two reads' routing (each layer's counts as shares of that layer), plain and
              with the mean over all asks taken out (what every short read shares)
    words     cosine between the two asks' word and word-pair counts (no model)

and counted as right when the nearest original is the ask it rewords. The rewordings were written before any
routing was looked at. Seven kinds, thirty-five asks: this says whether the signal is there, not how well it holds
on real messages.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stop-latency-2026-12-02"))
from engine_io import ENGINE, Engine, say, wait_gpu_free  # noqa: E402

sys.path.insert(0, r"L:\models\basalt-speculative")
from serve.engine.process import read_route  # noqa: E402

from workplace import CODE_A, CODE_B, CODE_EDIT_A, CODE_EDIT_B, TEXT_A, TEXT_B, TEXT_EDIT_A  # noqa: E402

# kind -> (text kind, the ask workplace.py used, four rewordings of it)
KINDS = {
    "explain": ("code", CODE_A, [
        "Walk me through this file and propose a few improvements with small code examples.",
        "What is this code doing? Give me three things you would change, with a snippet for each.",
        "Summarize the purpose of this module and recommend improvements, showing brief sketches.",
        "can you describe how this works and point out 3 ways to make it better (with code)",
    ]),
    "tests": ("code", CODE_B, [
        "Add tests covering the riskiest functions here; I want the full test file.",
        "Please write a test suite for the parts of this file most likely to break.",
        "need unit tests for the trickiest two functions in here, complete code please",
        "Create test cases that exercise the most fragile functions in this file and show all of the code.",
    ]),
    "validate": ("code", CODE_EDIT_A, [
        "Harden the most fragile function here: check its arguments and report errors clearly. Show the whole "
        "updated function.",
        "Pick the function that most lacks argument checks, add them with helpful error text, and give me the full "
        "new version.",
        "make the weakest function validate its inputs and fail with readable errors, full function please",
        "Rewrite whichever function most needs it so bad input is rejected with a clear message. Output the "
        "complete function.",
    ]),
    "split": ("code", CODE_EDIT_B, [
        "Refactor the biggest function here into a few small helper functions, keeping behaviour identical. Show "
        "all the new code.",
        "Break up the longest function into smaller pieces; no behaviour changes. Full code please.",
        "the longest function is too big, extract helpers from it and give me the complete result",
        "Decompose the largest function in this file into well-named helpers, preserving its behaviour, and output "
        "the full code.",
    ]),
    "continue": ("text", TEXT_A, [
        "Write what comes next: roughly four more paragraphs matching the voice and tense so far.",
        "Carry this on for another section of about four paragraphs, same style.",
        "keep going from where it stops, four paragraphs or so, don't change the voice",
        "Add the following section to this piece, around four paragraphs, consistent in tone and tense.",
    ]),
    "editweak": ("text", TEXT_B, [
        "Find the three paragraphs that work least well, quote them, and rewrite each.",
        "Which three paragraphs are weakest? Show each one and then your improved version.",
        "pick the 3 worst paragraphs, quote each and give me a better rewrite",
        "Revise the three least effective paragraphs here; for each, give the original followed by your revision.",
    ]),
    "tighten": ("text", TEXT_EDIT_A, [
        "Make the opening three paragraphs shorter and plainer; give each rewritten in full.",
        "Trim the first three paragraphs: rewrite every one more briefly and simply.",
        "the first 3 paragraphs are wordy, cut them down and show each new version in full",
        "Condense the opening three paragraphs into plainer, shorter versions, written out completely.",
    ]),
}


def draft(ask: str) -> str:
    """The text a read-ahead holds for a typed message: the user turn opened, the message, nothing after it."""
    return f"<|im_start|>user\n{ask.strip()}"


def shares(route: dict) -> dict[int, float]:
    """A read's routing as each layer's shares: every count over its layer's total."""
    experts = route["experts"]
    counts = route["parts"][0]["count"]
    totals: dict[int, float] = {}
    for i, c in counts.items():
        totals[i // experts] = totals.get(i // experts, 0.0) + c
    return {i: c / totals[i // experts] for i, c in counts.items() if totals[i // experts] > 0}


def cosine(a: dict, b: dict) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na, nb = math.sqrt(sum(v * v for v in a.values())), math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def centred(vectors: dict[str, dict]) -> dict[str, dict]:
    """Every vector with the mean of all of them taken out."""
    mean: dict[int, float] = {}
    for v in vectors.values():
        for k, x in v.items():
            mean[k] = mean.get(k, 0.0) + x / len(vectors)
    return {name: {k: v.get(k, 0.0) - m for k, m in mean.items()} for name, v in vectors.items()}


def words(ask: str) -> dict[str, float]:
    """An ask's words and neighbouring word pairs, counted."""
    toks = re.findall(r"[a-z0-9]+", ask.lower())
    out: dict[str, float] = {}
    for t in toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]:
        out[t] = out.get(t, 0.0) + 1.0
    return out


def score(sig: dict[str, dict], asks: list[dict], pool: str) -> dict:
    """How many reworded asks have the ask they reword as their nearest original, and how far apart same-kind and
    other-kind asks are. `pool`: "all" matches against every original, "own" against those of the same text kind."""
    originals = [a for a in asks if a["original"]]
    right, total, same, other, misses = 0, 0, [], [], []
    for a in asks:
        if a["original"]:
            continue
        cands = [o for o in originals if pool == "all" or o["text"] == a["text"]]
        sims = {o["kind"]: cosine(sig[a["name"]], sig[o["name"]]) for o in cands}
        best = max(sims, key=sims.get)
        total += 1
        right += best == a["kind"]
        if best != a["kind"]:
            misses.append({"ask": a["ask"], "kind": a["kind"], "took": best, "sim": round(sims[best], 3),
                           "own_sim": round(sims[a["kind"]], 3)})
        same.append(sims[a["kind"]])
        other += [s for k, s in sims.items() if k != a["kind"]]
    return {"right": right, "total": total, "same_kind": sum(same) / len(same), "other_kind": sum(other) / len(other),
            "misses": misses}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", default=ENGINE)
    args = ap.parse_args()
    asks = []
    for kind, (text, original, more) in KINDS.items():
        for i, ask in enumerate([original] + more):
            asks.append({"name": f"{kind}-{i}", "kind": kind, "text": text, "original": i == 0, "ask": ask})
    index = HERE / "work" / "kindsig"
    shutil.rmtree(index, ignore_errors=True)
    wait_gpu_free()
    eng = Engine(index, HERE / "kindsig-engine.log", engine=args.engine)
    say(f"loaded in {eng.load_s:.0f} s")
    routes = {}
    try:
        for a in asks:
            # a throwaway read, as the indexer's: nothing of one ask is left in the conversation for the next
            r = eng.gent(draft(a["ask"]), 0, f"route={a['name']} keep=0")
            route = read_route(index / f"{a['name']}.route")
            if route is None or not route["parts"] or not route["parts"][0]["count"]:
                raise RuntimeError(f"no routing recorded for {a['name']}")
            routes[a["name"]] = route
            a["tokens"], a["rows"], a["pairs"] = r["prompt"], route["parts"][0]["rows"], len(route["parts"][0]["count"])
            say(f"{a['name']}: {a['tokens']} tokens, {a['rows']} rows, {a['pairs']} experts routed")
    finally:
        eng.stop()
    plain = {name: shares(r) for name, r in routes.items()}
    sigs = {"routing": plain, "routing, mean taken out": centred(plain), "words": {a["name"]: words(a["ask"]) for a in asks}}
    out = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "asks": asks, "scores": {}}
    print(f"{'signature':26s} {'pool':5s} {'right':>7s} {'same kind':>10s} {'other kind':>11s}")
    for name, sig in sigs.items():
        for pool in ("all", "own"):
            s = score(sig, asks, pool)
            out["scores"][f"{name} / {pool}"] = s
            print(f"{name:26s} {pool:5s} {s['right']:3d}/{s['total']:<3d} {s['same_kind']:10.3f} {s['other_kind']:11.3f}")
            for m in s["misses"]:
                say(f"    missed: {m['kind']} taken for {m['took']} ({m['sim']} against {m['own_sim']}): {m['ask'][:70]}")
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
