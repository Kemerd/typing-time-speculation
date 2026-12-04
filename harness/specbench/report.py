"""The report generator: raw result files in, LaTeX tables and PDF/PNG figures out.

    python -m specbench.report RESULTS_DIR [RESULTS_DIR ...] --paper paper/

Run it from ``harness/`` (or with ``harness/`` on PYTHONPATH).  Each RESULTS_DIR
is either one run folder (it holds ``manifest.json``) or a folder of run
folders.  The report reads ``turns.jsonl`` and the microbenchmark JSONL files
of every run and writes, under the paper folder:

    tables/main_<hw>.tex       every config against B0, per hardware profile
    tables/category_<hw>.tex   the same, split by workspace
    tables/prefill_curve.tex   read time against tokens read
    tables/ttft_cases.tex      time to first token by case, ahead prefill on/off
    tables/waste_<hw>.tex      cost and hit quality of the speculative work
    tables/index_<hw>.tex      the expert index: lookups, placements, indexing passes
                               (only for a profile with an expert-index config)
    tables/kill.tex            each kill criterion of docs/PLAN.md, keep or drop
    tables/provenance.tex      run ids, engine commit, GPU power limit, config
    figures/*.pdf, *.png       latency panels, prefill curve, TTFT by case

Nothing is invented.  A cell without data says "not measured"; a table or
figure with no data at all is still written, so the paper compiles before the
first run exists.  Every table caption and every figure footer names the run
ids, the engine commit and the GPU power limit the numbers came from.

Statistics.  Rows give the median, 5th and 95th percentile over turns (for a
config other than B0, over the turns B0 also ran).  The difference against B0
is the median of the paired differences, where a pair is the same (workspace,
session, turn, rep) in both configs of one run on the same hardware profile,
with a percentile bootstrap 95 percent interval that resamples whole sessions
(cluster bootstrap, a fixed seed): the turns of a session build on each other
and its repetitions replay the same keystrokes, so they are not independent.
A failed turn has no latency or energy (abbench writes them null) and so
drops out of every pair.

Runs.  Mock-server runs (manifest "mock": true) are skipped unless
--include-mock is given, and mock and real runs never go into one report.
Turns pair only within their own run.

Microbenchmark records.  ``python -m specbench.microbench`` writes one file
per subcommand into its run folder; two of them feed the paper:

    prefill-curve.jsonl  {"kind": "prefill-curve", "hw", "rep", "size",
                          "read_tokens", "server_prompt_ms", "error", ...}
                         -> tokens = read_tokens (what the engine actually
                            read), ms = server_prompt_ms (the engine's time)
    ttft.jsonl           {"kind": "ttft", "hw", "rep", "case", "ahead",
                          "ttft_ms", "error", ...}

A line with an error, or without the engine figure (the mock server reports
no prompt_ms), is skipped and counted, never filled in.  The other subcommand
files (load, warm-effect, switch-cost) are not read here.  Hand-made files
named ``microbench*.jsonl`` may also carry the reduced form directly:

    {"kind": "prefill_curve", "hw": "H1", "tokens": 512, "rep": 1, "ms": 123.4}
    {"kind": "ttft_case", "hw": "H1", "case": "paste_then_instruct",
     "ahead": true, "rep": 1, "ttft_ms": 45.0}

``run_id`` is optional on a line and defaults to the folder name.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from specbench import results as R
from specbench.speculate import SpecConfig

# ---------------------------------------------------------------------------
# Settings and definitions.  These are the only numbers in this module that are
# not measurements: thresholds copied from docs/PLAN.md and statistical knobs.
# ---------------------------------------------------------------------------
HW_DEFAULT = ("H1", "H2")                 # profiles always present in the output
BASELINE = "B0"
CONFIG_ORDER = ("B0", "B0C", "S1", "S23", "S5", "S123", "FULL", "S15", "S16", "S16I", "S16F", "S123F",
                "S16K", "S123K", "S137", "S137K")
PLAN_CONFIGS = ("B0", "B0C", "S1", "S23", "S5", "S123", "FULL", "S15")   # the plan's own matrix: always shown
BOOT_N = 4000                             # bootstrap resamples
BOOT_SEED = 20261201                      # fixed so a table is reproducible
# The speculation layer's own defaults, so the report judges the run by the
# settings it ran with: a prediction counts at the tool cache's threshold, and
# the context block's budget is the one the layer fills the block against.
_SPEC_DEFAULTS = SpecConfig()
CONFIDENCE_CUTOFF = _SPEC_DEFAULTS.cache_threshold      # a prediction counts when confidence >= this
S1_MIN_TTFT_GAIN = 0.30                   # PLAN kill criteria
S1_MAX_REGRESSION_MS = 5.0
S2_MIN_RECALL = 0.50
S2_MIN_PRECISION = 0.60
S4_MIN_WALL_GAIN = 0.10
DEFAULT_CONTEXT_BUDGET = _SPEC_DEFAULTS.context_budget_tokens   # block budget; --context-budget overrides
NOT_MEASURED = "not measured"
PCT = "\\%"                          # a literal percent sign inside generated LaTeX

# Okabe-Ito palette: distinguishable under the common colour-vision deficiencies.
# B0C comes last so the indices of the feature configs (1..5) stay where figure_prefill takes them.
PALETTE = {"B0": "#7f7f7f", "S1": "#0072B2", "S23": "#E69F00", "S5": "#009E73",
           "S123": "#D55E00", "FULL": "#CC79A7", "B0C": "#000000", "S15": "#56B4E9",
           "S16": "#F0E442", "S16I": "#999999", "S16F": "#882255", "S123F": "#44AA99",
           "S16K": "#332288", "S123K": "#AA4499", "S137": "#117733", "S137K": "#DDCC77"}
EXTRA_COLOURS = ["#88CCEE", "#661100"]


# ===========================================================================
# Loading
# ===========================================================================

class ReportError(ValueError):
    """Bad input to the report (unreadable folder, malformed microbench line)."""


# The microbench files the report reads, and the native kinds it maps to its
# reduced records.  Kinds of other subcommands in these files are ignored.
MICRO_FILES = ("prefill-curve.jsonl", "ttft.jsonl")
NATIVE_KINDS = ("prefill-curve", "ttft", "load", "warm-effect", "switch-cost")


def _is_finite_num(v) -> bool:
    """A finite int or float that is not a bool."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _from_native(rec: dict, where: str) -> dict | None:
    """The reduced record of one native microbench line, or None when it is skipped.

    A prefill-curve line becomes {"kind": "prefill_curve", "tokens", "ms"}
    and a ttft line {"kind": "ttft_case", "case", "ahead", "ttft_ms"}.  A line
    with an error or a missing measurement is skipped (None); a line whose
    identifying fields are malformed raises, naming ``where``.
    """
    kind = rec.get("kind")
    if kind not in ("prefill-curve", "ttft"):
        return None                                        # another subcommand's record: not a paper input
    if not isinstance(rec.get("hw"), str) or not rec["hw"]:
        raise ReportError(f"{where}: {kind} needs hw as a string, got {rec.get('hw')!r}")
    rep = rec.get("rep", 1)
    if isinstance(rep, bool) or not isinstance(rep, int):
        raise ReportError(f"{where}: {kind} needs rep as an integer, got {rep!r}")
    if rec.get("error"):
        return None                                        # a failed request measures nothing
    if kind == "prefill-curve":
        tokens, ms = rec.get("read_tokens"), rec.get("server_prompt_ms")
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0 or not _is_finite_num(ms):
            return None                                    # no engine figure (the mock reports none)
        return {"kind": "prefill_curve", "hw": rec["hw"], "tokens": tokens, "rep": rep, "ms": float(ms),
                "run_id": rec.get("run_id")}
    case, ahead, ttft = rec.get("case"), rec.get("ahead"), rec.get("ttft_ms")
    if not isinstance(case, str) or not case or not isinstance(ahead, bool):
        raise ReportError(f"{where}: ttft needs case (string) and ahead (true/false), got {case!r}, {ahead!r}")
    if not _is_finite_num(ttft):
        return None
    return {"kind": "ttft_case", "hw": rec["hw"], "case": case, "ahead": ahead, "rep": rep,
            "ttft_ms": float(ttft), "run_id": rec.get("run_id")}


def _read_micro(path: Path, run_id: str) -> list[dict]:
    """Read one microbench JSONL file; every line is checked and a bad one is named.

    Native microbench lines are reduced by _from_native (skipped lines are
    counted in a console note); reduced lines are validated as they are.
    """
    out: list[dict] = []
    skipped = 0
    with open(path, "r", encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise ReportError(f"{path}:{n}: not valid JSON ({e.msg})") from None
            if not isinstance(rec, dict):
                raise ReportError(f"{path}:{n}: expected an object")
            kind = rec.get("kind")
            # -- a native microbench line: reduce it (or skip it) -------------------
            if kind in NATIVE_KINDS:
                reduced = _from_native(rec, f"{path}:{n}")
                if reduced is None:
                    skipped += kind in ("prefill-curve", "ttft")
                    continue
                rec = reduced
                if rec.get("run_id") is None:
                    rec.pop("run_id")
                kind = rec["kind"]
            if kind == "prefill_curve":
                need = {"hw": str, "tokens": int, "ms": (int, float)}
            elif kind == "ttft_case":
                need = {"hw": str, "case": str, "ahead": bool, "ttft_ms": (int, float)}
            else:
                raise ReportError(f"{path}:{n}: kind must be prefill-curve, ttft, prefill_curve or ttft_case, "
                                  f"not {kind!r}")
            for key, typ in need.items():
                v = rec.get(key)
                if not isinstance(v, typ) or (typ is not bool and isinstance(v, bool)) \
                        or (isinstance(v, float) and not math.isfinite(v)):
                    raise ReportError(f"{path}:{n}: {kind} needs {key} of the right type, got {v!r}")
            rec.setdefault("run_id", run_id)
            rec.setdefault("rep", 1)
            out.append(rec)
    if skipped:
        print(f"note: {path.name} in {run_id}: {skipped} line(s) skipped (an error, or no engine figure)")
    return out


def _read_index_passes(path: Path, run_id: str) -> list[dict]:
    """The indexing passes ("pass" lines) of one run's index.jsonl, each with its run id; none when the run has
    no such file.  A line that is not a JSON object is named (ReportError)."""
    if not path.is_file():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise ReportError(f"{path}:{n}: not valid JSON ({e.msg})") from None
            if not isinstance(rec, dict):
                raise ReportError(f"{path}:{n}: expected an object")
            if rec.get("kind") == "pass":
                out.append(dict(rec, run_id=run_id))
    return out


def _run_folders(roots: list[Path]) -> list[Path]:
    """Resolve the command-line folders to run folders (a folder with manifest.json, or its children).

    A run folder reached twice (a run and its parent both named) is loaded once.
    """
    found: list[Path] = []
    seen: set = set()
    for root in roots:
        if not root.is_dir():
            raise ReportError(f"not a folder: {root}")
        if (root / "manifest.json").is_file():
            kids = [root]
        else:
            kids = sorted(p for p in root.iterdir() if p.is_dir() and (p / "manifest.json").is_file())
            if not kids:
                print(f"note: no run folders (manifest.json) under {root}; skipped")
        for k in kids:
            real = k.resolve()
            if real not in seen:
                seen.add(real)
                found.append(k)
    return found


def load_dataset(roots: list[Path], include_mock: bool = False) -> dict:
    """Load every run under ``roots`` into one dataset.

    Returns {"runs": [manifest...], "turns": [turn...], "prefill": [...], "cases": [...],
    "index_passes": [...]} (the expert index's indexing passes, index.jsonl "pass" lines).
    Runs are sorted by run id.  A mock-server run (manifest "mock": true)
    measures the harness, not the engine, so it is skipped (with a note)
    unless ``include_mock``; even then mock and real runs are never mixed in
    one report (ReportError).  Turns of different runs never pair with each
    other: pair_key carries the run id (see pair_key).
    """
    ds = {"runs": [], "turns": [], "prefill": [], "cases": [], "index_passes": []}
    for folder in _run_folders(roots):
        try:
            run = R.load_run(folder)
        except R.ResultsError as e:
            raise ReportError(str(e)) from None
        # -- mock runs only on request -----------------------------------------------
        if run["manifest"].get("mock") is True and not include_mock:
            print(f"note: {folder.name} is a mock-server run; skipped (pass --include-mock to report it)")
            continue
        ds["runs"].append(run["manifest"])
        ds["turns"].extend(run["turns"])
        micro = sorted(set(folder.glob("microbench*.jsonl")) | {folder / f for f in MICRO_FILES if (folder / f).is_file()})
        for mb in micro:
            for rec in _read_micro(mb, run["manifest"]["run_id"]):
                (ds["prefill"] if rec["kind"] == "prefill_curve" else ds["cases"]).append(rec)
        ds["index_passes"].extend(_read_index_passes(folder / "index.jsonl", run["manifest"]["run_id"]))
    # -- mock and real numbers never share a table ----------------------------------------
    kinds = {m.get("mock") is True for m in ds["runs"]}
    if len(kinds) > 1:
        mock = sorted(m["run_id"] for m in ds["runs"] if m.get("mock") is True)
        raise ReportError(f"mock-server runs ({', '.join(mock)}) and real runs cannot go into one report; "
                          f"report them separately")
    ds["runs"].sort(key=lambda m: m["run_id"])
    ds["turns"].sort(key=lambda t: t["run_id"])
    return ds


# ===========================================================================
# Per-turn metrics
# ===========================================================================

def _requests(turn: dict) -> list[dict]:
    """The request rows of a turn that carry usable decode data."""
    return [r for r in turn.get("requests", []) if isinstance(r, dict)]


def _weighted_mean(turn: dict, field: str) -> float | None:
    """Mean of a request field over the turn, weighted by completion tokens (plain mean if all weights are 0)."""
    vals = [(r[field], r.get("completion_tokens", 0)) for r in _requests(turn) if R._is_num(r.get(field))]
    if not vals:
        return None
    wsum = sum(w for _, w in vals)
    if wsum <= 0:
        return sum(v for v, _ in vals) / len(vals)
    return sum(v * w for v, w in vals) / wsum


def m_decode_tok_s(turn: dict) -> float | None:
    """Decode tokens per second of the turn: each request's own rate, weighted by its completion tokens.

    A request's ``decode_tok_s`` is the engine's decode rate when the server
    reports it, else (completion - 1) over the client-side decode time
    (ChatResult.request_record).  Dividing all completion tokens by the span
    between the first and last streamed chunks instead would count N tokens
    over N - 1 gaps plus tokens that never stream (end of turn, tool-call
    markup), which inflates short replies more than long ones and so skews
    configs whose mix of round trips differs.
    """
    return _weighted_mean(turn, "decode_tok_s")


def m_pass_rate(turn: dict) -> float | None:
    """Share of the turn's checks that passed; None when the turn has no checks."""
    c = turn.get("checks", {})
    total = c.get("total", 0)
    return c.get("passed", 0) / total if total else None


def m_miss_rate(turn: dict) -> float | None:
    """Expert miss rate, one minus the weighted hit rate."""
    h = _weighted_mean(turn, "hit_rate")
    return None if h is None else 1.0 - h


def _first_request(turn: dict, field: str) -> float | None:
    """A field of the turn's first request: the one that runs on whatever the experts were before the turn
    (what the expert index placed, or the last turn left), before the turn's own requests move them."""
    reqs = _requests(turn)
    v = reqs[0].get(field) if reqs else None
    return float(v) if R._is_num(v) else None


# (key, table label, scale, decimals, extractor).  scale 100 turns a fraction
# into percent; a difference in percent is percentage points.
METRICS = [
    ("ttft", "TTFT (ms)", 1.0, 1, lambda t: t.get("ttft_ms")),
    ("wall", "Wall time (ms)", 1.0, 0, lambda t: t.get("wall_ms")),
    ("trips", "Round trips", 1.0, 1, lambda t: float(t["round_trips"]) if "round_trips" in t else None),
    ("tok_s", "Decode (tok/s)", 1.0, 1, m_decode_tok_s),
    ("tok_s1", "First-request decode (tok/s)", 1.0, 1, lambda t: _first_request(t, "decode_tok_s")),
    ("p5roll", "Decode p5 roll32 (tok/s)", 1.0, 1, lambda t: _weighted_mean(t, "p5_roll32_tok_s")),
    ("hit", "Expert hit rate (%)", 100.0, 1, lambda t: _weighted_mean(t, "hit_rate")),
    ("hit1", "First-request hit rate (%)", 100.0, 1, lambda t: _first_request(t, "hit_rate")),
    ("pass", "Check pass rate (%)", 100.0, 1, m_pass_rate),
    ("energy", "Energy (J)", 1.0, 0, lambda t: t.get("energy_j")),
]
METRIC_BY_KEY = {m[0]: m for m in METRICS}


def metric_value(turn: dict, key: str) -> float | None:
    """One metric of one turn (unscaled), None when the turn lacks it."""
    v = METRIC_BY_KEY[key][4](turn)
    return float(v) if R._is_num(v) else None


# ===========================================================================
# Indexing, pairing and the bootstrap
# ===========================================================================

def pair_key(turn: dict) -> tuple:
    """The identity two configs share when they ran the same turn: (workspace, session, turn, rep, run id).

    The run id is part of it: configs are interleaved per repetition inside one
    run, and only turns of the same run share that schedule (day, cold-start
    order, drift).  Two runs never pair with each other.
    """
    return (turn["workspace"], turn["session"], turn["turn"], turn["rep"], turn["run_id"])


def cluster_of(k: tuple) -> tuple:
    """The bootstrap cluster of a pair key: (workspace, session, run id).

    The turns of one session share their history and every repetition of a
    turn replays the same prompt and keystrokes, so they are not independent.
    """
    return (k[0], k[1], k[4])


def index_turns(turns: list[dict]) -> dict:
    """{hw: {config: {pair_key: turn}}}; the same turn twice (one run loaded twice) is an error."""
    out: dict = {}
    for t in turns:
        slot = out.setdefault(t["hw"], {}).setdefault(t["config"], {})
        k = pair_key(t)
        if k in slot:
            raise ReportError(f"turn {t['hw']}/{t['config']}/{'/'.join(map(str, k))} appears twice; "
                              f"was a run folder given twice?")
        slot[k] = t
    return out


def paired_clusters(a_turns: dict, b_turns: dict, key: str, where=None) -> tuple[list, list, list]:
    """paired(), plus the bootstrap cluster (cluster_of) of every pair, in the same order."""
    xs: list[float] = []
    ys: list[float] = []
    cl: list[tuple] = []
    for k in sorted(set(a_turns) & set(b_turns)):
        ta, tb = a_turns[k], b_turns[k]
        if where is not None and not where(tb):
            continue
        va, vb = metric_value(ta, key), metric_value(tb, key)
        if va is None or vb is None:
            continue
        xs.append(va)
        ys.append(vb)
        cl.append(cluster_of(k))
    return xs, ys, cl


def paired(a_turns: dict, b_turns: dict, key: str, where=None) -> tuple[list[float], list[float]]:
    """Values of metric ``key`` for the turns present and measured in BOTH dicts.

    ``a_turns`` and ``b_turns`` map pair_key to turn.  A pair is dropped when
    either side lacks the metric or ``where(turn)`` is false for the baseline
    side, so every returned index i is the same turn in both configs.
    Returns (a_values, b_values) in sorted-key order.
    """
    xs, ys, _ = paired_clusters(a_turns, b_turns, key, where)
    return xs, ys


def bootstrap_ci(diffs: list[float], n_boot: int = BOOT_N, seed: int = BOOT_SEED, alpha: float = 0.05,
                 clusters: list | None = None) -> tuple[float, float | None, float | None] | None:
    """Percentile bootstrap of the median of ``diffs``: (estimate, low, high).

    Without ``clusters`` every value is resampled on its own.  With
    ``clusters`` (one label per value) whole clusters are resampled with
    replacement and the median is taken over the pooled values of the drawn
    clusters, so values that share a cluster (the turns of one session) are
    never treated as independent.  With fewer than two clusters the spread
    between clusters is unknown: low and high are None.  The generator is
    created fresh from ``seed`` on every call so a result does not depend on
    call order.  None for an empty input; for a single value (no clusters)
    the interval collapses to that value.
    """
    import numpy as np
    if clusters is not None and len(clusters) != len(diffs):
        raise ReportError("bootstrap_ci: one cluster label per value is needed")
    keep = [i for i, d in enumerate(diffs) if R._is_num(d)]
    xs = np.asarray([float(diffs[i]) for i in keep], dtype=float)
    if xs.size == 0:
        return None
    est = float(np.median(xs))
    rng = np.random.default_rng(seed)
    # -- plain bootstrap: resample values ------------------------------------------------
    if clusters is None:
        if xs.size == 1:
            return est, est, est
        idx = rng.integers(0, xs.size, size=(int(n_boot), xs.size))
        meds = np.median(xs[idx], axis=1)
        lo, hi = np.percentile(meds, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        return est, float(lo), float(hi)
    # -- cluster bootstrap: resample whole clusters, pool their values ------------------------
    labels = sorted({clusters[i] for i in keep}, key=repr)            # a fixed cluster order
    if len(labels) < 2:
        return est, None, None
    number = {lab: n for n, lab in enumerate(labels)}
    cid = np.asarray([number[clusters[i]] for i in keep], dtype=np.int64)
    # One resample draws len(labels) clusters with replacement; a value then appears as often as its
    # cluster was drawn.  The pooled median is the weighted median of the sorted values, found for
    # every resample at once from the cumulative weights (lower and upper middle, averaged).
    order = np.argsort(xs, kind="stable")
    vals, cid = xs[order], cid[order]
    nb, nc = int(n_boot), len(labels)
    picks = rng.integers(0, nc, size=(nb, nc))
    counts = np.zeros((nb, nc), dtype=np.int64)
    np.add.at(counts, (np.arange(nb)[:, None], picks), 1)
    cum = np.cumsum(counts[:, cid], axis=1)
    total = cum[:, -1]
    i_lo = (cum >= ((total + 1) // 2)[:, None]).argmax(axis=1)
    i_hi = (cum >= (total // 2 + 1)[:, None]).argmax(axis=1)
    meds = (vals[i_lo] + vals[i_hi]) / 2.0
    lo, hi = np.percentile(meds, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return est, float(lo), float(hi)


def paired_diff_ci(cfg_vals: list[float], base_vals: list[float], clusters: list | None = None,
                   **kw) -> tuple[float, float | None, float | None] | None:
    """Bootstrap CI of the median of (config - baseline) over aligned pairs (cluster bootstrap with ``clusters``)."""
    if len(cfg_vals) != len(base_vals):
        raise ReportError("paired_diff_ci: unequal lengths; pair the values first")
    return bootstrap_ci([c - b for c, b in zip(cfg_vals, base_vals)], clusters=clusters, **kw)


def paired_ci(a_turns: dict, b_turns: dict, key: str, where=None):
    """Cluster-bootstrap CI of the median paired difference (b minus a) of metric ``key``; None without pairs."""
    a, b, cl = paired_clusters(a_turns, b_turns, key, where)
    return paired_diff_ci(b, a, clusters=cl) if a else None


def paired_did_ci(a0: dict, a1: dict, b0: dict, b1: dict, key: str):
    """Cluster-bootstrap CI of the median per-turn difference in differences (b1 - b0) - (a1 - a0).

    Each dict maps pair_key to turn.  Only turns present and measured in all
    four configs count, so every value compares one turn with itself.  Used
    when two configs ran on different server profiles: with a0/a1 a baseline
    and a feature config on one profile and b0/b1 the same on the other, the
    profile's own effect cancels.  None without a turn in all four.
    """
    diffs: list[float] = []
    cl: list[tuple] = []
    for k in sorted(set(a0) & set(a1) & set(b0) & set(b1)):
        vals = [metric_value(d[k], key) for d in (a0, a1, b0, b1)]
        if any(v is None for v in vals):
            continue
        va0, va1, vb0, vb1 = vals
        diffs.append((vb1 - vb0) - (va1 - va0))
        cl.append(cluster_of(k))
    return bootstrap_ci(diffs, clusters=cl) if diffs else None


# ===========================================================================
# Provenance
# ===========================================================================

def _gpu_indices(manifest: dict, hw: str) -> list[int]:
    """GPU indices a hardware profile uses, read from its server config ("gpu": "1,0")."""
    cfg = manifest.get("server_configs", {}).get(hw, {})
    models = cfg.get("models") if isinstance(cfg, dict) else None
    spec = models[0].get("gpu") if models and isinstance(models[0], dict) else None
    out = []
    for part in str(spec if spec is not None else "").split(","):
        if part.strip().isdigit():
            out.append(int(part.strip()))
    return out


def commit_text(v) -> str:
    """A manifest commit entry as short text.

    abbench and microbench record {"path", "commit", "dirty"} (git_state);
    a plain hash string is accepted too.  A dirty checkout is marked, since
    its numbers belong to uncommitted code.
    """
    if isinstance(v, dict):
        commit = v.get("commit")
        if not isinstance(commit, str) or not commit:
            return "not recorded"
        return commit[:10] + (" (dirty)" if v.get("dirty") else "")
    if isinstance(v, str) and v:
        return v[:10]
    return "not recorded"


def provenance(ds: dict, hw: str | None = None, run_ids: set | None = None) -> dict:
    """Run ids, engine commits and GPU power limits behind a table or figure.

    ``hw`` limits to runs that have turns or microbench records for that
    profile; ``run_ids`` limits to explicit runs.  Missing facts read
    "not recorded"; no runs at all reads "none".
    """
    ids = set(run_ids) if run_ids is not None else None
    if ids is None and hw is not None:
        ids = {t["run_id"] for t in ds["turns"] if t["hw"] == hw}
        ids |= {r["run_id"] for r in ds["prefill"] + ds["cases"] if r["hw"] == hw}
    runs = [m for m in ds["runs"] if ids is None or m["run_id"] in ids]
    engines = sorted({commit_text(m.get("engine_commit")) for m in runs})
    limits = []
    for m in runs:
        wanted = _gpu_indices(m, hw) if hw else []
        for g in m.get("gpus", []):
            # A limit nvidia-smi did not report (a mock run queries no GPU) is left out, not printed as None.
            if (not wanted or g.get("index") in wanted) and _is_finite_num(g.get("power_limit_w")):
                limits.append(f"GPU {g.get('index')} {g.get('power_limit_w'):g} W")
    return {"runs": [m["run_id"] for m in runs] or ["none"],
            "engines": engines if runs else ["not recorded"],
            "limits": sorted(set(limits)) or ["not recorded"],
            "mock": sorted(m["run_id"] for m in runs if m.get("mock") is True)}


def prov_text(p: dict) -> str:
    """One plain-text line for a figure footer or caption."""
    text = (f"Runs: {', '.join(p['runs'])}. Engine commit: {', '.join(p['engines'])}. "
            f"GPU power limit: {', '.join(p['limits'])}.")
    # A mock-server run measures the harness, not the engine: say so wherever its numbers appear.
    if p.get("mock"):
        text += f" Mock server, not the engine: {', '.join(p['mock'])}."
    return text


# ===========================================================================
# LaTeX helpers
# ===========================================================================

_TEX_ESC = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
            "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}


def tex(s) -> str:
    """Escape text for LaTeX."""
    return "".join(_TEX_ESC.get(c, c) for c in str(s))


def fnum(x, dec: int = 1, scale: float = 1.0, signed: bool = False) -> str:
    """Format a number for a table cell; a real minus sign; NOT_MEASURED for None."""
    if x is None or not R._is_num(x):
        return NOT_MEASURED
    v = float(x) * scale
    s = f"{v:+.{dec}f}" if signed else f"{v:.{dec}f}"
    if float(s) == 0:                         # avoid "-0.0"
        s = s.lstrip("+-")
        s = ("+" + s) if signed else s
    return s.replace("-", r"$-$")


def fci(ci, dec: int, scale: float) -> str:
    """"est [lo, hi]" for a bootstrap result; NOT_MEASURED when there is none."""
    if ci is None:
        return NOT_MEASURED
    est, lo, hi = ci
    if lo is None or hi is None:
        # The cluster bootstrap needs two sessions at least to say anything about the spread.
        return f"{fnum(est, dec, scale, True)} [no interval: one session]"
    return f"{fnum(est, dec, scale, True)} [{fnum(lo, dec, scale, True)}, {fnum(hi, dec, scale, True)}]"


def plain(s: str) -> str:
    """ASCII-safe console text (the report prints only ASCII)."""
    return s.replace(r"$-$", "-").replace(r"\&", "&").replace(r"\%", "%").encode("ascii", "replace").decode("ascii")


def longtable(label: str, caption: str, colspec: str, header: list[str], rows: list[list[str]]) -> str:
    """A complete longtable.

    ``rows`` are lists of ready cell strings.  A row given as ["@span", text]
    becomes one full-width cell (used for "not measured" and group headings);
    "@rule" draws a mid rule.
    """
    ncols = len(header)
    out = [r"\begingroup\footnotesize\setlength{\tabcolsep}{3pt}",
           rf"\begin{{longtable}}{{{colspec}}}",
           rf"\caption{{{caption}}}\label{{{label}}}\\", r"\toprule",
           " & ".join(rf"\textbf{{{h}}}" for h in header) + r" \\ \midrule", r"\endfirsthead",
           r"\toprule", " & ".join(rf"\textbf{{{h}}}" for h in header) + r" \\ \midrule", r"\endhead",
           r"\bottomrule", r"\endlastfoot"]
    for row in rows:
        if row and row[0] == "@rule":
            out.append(r"\midrule")
        elif row and row[0] == "@span":
            out.append(rf"\multicolumn{{{ncols}}}{{l}}{{{row[1]}}} \\")
        else:
            if len(row) != ncols:
                raise ReportError(f"table {label}: row has {len(row)} cells, header has {ncols}")
            out.append(" & ".join(row) + r" \\")
    out += [r"\end{longtable}", r"\endgroup", ""]
    return "\n".join(out)


def caption_with_prov(text: str, prov: dict) -> str:
    """Caption text followed by its provenance sentence, both escaped."""
    return tex(text) + r" \emph{Source.} " + tex(prov_text(prov))


# ===========================================================================
# Main per-hardware table and the per-workspace breakdown
# ===========================================================================

def _rule(rows: list) -> None:
    """Start a new group: a mid rule, unless the table is still empty."""
    if rows:
        rows.append(["@rule"])


def server_profiles_of(ds: dict, hw: str, cfg: str) -> list[str]:
    """The server profile(s) ``cfg`` ran on for profile ``hw``: what the runs' manifests recorded.

    abbench records it per (hw, config) under manifest.server_profiles; a run
    without that record falls back to the definition in results.py.  More
    than one name means runs disagree, and the label shows all of them.
    """
    found = set()
    ids = {t["run_id"] for t in ds.get("turns", []) if t.get("hw") == hw and t.get("config") == cfg}
    for m in ds.get("runs", []):
        if ids and m.get("run_id") not in ids:
            continue
        entry = ((m.get("server_profiles") or {}).get(hw) or {}).get(cfg)
        if isinstance(entry, dict) and isinstance(entry.get("profile"), str):
            found.add(entry["profile"])
    if not found and cfg in R.CONFIG_SERVER_PROFILE:
        found.add(R.CONFIG_SERVER_PROFILE[cfg])
    return sorted(found)


def config_label(ds: dict, hw: str, cfg: str) -> str:
    """A config's table label with its server profile: "S23 (cache)"; the bare name when none is known."""
    profiles = server_profiles_of(ds, hw, cfg)
    return f"{cfg} ({'/'.join(profiles)})" if profiles else cfg


def profiles_sentence() -> str:
    """One caption sentence saying what each server profile is (from results.SERVER_PROFILES)."""
    parts = []
    for name, overlay in R.SERVER_PROFILES.items():
        keys = ", ".join(f"{k} {v}" for k, v in overlay.items())
        parts.append(f"{name} is the hardware profile's server config" + (f" with {keys}" if keys else " unchanged"))
    return ("The server profile each config ran on is in parentheses: " + "; ".join(parts)
            + ". Configs that send requests under a second session id (the warm-up reads of S5 and FULL) run on "
              "the cache profile, and B0C is the baseline on that server; the speculator rides the main session.")


def configs_for(idx_hw: dict) -> list[str]:
    """The configs to show for one hardware profile, in contract order.

    The plan's own configs are always shown, so one that was never run reads
    "not measured".  The configs added after the plan (the expert index's and
    the rehearsal's) are shown only where they ran: they belong to later runs
    with their own tables, and eight empty rows per metric bury the rows that
    hold numbers.  Any other config found follows.
    """
    extra = sorted(c for c in idx_hw if c not in CONFIG_ORDER)
    return [c for c in CONFIG_ORDER if c in PLAN_CONFIGS or c in idx_hw] + extra


def shared_with_base(hw_idx: dict, cfg: str) -> dict:
    """The turns of ``cfg`` whose pair key B0 also ran (all of them for B0, or when there is no B0).

    The per-config summary columns are computed on these, so every config is
    summarised over the same sessions as the baseline it is compared with,
    even when a budget drop, a crash or a failed cell left one config with
    sessions the other lacks.
    """
    turns = hw_idx.get(cfg, {})
    base = hw_idx.get(BASELINE, {})
    if cfg == BASELINE or not base:
        return turns
    return {k: t for k, t in turns.items() if k in base}


def table_main(ds: dict, idx: dict, hw: str) -> str:
    """Every config against B0 for one hardware profile: median, p5, p95 and the paired difference."""
    hw_idx = idx.get(hw, {})
    base = hw_idx.get(BASELINE, {})
    rows: list[list[str]] = []
    for key, label, scale, dec, _ in METRICS:
        _rule(rows)
        # A metric no config has any value for collapses to a single line.
        if not any(metric_value(t, key) is not None for c in hw_idx.values() for t in c.values()):
            rows.append(["@span", f"{tex(label)}: {NOT_MEASURED}"])
            continue
        for cfg in configs_for(hw_idx):
            turns = shared_with_base(hw_idx, cfg)
            vals = [v for v in (metric_value(t, key) for t in turns.values()) if v is not None]
            if not vals:
                rows.append([tex(label), tex(config_label(ds, hw, cfg)), "0", NOT_MEASURED, "", "", ""])
                continue
            s = R.summarize(vals)
            if cfg == BASELINE:
                delta = "baseline"
            else:
                ci = paired_ci(base, turns, key)
                delta = fci(ci, dec, scale) if ci is not None else NOT_MEASURED
            rows.append([tex(label), tex(config_label(ds, hw, cfg)), str(s["n"]), fnum(s["median"], dec, scale),
                         fnum(s["p5"], dec, scale), fnum(s["p95"], dec, scale), delta])
    if not rows:
        rows = [["@span", NOT_MEASURED]]
    cap = (f"Hardware profile {hw}: each config against {BASELINE}. Median, 5th and 95th percentile over turns "
           f"(for configs other than {BASELINE}, over the turns {BASELINE} also ran; failed turns carry no latency "
           f"or energy); the last column is the median paired difference (config minus {BASELINE}, percentage "
           f"points for rates) with a 95 percent interval from a cluster bootstrap that resamples whole sessions, "
           f"pairs matched on workspace, session, turn and repetition within one run. " + profiles_sentence())
    prov = provenance(ds, hw)
    return longtable(f"tab:main-{hw}", caption_with_prov(cap, prov), "llrrrrl",
                     ["Metric", "Config", "n", "Median", "p5", "p95", "Difference vs " + BASELINE], rows)


def table_category(ds: dict, idx: dict, hw: str) -> str:
    """Per-workspace breakdown: TTFT, wall time (with paired difference) and check pass rate."""
    hw_idx = idx.get(hw, {})
    base = hw_idx.get(BASELINE, {})
    rows: list[list[str]] = []
    workspaces = sorted({k[0] for cfg in hw_idx.values() for k in cfg})
    for ws in workspaces:
        _rule(rows)
        for cfg in configs_for(hw_idx):
            turns = {k: t for k, t in shared_with_base(hw_idx, cfg).items() if k[0] == ws}
            if not turns:
                continue
            ttft = R.median([metric_value(t, "ttft") for t in turns.values()])
            wall = R.median([metric_value(t, "wall") for t in turns.values()])
            ok = [metric_value(t, "pass") for t in turns.values()]
            ok = [v for v in ok if v is not None]
            if cfg == BASELINE:
                delta = "baseline"
            else:
                b_ws = {k: t for k, t in base.items() if k[0] == ws}
                ci = paired_ci(b_ws, turns, "wall")
                delta = fci(ci, 0, 1.0) if ci is not None else NOT_MEASURED
            rows.append([tex(ws), tex(config_label(ds, hw, cfg)), str(len(turns)), fnum(ttft, 1), fnum(wall, 0),
                         delta,
                         fnum(sum(ok) / len(ok), 1, 100.0) if ok else NOT_MEASURED])
    if not rows:
        rows = [["@span", NOT_MEASURED]]
    cap = (f"Hardware profile {hw}, split by workspace category. Median TTFT and wall time in ms (for configs "
           f"other than {BASELINE}, over the turns {BASELINE} also ran), the median paired wall-time difference "
           f"against {BASELINE} with a cluster-bootstrap 95 percent interval (whole sessions resampled), and the "
           f"mean check pass rate in percent. " + profiles_sentence())
    return longtable(f"tab:category-{hw}", caption_with_prov(cap, provenance(ds, hw)), "llrrrlr",
                     ["Workspace", "Config", "n", "TTFT", "Wall", "Wall diff vs " + BASELINE, "Pass (\\%)"], rows)


# ===========================================================================
# Microbenchmarks: prefill curve and TTFT by case
# ===========================================================================

def table_prefill(ds: dict) -> str:
    """Read time against tokens read, per hardware profile (median, p5, p95 over repetitions)."""
    rows: list[list[str]] = []
    hws = sorted({r["hw"] for r in ds["prefill"]})
    for hw in hws:
        _rule(rows)
        by_tok: dict[int, list[float]] = {}
        for r in ds["prefill"]:
            if r["hw"] == hw:
                by_tok.setdefault(r["tokens"], []).append(r["ms"])
        for tok in sorted(by_tok):
            s = R.summarize(by_tok[tok])
            rows.append([tex(hw), str(tok), str(s["n"]), fnum(s["median"], 1), fnum(s["p5"], 1),
                         fnum(s["p95"], 1), fnum(s["median"] / tok, 3) if tok else NOT_MEASURED])
    if not rows:
        rows = [["@span", NOT_MEASURED]]
    cap = "Prefill curve: milliseconds to read a given number of tokens into a slot, with the cost per token."
    return longtable("tab:prefill", caption_with_prov(cap, provenance(
        ds, None, {r["run_id"] for r in ds["prefill"]} if ds["prefill"] else set())), "lrrrrrr",
        ["Profile", "Tokens", "n", "Median (ms)", "p5", "p95", "ms/token"], rows)


def table_cases(ds: dict) -> str:
    """TTFT by case with and without ahead prefill (microbenchmark records)."""
    rows: list[list[str]] = []
    keys = sorted({(r["hw"], r["case"]) for r in ds["cases"]})
    for hw, case in keys:
        sel = [r for r in ds["cases"] if r["hw"] == hw and r["case"] == case]
        off = [r["ttft_ms"] for r in sel if not r["ahead"]]
        on = [r["ttft_ms"] for r in sel if r["ahead"]]
        m_off, m_on = R.median(off), R.median(on)
        gain = (1 - m_on / m_off) if (m_off and m_on is not None) else None
        rows.append([tex(hw), tex(case), str(len(off)), fnum(m_off, 1) if off else NOT_MEASURED, str(len(on)),
                     fnum(m_on, 1) if on else NOT_MEASURED, fnum(gain, 1, 100.0, True) if gain is not None
                     else NOT_MEASURED])
    if not rows:
        rows = [["@span", NOT_MEASURED]]
    cap = "Median time to first token by case, without and with ahead prefill, in ms; the last column is the change in percent."
    return longtable("tab:ttft-cases", caption_with_prov(cap, provenance(
        ds, None, {r["run_id"] for r in ds["cases"]} if ds["cases"] else set())), "llrrrrr",
        ["Profile", "Case", "n off", "TTFT off", "n on", "TTFT on", "Change (\\%)"], rows)


# ===========================================================================
# Waste: what the speculative work cost and how good its guesses were
# ===========================================================================

def _read_paths(turn: dict) -> set[str]:
    """Normalised file paths the real turn read (read tool calls, any of the usual path argument names)."""
    out = set()
    for c in turn.get("tool_calls", []):
        if c.get("tool") == "read" and isinstance(c.get("args"), dict):
            for name in ("path", "file", "file_path"):
                if isinstance(c["args"].get(name), str):
                    out.add(norm_path(c["args"][name]))
                    break
    return out


def norm_path(p: str) -> str:
    """Slash-normalised, no leading "./"; case kept (workspaces are case-sensitive in git)."""
    p = p.replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    return p


def speculator_pr(turns: list[dict], cutoff: float = CONFIDENCE_CUTOFF) -> dict:
    """Pooled file precision and recall of the speculator's predictions.

    A prediction counts when its confidence is at least ``cutoff``.  A true
    positive is a predicted path the real turn then read.  Precision pools over
    turns that made at least one prediction, recall over turns that read at
    least one file.  Each is None when its denominator is zero.
    """
    tp_p = n_pred = tp_r = n_read = 0
    for t in turns:
        pred = {norm_path(p["path"]) for p in t["speculation"].get("predicted", [])
                if R._is_num(p.get("confidence")) and p["confidence"] >= cutoff}
        actual = _read_paths(t)
        hit = len(pred & actual)
        if pred:
            n_pred += len(pred)
            tp_p += hit
        if actual:
            n_read += len(actual)
            tp_r += hit
    return {"precision": tp_p / n_pred if n_pred else None, "recall": tp_r / n_read if n_read else None,
            "n_pred": n_pred, "n_read": n_read}


def waste_stats(turns: list[dict]) -> dict:
    """Waste numbers for a list of turns of one config."""
    sp = [t["speculation"] for t in turns]
    spec_ms = sum(s["ahead_ms"] + s["speculator_ms"] for s in sp)
    wasted = sum(s["wasted_ms"] for s in sp)
    hits = sum(s["cache_hits"] for s in sp)
    miss = sum(s["cache_misses"] for s in sp)
    pr = speculator_pr(turns)
    # Turns whose main conversation was left parked by a side request at Enter (it must be brought back
    # on the critical path), and reads answered with a pointer to a file already in the context block.
    parked = [bool(s.get("main_parked_at_enter")) for s in sp]
    pointers = sum(int(s.get("context_pointer_hits") or 0) for s in sp)
    return {"n": len(turns), "spec_ms_per_turn": spec_ms / len(turns) if turns else None,
            "parked_share": sum(parked) / len(parked) if parked else None,
            "pointers_per_turn": pointers / len(turns) if turns else None,
            "wasted_ms_per_turn": wasted / len(turns) if turns else None,
            "share_unused": wasted / spec_ms if spec_ms > 0 else None,
            "precision": pr["precision"], "recall": pr["recall"],
            "cache_hit_rate": hits / (hits + miss) if hits + miss else None,
            "prefix_median": R.median([s["prefix_tokens_at_enter"] for s in sp])}


def table_waste(ds: dict, idx: dict, hw: str) -> str:
    """Waste table of one hardware profile: one row per non-baseline config."""
    hw_idx = idx.get(hw, {})
    rows = []
    for cfg in [c for c in configs_for(hw_idx) if c != BASELINE]:
        turns = list(hw_idx.get(cfg, {}).values())
        if not turns:
            rows.append([tex(config_label(ds, hw, cfg)), "0", NOT_MEASURED, "", "", "", "", "", "", "", ""])
            continue
        w = waste_stats(turns)
        rows.append([tex(config_label(ds, hw, cfg)), str(w["n"]), fnum(w["spec_ms_per_turn"], 0),
                     fnum(w["wasted_ms_per_turn"], 0),
                     fnum(w["share_unused"], 1, 100.0), fnum(w["precision"], 1, 100.0),
                     fnum(w["recall"], 1, 100.0), fnum(w["cache_hit_rate"], 1, 100.0),
                     fnum(w["prefix_median"], 0), fnum(w["parked_share"], 1, 100.0),
                     fnum(w["pointers_per_turn"], 2)])
    cap = (f"Hardware profile {hw}: cost of speculative work per turn. Speculative time is ahead-prefill plus "
           f"speculator time; wasted time is the GPU time of unused ahead reads and speculator runs plus every "
           f"warm-up read (its KV is discarded by design, so all of it is cost); unused share is wasted over "
           f"speculative time, and since warm-up reads count only in wasted time the share can exceed 100 "
           f"percent. Precision and recall are over predicted files with "
           f"confidence of at least {CONFIDENCE_CUTOFF} against files the real turn read. Cache is the tool-cache hit rate; Prefix is the median prefix tokens already in the slot at enter. "
           f"Parked is the share of turns whose last speculative request before enter was a side request "
           f"(speculator, warm-up read, search) with no ahead read of the main conversation after it, so the "
           f"real request first has to bring the main conversation back; Ptr is read calls per turn answered "
           f"with a pointer to a file already in the context block. " + profiles_sentence())
    return longtable(f"tab:waste-{hw}", caption_with_prov(cap, provenance(ds, hw)), "lrrrrrrrrrr",
                     ["Config", "n", "Spec. ms", "Waste ms", "Unused \\%", "Prec. \\%", "Recall \\%",
                      "Cache \\%", "Prefix", "Parked \\%", "Ptr"], rows)


# ===========================================================================
# The expert index
# ===========================================================================

def index_stats(turns: list[dict]) -> dict:
    """The expert index's per-turn figures for a list of turns of one config: lookups, the level each turn's
    last lookup placed from, experts moved, placement time and stopped placements."""
    sp = [t["speculation"] for t in turns]
    n = len(sp)
    levels = {lv: sum(1 for s in sp if s.get("index_level") == lv) for lv in R.INDEX_LEVELS if lv}
    return {"n": n,
            "lookups_per_turn": sum(int(s.get("index_lookups") or 0) for s in sp) / n if n else None,
            "levels": levels,
            "moved_per_turn": sum(int(s.get("index_moved") or 0) for s in sp) / n if n else None,
            "place_ms_per_turn": sum(float(s.get("index_place_ms") or 0.0) for s in sp) / n if n else None,
            "stopped": sum(int(s.get("index_stopped") or 0) for s in sp)}


def index_passes_of(ds: dict, hw: str, cfg: str) -> list[dict]:
    """The indexing passes (index.jsonl "pass") of ``cfg`` on ``hw`` that finished."""
    return [p for p in ds.get("index_passes", []) if p.get("hw") == hw and p.get("config") == cfg
            and p.get("status") == "ok"]


def table_index(ds: dict, idx: dict, hw: str) -> str:
    """The expert index of one hardware profile: per config that ran with it, what its lookups did per turn,
    and the indexing passes that ran before its cells (apart from every turn time)."""
    hw_idx = idx.get(hw, {})
    rows = []
    for cfg in [c for c in configs_for(hw_idx) if c in R.EXPERT_INDEX_CONFIGS]:
        turns = list(hw_idx.get(cfg, {}).values())
        passes = index_passes_of(ds, hw, cfg)
        if not turns:
            rows.append([tex(config_label(ds, hw, cfg)), tex(R.EXPERT_INDEX_CONFIGS[cfg]), "0", NOT_MEASURED,
                         "", "", "", "", "", "", ""])
            continue
        s = index_stats(turns)
        levels = "/".join(str(s["levels"][lv]) for lv in ("project", "files", "none"))
        # -- the passes: files read (done less skipped), tokens and seconds of reading, per cell --------
        files = [sum(w.get("done", 0) - w.get("skipped", 0) for w in p.get("workspaces") or []) for p in passes]
        tokens = [sum(w.get("tokens", 0) for w in p.get("workspaces") or []) for p in passes]
        secs = [p["read_s"] for p in passes if R._is_num(p.get("read_s"))]
        rows.append([tex(config_label(ds, hw, cfg)), tex(R.EXPERT_INDEX_CONFIGS[cfg]), str(s["n"]),
                     fnum(s["lookups_per_turn"], 2), levels, fnum(s["moved_per_turn"], 1),
                     fnum(s["place_ms_per_turn"], 1), str(s["stopped"]), str(len(passes)),
                     f"{fnum(R.median(files), 0)} / {fnum(R.median(tokens), 0)}" if passes else NOT_MEASURED,
                     fnum(R.median(secs), 1) if secs else NOT_MEASURED])
    if not rows:
        rows = [["@span", NOT_MEASURED]]
    cap = (f"Hardware profile {hw}: the expert index. Learned starts every cell from an empty index that learns "
           f"from the cell's own requests; indexed builds it with the indexer over every workspace of the cell "
           f"before the first session. Lookups are the server's answers per turn to the session-open announce and "
           f"to ahead reads that placed experts; Levels counts turns whose last lookup placed from the project's "
           f"vector, from named files, or found nothing indexed; Moved and Place ms are the experts the placements "
           f"moved and their engine time per turn; Stopped counts placements a request cut short. Passes are the "
           f"indexing passes, with the median files and tokens read and the median seconds of reading per cell; "
           f"that time is not in any turn.")
    return longtable(f"tab:index-{hw}", caption_with_prov(cap, provenance(ds, hw)), "llrrrrrrrrr",
                     ["Config", "Index", "n", "Lookups", "Levels p/f/n", "Moved", "Place ms", "Stopped", "Passes",
                      "Files / tokens", "Index s"], rows)


# ===========================================================================
# Kill criteria
# ===========================================================================

def _status(ok) -> str:
    """keep / drop / not measured for a boolean-or-None."""
    return NOT_MEASURED if ok is None else ("keep" if ok else "drop")


def _rel_gain(base_vals: list[float], cfg_vals: list[float]) -> float | None:
    """1 - median(config) / median(baseline) over aligned pairs; None when empty or the baseline median is 0."""
    mb, mc = R.median(base_vals), R.median(cfg_vals)
    if mb is None or mc is None or mb == 0:
        return None
    return 1.0 - mc / mb


def evaluate_kill(idx: dict, hw: str, context_budget: int = DEFAULT_CONTEXT_BUDGET) -> list[dict]:
    """Evaluate every criterion of docs/PLAN.md "Kill criteria" for one hardware profile.

    Returns a list of features, each {"feature", "parts": [{"name", "value",
    "ok"}], "verdict"} where ok is True/False/None (None = not measured) and the
    verdict is keep only if every part is True, drop if any part is False, and
    not measured otherwise (a False part decides drop even if another part is
    unmeasured).

    S1  median TTFT gain >= 30 percent on paste_then_instruct or first-turn
        workloads (either subset suffices), and no typing variant's median
        paired TTFT difference above +5 ms (the instant variant must be
        measured).  Config S1 against B0.
    S2+S3  file recall >= 50 percent at precision >= 60 percent (S23 and S123
        turns pooled), and wall time of S123 below S1's (the stack without
        them): the median paired S123 - S1 difference below zero.  The
        speculator rides the draft in the main session, so S123 and S1 both
        run on the base server profile and compare directly; were a run's
        profiles to differ, the part's value says cross-profile.
    S4+S5  FULL against S123.  No named config isolates S4 (FULL turns on S4
        and S5 together), so this row judges both and is labelled so:
        median wall gain >= 10 percent, mean check pass rate not lower, and
        the largest context block within ``context_budget`` tokens.  FULL
        runs on the cache profile (its warm-up reads use a second session)
        and S123 on base, so the wall part is marked cross-profile.
    S5  S5 against B0C, the no-warm-up baseline on the same (cache) server,
        on the first turn of each session (the turn right after the warm-up):
        either the miss rate or the p5 rolling decode rate improves with the
        whole bootstrap interval on the improving side.  Without B0C it falls
        back to B0 and marks the part's value cross-profile.

    S1 is not measured at all when no S1 turn made an ahead call (a server
    without the endpoint, or S1 never ran).  Intervals come from a cluster
    bootstrap over sessions (see bootstrap_ci).
    """
    h = idx.get(hw, {})
    base, b0c, s1, s23, s5, s123, full = (h.get(c, {}) for c in ("B0", "B0C", "S1", "S23", "S5", "S123", "FULL"))
    feats: list[dict] = []

    # ---- S1 ---------------------------------------------------------------
    # Turns of a config that never read anything ahead say nothing about S1.
    s1_ran = any(t["speculation"].get("ahead_calls", 0) > 0 for t in s1.values())
    if s1 and not s1_ran:
        feats.append({"feature": "S1", "parts": [
            {"name": "ahead prefill ran in the S1 config", "ok": None,
             "value": f"{NOT_MEASURED}: none of {len(s1)} S1 turns made an ahead call (endpoint unavailable?)"}]})
    else:
        gains = {}
        for name, where in (("paste then instruct", lambda t: t["typing"] == "paste_then_instruct"),
                            ("first turn", lambda t: t["turn"] == 0)):
            a, b = paired(base, s1, "ttft", where)
            gains[name] = _rel_gain(a, b)
        # Either subset may satisfy the gain, so the two collapse into one part.
        oks = [None if g is None else g >= S1_MIN_TTFT_GAIN for g in gains.values()]
        gain_ok = True if True in oks else (False if None not in oks else None)
        gain_val = "; ".join(n + " " + (NOT_MEASURED if g is None else fnum(g, 1, 100.0) + PCT)
                             for n, g in gains.items())
        s1_parts = [{"name": f"median TTFT gain on paste_then_instruct or first turn (needs at least "
                             f"{S1_MIN_TTFT_GAIN * 100:.0f}%)", "value": gain_val, "ok": gain_ok}]
        worst = None
        regress_ok: bool | None = None
        seen_instant = False
        for typing in R.TYPING_VARIANTS:
            a, b = paired(base, s1, "ttft", lambda t, ty=typing: t["typing"] == ty)
            if not a:
                continue
            seen_instant |= typing == "instant"
            d = R.median([y - x for x, y in zip(a, b)])
            worst = d if worst is None else max(worst, d)
        if worst is not None:
            regress_ok = worst <= S1_MAX_REGRESSION_MS if seen_instant else (False if worst > S1_MAX_REGRESSION_MS
                                                                              else None)
        s1_parts.append({"name": f"worst variant median TTFT change, instant included (needs at most "
                                 f"+{S1_MAX_REGRESSION_MS:.0f} ms)",
                         "value": NOT_MEASURED if worst is None else fnum(worst, 1, 1.0, True) + " ms"
                         + ("" if seen_instant else " (instant not measured)"), "ok": regress_ok})
        feats.append({"feature": "S1", "parts": s1_parts})

    # ---- S2 + S3 ----------------------------------------------------------
    spec_turns = list(s23.values()) + list(s123.values())
    pr = speculator_pr(spec_turns)
    rec_ok = None if pr["recall"] is None else pr["recall"] >= S2_MIN_RECALL
    prec_ok = None if pr["precision"] is None else pr["precision"] >= S2_MIN_PRECISION
    both = None if rec_ok is None or prec_ok is None else (rec_ok and prec_ok)
    if (rec_ok is False) or (prec_ok is False):
        both = False
    # S123 and S1 both run on the base server profile (the speculator rides the main session and sends
    # nothing under a second session id), so the two compare directly.  Should the profiles ever differ,
    # the value says the comparison crosses them.
    d = paired_ci(s1, s123, "wall")
    wall_name = "wall time of S123 below S1, the stack without them (median paired difference below zero)"
    wall_note = ("" if R.CONFIG_SERVER_PROFILE["S123"] == R.CONFIG_SERVER_PROFILE["S1"] else
                 f" (cross-profile: S123 on {R.CONFIG_SERVER_PROFILE['S123']}, S1 on "
                 f"{R.CONFIG_SERVER_PROFILE['S1']})")
    s2_parts = [
        {"name": f"file recall (needs at least {S2_MIN_RECALL * 100:.0f}%) at precision (needs at least "
                 f"{S2_MIN_PRECISION * 100:.0f}%)",
         "value": "recall " + fnum(pr["recall"], 1, 100.0) + PCT + ", precision " + fnum(pr["precision"], 1, 100.0) + PCT
         if pr["recall"] is not None and pr["precision"] is not None
         else f"recall {fnum(pr['recall'], 1, 100.0)}, precision {fnum(pr['precision'], 1, 100.0)}",
         "ok": both},
        {"name": wall_name,
         "value": NOT_MEASURED if d is None else fnum(d[0], 0, 1.0, True) + " ms" + wall_note,
         "ok": None if d is None else d[0] < 0}]
    feats.append({"feature": "S2+S3", "parts": s2_parts})

    # ---- S4 (with S5: FULL is the only config with S4 on, and it has S5 on too) ----
    a, b = paired(s123, full, "wall")
    g = _rel_gain(a, b)
    pa, pb = paired(s123, full, "pass")
    pass_diff = (sum(pb) / len(pb) - sum(pa) / len(pa)) if pa else None
    ctx = [t["speculation"]["context_block_tokens"] for t in full.values()]
    ctx_max = max(ctx) if ctx else None
    # FULL needs the cache profile (its warm-up reads use a second session id); S123 runs on base.
    full_note = ("" if R.CONFIG_SERVER_PROFILE["FULL"] == R.CONFIG_SERVER_PROFILE["S123"] else
                 f" (cross-profile: FULL on {R.CONFIG_SERVER_PROFILE['FULL']}, S123 on "
                 f"{R.CONFIG_SERVER_PROFILE['S123']})")
    s4_parts = [
        {"name": f"FULL wall time gain over S123, S4 and S5 together (needs at least "
                 f"{S4_MIN_WALL_GAIN * 100:.0f}%)",
         "value": NOT_MEASURED if g is None else fnum(g, 1, 100.0) + PCT + full_note, "ok": None if g is None
         else g >= S4_MIN_WALL_GAIN},
        {"name": "mean check pass rate, FULL minus S123 (needs at least 0)",
         "value": NOT_MEASURED if pass_diff is None else fnum(pass_diff, 1, 100.0, True) + " pp",
         "ok": None if pass_diff is None else pass_diff >= 0},
        {"name": f"largest context block (needs at most {context_budget} tokens)",
         "value": NOT_MEASURED if ctx_max is None else f"{ctx_max} tokens",
         "ok": None if ctx_max is None else ctx_max <= context_budget}]
    feats.append({"feature": "S4+S5", "parts": s4_parts})

    # ---- S5 ---------------------------------------------------------------
    # "No warm-up" on the same server: S5 runs on the cache profile, so its baseline is B0C.  Only
    # when B0C was not run does it fall back to B0 (base profile), and the part then says so.
    s5_base, s5_base_name = (b0c, "B0C") if b0c else (base, "B0")
    s5_note = "" if b0c else (f" (cross-profile: S5 on {R.CONFIG_SERVER_PROFILE['S5']}, B0 on "
                              f"{R.CONFIG_SERVER_PROFILE['B0']}; B0C not measured)")
    first = lambda t: t["turn"] == 0
    ma, mb, mcl = paired_clusters(s5_base, s5, "hit", first)
    miss_ci = paired_diff_ci([1 - y for y in mb], [1 - x for x in ma], clusters=mcl) if ma else None
    p5_ci = paired_ci(s5_base, s5, "p5roll", first)
    # An interval needs two sessions at least (cluster bootstrap); without one the part is not measured.
    miss_ok = None if miss_ci is None or miss_ci[2] is None else miss_ci[2] < 0
    p5_ok = None if p5_ci is None or p5_ci[1] is None else p5_ci[1] > 0
    if miss_ok is None and p5_ok is None:
        s5_ok = None
    elif miss_ok or p5_ok:
        s5_ok = True
    else:
        s5_ok = False if (miss_ok is not None and p5_ok is not None) else None
    s5_parts = [
        {"name": f"miss rate or p5 rolling tok/s on the first turn improves over {s5_base_name} (no warm-up), "
                 f"bootstrap interval clear of zero",
         "value": f"miss rate change {fci(miss_ci, 1, 100.0)} pp; p5 change {fci(p5_ci, 1, 1.0)} tok/s" + s5_note,
         "ok": s5_ok}]
    feats.append({"feature": "S5", "parts": s5_parts})

    # ---- verdicts ---------------------------------------------------------
    for f in feats:
        oks = [p["ok"] for p in f["parts"]]
        f["verdict"] = _status(False if False in oks else (None if None in oks else True))
    return feats


def table_kill(ds: dict, idx: dict, budget: int) -> str:
    """The kill-criteria table: every part with its number and verdict, then the feature verdict."""
    rows: list[list[str]] = []
    hws = sorted(set(HW_DEFAULT) | set(idx))
    for hw in hws:
        _rule(rows)
        for f in evaluate_kill(idx, hw, budget):
            for i, p in enumerate(f["parts"]):
                rows.append([tex(hw) if i == 0 else "", tex(f["feature"]) if i == 0 else "", tex(p["name"]),
                             p["value"] if isinstance(p["value"], str) else
                             (NOT_MEASURED if p["value"] is None else fnum(p["value"], 1)),
                             _status(p["ok"])])
            rows.append(["", "", r"\textit{overall}", "", rf"\textbf{{{f['verdict']}}}"])
    cap = ("Kill criteria of the plan, evaluated per hardware profile. A feature is kept only if every part is "
           "met; a part without data reads not measured. S1 is judged against B0 and the S2+S3 wall time as "
           "S123 against S1 (all on the base profile), and S5 against B0C (both cache), so the cache profile's "
           "own effect is never credited to a feature; FULL (cache) against S123 (base) crosses profiles and "
           "says so, as does any part that has to. " + profiles_sentence())
    ids = {t["run_id"] for t in ds["turns"]}
    return longtable("tab:kill", caption_with_prov(cap, provenance(ds, None, ids)), r"ll>{\raggedright\arraybackslash}p{5.6cm}>{\raggedright\arraybackslash}p{4.4cm}l",
                     ["Profile", "Feature", "Criterion", "Measured", "Verdict"], rows)


# ===========================================================================
# Provenance table
# ===========================================================================

def _fact(g: dict, key: str, unit: str = "") -> str:
    """One GPU fact as text; a field nvidia-smi did not report (a mock run queries no GPU) reads "not recorded"."""
    v = g.get(key)
    if v is None:
        return "not recorded"
    return f"{v:g}{unit}" if _is_finite_num(v) else f"{v}{unit}"


def table_provenance(ds: dict) -> str:
    """Run ids, commits, GPUs with power limits, model file, profiles and dropped work (one row per run)."""
    rows = []
    for m in ds["runs"]:
        gpus = "; ".join(f"GPU {g.get('index')} {_fact(g, 'name')}, {_fact(g, 'power_limit_w', ' W')}, "
                         f"driver {_fact(g, 'driver')}" for g in m["gpus"])
        if m.get("mock") is True:
            gpus = "mock server (no GPU used); " + gpus
        dropped = m["budget"].get("dropped", [])
        # Break the run id every 8 characters; each piece is escaped on its own so no escape is split.
        rid = m["run_id"]
        rows.append([r"\texttt{" + r"\allowbreak ".join(tex(rid[i:i + 8]) for i in range(0, len(rid), 8)) + "}",
                     tex(f"engine {commit_text(m.get('engine_commit'))}; "
                         f"harness {commit_text(m.get('harness_commit'))}"),
                     tex(gpus),
                     tex(f"{m['model']['file']}; profiles {', '.join(sorted(m['server_configs'])) or 'none'}; "
                         f"{m['started']} to {m['ended'] or 'running'}; {len(dropped)} item(s) dropped")])
    if not rows:
        rows = [["@span", NOT_MEASURED + ": no runs were loaded"]]
    return longtable("tab:provenance", tex("Every run behind the generated tables and figures."),
                     r">{\raggedright\arraybackslash}p{3.0cm}>{\raggedright\arraybackslash}p{2.8cm}>{\raggedright\arraybackslash}p{4.2cm}>{\raggedright\arraybackslash}p{4.4cm}", ["Run", "Commits", "GPUs", "Model and span"], rows)


# ===========================================================================
# Figures
# ===========================================================================

def _plt():
    """matplotlib with the non-interactive Agg backend and a clean, print-friendly style."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                         "figure.dpi": 100, "savefig.dpi": 200})
    return plt


def _colour(cfg: str, extras: dict) -> str:
    """Stable colour per config name."""
    if cfg in PALETTE:
        return PALETTE[cfg]
    if cfg not in extras:
        extras[cfg] = EXTRA_COLOURS[len(extras) % len(EXTRA_COLOURS)]
    return extras[cfg]


def _save(fig, plt, base: Path, footer: str) -> list[Path]:
    """Add the provenance footer, save PDF and PNG, close the figure."""
    fig.text(0.01, 0.005, footer, fontsize=5.5, color="#444444", ha="left", va="bottom", wrap=True)
    fig.subplots_adjust(bottom=0.2)
    paths = []
    for ext in ("pdf", "png"):
        p = base.with_suffix("." + ext)
        fig.savefig(p)
        paths.append(p)
    plt.close(fig)
    return paths


def _placeholder(ax, title: str, xlabel: str, ylabel: str) -> None:
    """An empty panel that says why it is empty."""
    ax.set_title(title, fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.text(0.5, 0.5, NOT_MEASURED, ha="center", va="center", transform=ax.transAxes, color="#555555")
    ax.set_xticks([])
    ax.set_yticks([])


def figure_latency(ds: dict, idx: dict, hw: str, out: Path) -> list[Path]:
    """Three panels per profile: TTFT, wall time and the p5 rolling decode rate, median with p5..p95 whiskers."""
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    hw_idx = idx.get(hw, {})
    extras: dict = {}
    panels = (("ttft", "TTFT (ms)"), ("wall", "Wall time per turn (ms)"), ("p5roll", "Decode p5 roll32 (tok/s)"))
    for ax, (key, ylabel) in zip(axes, panels):
        xs, meds, lo, hi, cols, names = [], [], [], [], [], []
        for cfg in configs_for(hw_idx):
            # The same turn set as the tables: what B0 also ran.
            vals = [v for v in (metric_value(t, key) for t in shared_with_base(hw_idx, cfg).values()) if v is not None]
            if not vals:
                continue
            s = R.summarize(vals)
            xs.append(len(xs))
            meds.append(s["median"])
            lo.append(s["median"] - s["p5"])
            hi.append(s["p95"] - s["median"])
            cols.append(_colour(cfg, extras))
            names.append(cfg)
        if not xs:
            _placeholder(ax, ylabel, "Config", ylabel)
            continue
        ax.bar(xs, meds, color=cols, width=0.65)
        ax.errorbar(xs, meds, yerr=[lo, hi], fmt="none", ecolor="black", capsize=2, lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(names, rotation=45, ha="right")
        ax.set_xlabel("Config")
        ax.set_ylabel(ylabel)
    fig.suptitle(f"Hardware profile {hw}: median with 5th to 95th percentile (turns {BASELINE} also ran)", fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    return _save(fig, plt, out / f"fig_latency_{hw}", prov_text(provenance(ds, hw)))


def figure_prefill(ds: dict, out: Path) -> list[Path]:
    """Read time against tokens read, one line per profile, 5th to 95th percentile band."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    hws = sorted({r["hw"] for r in ds["prefill"]})
    if not hws:
        _placeholder(ax, "Prefill curve", "Tokens read", "Time (ms)")
    for i, hw in enumerate(hws):
        by_tok: dict[int, list[float]] = {}
        for r in ds["prefill"]:
            if r["hw"] == hw:
                by_tok.setdefault(r["tokens"], []).append(r["ms"])
        toks = sorted(by_tok)
        stats = [R.summarize(by_tok[t]) for t in toks]
        col = list(PALETTE.values())[1 + i % 5]
        ax.plot(toks, [s["median"] for s in stats], marker="o", ms=3, color=col, label=hw)
        ax.fill_between(toks, [s["p5"] for s in stats], [s["p95"] for s in stats], color=col, alpha=0.2)
    if hws:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Tokens read")
        ax.set_ylabel("Time to read (ms)")
        ax.legend(frameon=False)
    ids = {r["run_id"] for r in ds["prefill"]}
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return _save(fig, plt, out / "fig_prefill_curve", prov_text(provenance(ds, None, ids)))


def figure_cases(ds: dict, out: Path) -> list[Path]:
    """TTFT by case, ahead prefill off against on (median bars, p5 to p95 whiskers)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    keys = sorted({(r["hw"], r["case"]) for r in ds["cases"]})
    if not keys:
        _placeholder(ax, "TTFT by case", "Case", "TTFT (ms)")
    for j, (label, flag, col) in enumerate((("ahead off", False, PALETTE["B0"]), ("ahead on", True, PALETTE["S1"]))):
        xs, meds, lo, hi = [], [], [], []
        for i, (hw, case) in enumerate(keys):
            vals = [r["ttft_ms"] for r in ds["cases"] if r["hw"] == hw and r["case"] == case and r["ahead"] == flag]
            if not vals:
                continue
            s = R.summarize(vals)
            xs.append(i + (j - 0.5) * 0.38)
            meds.append(s["median"])
            lo.append(s["median"] - s["p5"])
            hi.append(s["p95"] - s["median"])
        if xs:
            ax.bar(xs, meds, width=0.36, color=col, label=label)
            ax.errorbar(xs, meds, yerr=[lo, hi], fmt="none", ecolor="black", capsize=2, lw=0.8)
    if keys:
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([f"{c} ({h})" for h, c in keys], rotation=45, ha="right")
        ax.set_xlabel("Case")
        ax.set_ylabel("TTFT (ms)")
        ax.legend(frameon=False)
    ids = {r["run_id"] for r in ds["cases"]}
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return _save(fig, plt, out / "fig_ttft_cases", prov_text(provenance(ds, None, ids)))


# ===========================================================================
# Orchestration
# ===========================================================================

def _write(path: Path, text: str) -> None:
    """Write a generated file as UTF-8 with LF line ends (LaTeX does not care, git diffs do)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def generate(ds: dict, paper: Path, context_budget: int = DEFAULT_CONTEXT_BUDGET) -> dict:
    """Write every table and figure under ``paper``; returns {"files": [...], "kill": {hw: [...]}}."""
    if not isinstance(paper, Path):
        raise ReportError("generate: paper must be a Path")
    tables, figures = paper / "tables", paper / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    idx = index_turns(ds["turns"])
    hws = sorted(set(HW_DEFAULT) | set(idx) | {r["hw"] for r in ds["prefill"] + ds["cases"]})
    files: list[Path] = []

    def emit(name: str, text: str) -> None:
        _write(tables / name, text)
        files.append(tables / name)

    for hw in hws:
        emit(f"main_{hw}.tex", table_main(ds, idx, hw))
        emit(f"category_{hw}.tex", table_category(ds, idx, hw))
        emit(f"waste_{hw}.tex", table_waste(ds, idx, hw))
        if any(c in R.EXPERT_INDEX_CONFIGS for c in idx.get(hw, {})):
            emit(f"index_{hw}.tex", table_index(ds, idx, hw))
        files += figure_latency(ds, idx, hw, figures)
    emit("prefill_curve.tex", table_prefill(ds))
    emit("ttft_cases.tex", table_cases(ds))
    emit("kill.tex", table_kill(ds, idx, context_budget))
    emit("provenance.tex", table_provenance(ds))
    files += figure_prefill(ds, figures)
    files += figure_cases(ds, figures)
    # The paper guards its inputs by file existence; this list tells it which profiles to show.
    _write(tables / "profiles.tex", "".join(rf"\generatedprofile{{{hw}}}" + "\n" for hw in hws))
    files.append(tables / "profiles.tex")
    return {"files": files, "kill": {hw: evaluate_kill(idx, hw, context_budget) for hw in hws}, "index": idx}


def summary_text(ds: dict, out: dict) -> str:
    """Plain ASCII summary for stdout: what was loaded, kill verdicts with their numbers, files written."""
    lines = ["== specbench report ==",
             f"runs loaded: {len(ds['runs'])}  turns: {len(ds['turns'])}  prefill points: {len(ds['prefill'])}"
             f"  ttft-case points: {len(ds['cases'])}"]
    for hw, cfgs in sorted(out["index"].items()):
        lines.append(f"  {hw}: " + ", ".join(f"{c}={len(t)}" for c, t in sorted(cfgs.items())))
    if not ds["turns"]:
        lines.append("  no turn data: every table says '" + NOT_MEASURED + "'")
    lines.append("kill criteria:")
    for hw, feats in out["kill"].items():
        for f in feats:
            lines.append(f"  [{hw}] {f['feature']}: {f['verdict'].upper()}")
            for p in f["parts"]:
                val = p["value"] if isinstance(p["value"], str) else (
                    NOT_MEASURED if p["value"] is None else f"{p['value']:.1f}")
                lines.append(f"      - {p['name']}: {val} -> {_status(p['ok'])}")
    lines.append(f"files written: {len(out['files'])}")
    return plain("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; 0 on success, 2 on bad input."""
    ap = argparse.ArgumentParser(prog="specbench.report", description=__doc__.split("\n")[0])
    ap.add_argument("results", nargs="*", help="run folders, or folders that contain run folders")
    ap.add_argument("--paper", default="paper", help="paper folder (tables/ and figures/ are written inside)")
    ap.add_argument("--context-budget", type=int, default=DEFAULT_CONTEXT_BUDGET,
                    help="token budget for the predicted-context block (S4 criterion)")
    ap.add_argument("--include-mock", action="store_true",
                    help="report mock-server runs (skipped by default; never mixed with real runs)")
    args = ap.parse_args(argv)
    if args.context_budget <= 0:
        print("error: --context-budget must be positive", file=sys.stderr)
        return 2
    paper = Path(args.paper)
    if not paper.is_absolute():
        paper = Path.cwd() / paper
    try:
        ds = load_dataset([Path(p) for p in args.results], include_mock=args.include_mock)
        out = generate(ds, paper, args.context_budget)
    except (ReportError, R.ResultsError) as e:
        print(plain(f"error: {e}"), file=sys.stderr)
        return 2
    print(summary_text(ds, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
