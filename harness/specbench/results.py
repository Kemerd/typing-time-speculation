"""Raw result files: run ids, the manifest, turns.jsonl, statistics and the loader.

A run writes three files under ``results/<run_id>/`` (docs/CONTRACT.md,
"Result files"):

    manifest.json   everything needed to reproduce and judge the run
    turns.jsonl     one validated JSON object per user turn, append-only
    power.csv       written by hygiene.PowerSampler

This module owns the first two, the statistics the report and the client
share (percentiles and the rolling-window decode floor ``p5_roll32``), and the
loader the report reads a run back with.  Every record is validated against
the contract's exact key set before it touches the disk, so a malformed turn
fails loudly at write time instead of silently skewing a figure later.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

from specbench import RESULTS_DIR


class ResultsError(ValueError):
    """A result record or file does not match the contract."""


# ===========================================================================
# Run ids
# ===========================================================================

# A run id is a UTC timestamp, optionally followed by a short label.  It must be
# usable as a folder name on Windows and Linux, so the label is restricted.
_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$")
_RUN_ID_RE = re.compile(r"^\d{8}T\d{6}Z(-[A-Za-z0-9][A-Za-z0-9._-]{0,39})?$")


def make_run_id(ts: datetime, label: str | None = None) -> str:
    """Build a run id from a timezone-aware timestamp passed in by the caller.

    The timestamp is converted to UTC and formatted as ``YYYYMMDDTHHMMSSZ`` so
    ids sort chronologically as plain strings.  An optional label (letters,
    digits, ``.``, ``_``, ``-``; at most 40 characters) is appended after a
    dash.  The clock is never read here: the caller decides what "now" is, so
    tests and re-runs are deterministic.
    """
    if not isinstance(ts, datetime):
        raise ResultsError(f"run id: expected a datetime, not {type(ts).__name__}")
    if ts.tzinfo is None or ts.tzinfo.utcoffset(ts) is None:
        raise ResultsError("run id: the timestamp must be timezone-aware (naive times are ambiguous)")
    base = ts.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if label is None or label == "":
        return base
    if not isinstance(label, str) or not _LABEL_RE.match(label):
        raise ResultsError(f"run id: label {label!r} must be 1-40 chars of letters, digits, '.', '_' or '-'")
    return f"{base}-{label}"


def is_run_id(text: str) -> bool:
    """True when ``text`` has the shape make_run_id() produces."""
    return isinstance(text, str) and bool(_RUN_ID_RE.match(text))


def create_run_dir(run_id: str, root: str | os.PathLike | None = None) -> Path:
    """Create ``<root>/<run_id>`` and return it; refuses to reuse an existing folder.

    Results are append-only evidence: silently writing into an old run's folder
    would mix two runs, so an existing folder is an error.
    """
    if not is_run_id(run_id):
        raise ResultsError(f"not a run id: {run_id!r}")
    base = Path(root) if root is not None else RESULTS_DIR
    run_dir = base / run_id
    if run_dir.exists():
        raise ResultsError(f"run folder already exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


# ===========================================================================
# Small type predicates shared by the validators
# ===========================================================================

def _is_int(v) -> bool:
    """A real integer (bool is excluded: True is not a token count)."""
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    """A finite int or float (bool excluded, NaN and infinities refused)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    return math.isfinite(float(v))


def _check(errors: list, where: str, ok: bool, what: str) -> None:
    """Record one validation failure; collecting them all gives one useful error."""
    if not ok:
        errors.append(f"{where}: {what}")


# ===========================================================================
# Turn record schema (docs/CONTRACT.md, turns.jsonl)
#
# Each table maps a key to a (kind, nullable) pair.  Kinds:
#   str   a string            int   a non-negative integer
#   num   a finite number     bool  true/false
#   list  a list (items checked separately)   dict  an object
# "nullable" numbers are measurements that can be undefined for a request, for
# example the expert hit rate on an engine that reports none, or the rolling
# decode floor of an answer shorter than the window.
# ===========================================================================

TURN_KEYS = {
    "run_id": ("str", False), "hw": ("str", False), "config": ("str", False), "rep": ("int", False),
    "workspace": ("str", False), "session": ("str", False), "turn": ("int", False), "typing": ("str", False),
    "typing_ms": ("num", False), "ttft_ms": ("num", True), "wall_ms": ("num", True), "round_trips": ("int", False),
    "requests": ("list", False), "tool_calls": ("list", False), "speculation": ("dict", False),
    "checks": ("dict", False), "energy_j": ("num", True), "answer_sha256": ("str", False), "answer": ("str", False),
}

REQUEST_KEYS = {
    "prompt_tokens": ("int", False), "reused_tokens": ("int", False), "read_tokens": ("int", False),
    "prompt_ms": ("num", True), "ttft_ms": ("num", True), "completion_tokens": ("int", False),
    "decode_ms": ("num", True), "decode_tok_s": ("num", True), "p5_roll32_tok_s": ("num", True),
    "hit_rate": ("num", True), "pcie_share": ("num", True), "token_ms": ("list", False),
}

TOOL_CALL_KEYS = {"tool": ("str", False), "args": ("dict", False), "cached": ("bool", False), "ms": ("num", False)}

SPECULATION_KEYS = {
    "ahead_calls": ("int", False), "ahead_read_tokens": ("int", False), "ahead_ms": ("num", False),
    "prefix_tokens_at_enter": ("int", False), "speculator_runs": ("int", False), "speculator_ms": ("num", False),
    "predicted": ("list", False), "cache_hits": ("int", False), "cache_misses": ("int", False),
    "context_block_tokens": ("int", False), "warm_reads": ("int", False), "wasted_ms": ("num", False),
    # read calls the agent answered with a one-line pointer because the file's current content was already
    # in a <workspace_context> block of the session (Toolbox.context_pointer)
    "context_pointer_hits": ("int", False),
    # true when the last speculative request before Enter was a side request (a warm-up read or a search;
    # the speculator rides the main session and is not one) and no ahead read brought the main
    # conversation back into the slot afterwards
    "main_parked_at_enter": ("bool", False),
    # true when an ahead read was still on the wire at Enter, so the real request had to wait for it to
    # stop (Enter cancels it) before it could have the slot
    "ahead_in_flight_at_enter": ("bool", False),
    # the expert index (SpecConfig.expert_index): the server's answers to this turn's session-open announce and
    # ahead reads.  Lookups the server answered; the level the last one placed from ("project": the project's
    # vector, "files": named files blended in, "none": nothing indexed for the project yet, "": no lookup); the
    # experts its placements moved, their engine time in ms, and how many a request stopped
    "index_lookups": ("int", False),
    "index_level": ("str", False),
    "index_moved": ("int", False),
    "index_place_ms": ("num", False),
    "index_stopped": ("int", False),
}

# The values of index_level (SPECULATION_KEYS).
INDEX_LEVELS = ("", "none", "project", "files", "kinds")

# ---------------------------------------------------------------------------
# Speculation keys that joined the schema after runs had already been
# recorded (the committed baseline run 20261201T142219Z-b0-core among them),
# with the value that means "not in use" for each.  A writer always sends
# every key of SPECULATION_KEYS; a reader (load_turns, and so load_run and
# the report) fills in these defaults for a record written before the key
# existed, so older run folders keep loading and resuming.  Both defaults
# are what blank_speculation() writes, i.e. exactly what an old record meant.
# ---------------------------------------------------------------------------
SPECULATION_ADDED_DEFAULTS = {"context_pointer_hits": 0, "main_parked_at_enter": False,
                              "ahead_in_flight_at_enter": False, "index_lookups": 0, "index_level": "",
                              "index_moved": 0, "index_place_ms": 0.0, "index_stopped": 0}

PREDICTED_KEYS = {"path": ("str", False), "confidence": ("num", False)}

CHECKS_KEYS = {"passed": ("int", False), "total": ("int", False), "failed": ("list", False)}

TYPING_VARIANTS = ("typed", "paste_then_instruct", "instant", "backspace", "mid_edit")

FEATURE_CONFIGS = ("B0", "B0C", "S1", "S23", "S5", "S123", "FULL", "S15", "S16", "S16I", "S16F", "S123F",
                   "S16K", "S123K", "S137", "S137K")

# ---------------------------------------------------------------------------
# Server profiles.  A cell's server runs the hardware profile's config
# (configs/hw/<hw>.json) with the engine keys of its config's server profile
# laid over the "engine" section.  With one slot and default settings, a
# request under a second session id wipes the main conversation (docs/LOG.md,
# 2026-12-01 04:30: main-turn TTFT 0.06 s -> 3.3 s); with the conversation
# cache on it costs about 0.1 s.  So every config that sends requests under a
# second session id (the warm-up reads' "-warm": S5, S15 and FULL) runs with the
# cache, and B0C is the baseline on that same server, which measures what the
# cache alone does.  The speculator rides the draft in the main session, so a
# config with the speculator but no warm-up (S23, S123) runs on base, and so does one with the rehearsal (S137),
# which is sent in the main session too.  The key and its unit (MiB, engine section) are
# the engine's own: serve/config.py ENGINE_NAMES, docs/configuration/index.md.
# ---------------------------------------------------------------------------
SERVER_PROFILES = {
    "base": {},                                       # the hardware profile unchanged
    "cache": {"conversation-cache-mib": 8192},        # plus an 8 GiB RAM conversation cache
}

CONFIG_SERVER_PROFILE = {
    "B0": "base", "B0C": "cache", "S1": "base", "S23": "base", "S5": "cache", "S123": "base", "FULL": "cache",
    "S15": "cache", "S16": "base", "S16I": "base", "S16F": "base", "S123F": "base", "S16K": "base", "S123K": "base",
    "S137": "base", "S137K": "base",
}

# ---------------------------------------------------------------------------
# The expert index (the engine tree's docs/configuration/expert-index.md).
# The configs that run with it, and how their index starts in a cell:
# "learned" starts empty and learns only from the cell's own requests;
# "indexed" is built by the indexer over every workspace of the cell before
# its first session.  Their server is their profile's with one engine key more,
# INDEX_KEY, naming the index folder the run gives it (abbench empties it
# before every cell, so nothing leaks between cells or configs).  The indexer
# refuses a server without a conversation cache, so the indexing pass of an
# "indexed" cell runs on a server of its own: the cell's, plus
# INDEXER_OVERLAY.  The cell's server then loads the index from the folder,
# and both index configs measure on the same server.
# ---------------------------------------------------------------------------
EXPERT_INDEX_CONFIGS = {"S16": "learned", "S16I": "indexed", "S16F": "learned", "S123F": "learned",
                        "S16K": "learned", "S123K": "learned", "S137K": "learned"}
INDEX_KEY = "expert-index"
# The configs whose index also places the entries of the files a draft or a reply's tool calls name (else the
# project's entry alone), and the server switch that turns that on.  It is a server option, not an engine key, so
# it goes into the "server" section of the cell's config (server_overlay).
INDEX_FILES_CONFIGS = ("S16F", "S123F")
INDEX_FILES_KEY = "expert-index-files"
# The configs whose index places, while a message is typed, for the reply that will open the turn: what opening
# replies routed to (in the project and in every project), the ones whose messages read like the draft, and the
# routing of the latest prediction (the speculator's reply, or under S137K the rehearsed reply itself); and that
# server switch.  They run without the per-file lookup.
INDEX_KINDS_CONFIGS = ("S16K", "S123K", "S137K")
INDEX_KINDS_KEY = "expert-index-kinds"
INDEXER_OVERLAY = dict(SERVER_PROFILES["cache"])          # the cache profile's conversation cache


def server_profile(config: str) -> str:
    """The server profile name a named feature config runs on; ResultsError for an unknown config."""
    if config not in CONFIG_SERVER_PROFILE:
        raise ResultsError(f"unknown config {config!r} (one of {', '.join(FEATURE_CONFIGS)})")
    return CONFIG_SERVER_PROFILE[config]


def index_mode(config: str) -> str | None:
    """"learned" or "indexed" for a config that runs with the expert index, else None."""
    server_profile(config)                               # an unknown config is an error, not None
    return EXPERT_INDEX_CONFIGS.get(config)


def engine_overlay(config: str, index_dir=None) -> dict:
    """The engine keys laid over the hardware profile for ``config``: its server profile's, plus INDEX_KEY
    naming ``index_dir`` for a config that runs with the expert index.

    ``index_dir`` must then be an absolute folder path (the engine resolves a
    relative one against its own working folder, not the config's);
    ResultsError when it is missing or relative.  Other configs ignore it.
    """
    overlay = dict(SERVER_PROFILES[server_profile(config)])
    if index_mode(config) is not None:
        if index_dir is None or not str(index_dir).strip() or not os.path.isabs(str(index_dir)):
            raise ResultsError(f"{config} runs with the expert index: its server needs an absolute index folder, "
                               f"not {index_dir!r}")
        overlay[INDEX_KEY] = str(index_dir)
    return overlay


def server_overlay(config: str) -> dict:
    """The keys laid over the "server" section of the hardware profile for ``config``: the expert index's per-file
    lookup and its lookup by kind of work for the configs that run with them, nothing for any other."""
    server_profile(config)                               # an unknown config is an error, not {}
    out = {INDEX_FILES_KEY: True} if config in INDEX_FILES_CONFIGS else {}
    if config in INDEX_KINDS_CONFIGS:
        out[INDEX_KINDS_KEY] = True
    return out


def indexer_overlay(config: str, index_dir=None) -> dict | None:
    """The engine keys of the indexing pass's server of an "indexed" config (None for any other config): the
    cell's own overlay plus INDEXER_OVERLAY."""
    if index_mode(config) != "indexed":
        return None
    return {**engine_overlay(config, index_dir), **INDEXER_OVERLAY}


def lay_overlay(base: dict, overlay: dict) -> dict:
    """A deep copy of server config ``base`` with ``overlay``'s keys laid over its "engine" section.

    The overlay only adds or replaces keys of the top-level "engine" section
    (created when absent); everything else is copied unchanged.  ResultsError
    when ``base`` is not an object or its "engine" section is not one.
    """
    if not isinstance(base, dict):
        raise ResultsError(f"server config: expected an object, not {type(base).__name__}")
    # JSON round trip: a deep copy that also proves the config is plain JSON data.
    try:
        out = json.loads(json.dumps(base, allow_nan=False))
    except (TypeError, ValueError) as e:
        raise ResultsError(f"server config: not plain JSON data ({e})") from None
    if not overlay:
        return out
    engine = out.setdefault("engine", {})
    if not isinstance(engine, dict):
        raise ResultsError("server config: \"engine\" must be an object to take the profile's keys")
    engine.update(overlay)
    return out


def effective_server_config(base: dict, config: str, index_dir=None) -> dict:
    """A deep copy of hardware config ``base`` with ``config``'s engine overlay (engine_overlay) laid over its
    "engine" section and its server overlay (server_overlay) over its "server" section."""
    if not isinstance(base, dict):
        raise ResultsError(f"server config: expected an object, not {type(base).__name__}")
    out = lay_overlay(base, engine_overlay(config, index_dir))
    more = server_overlay(config)
    if more:
        server = out.setdefault("server", {})
        if not isinstance(server, dict):
            raise ResultsError("server config: \"server\" must be an object to take the config's keys")
        server.update(more)
    return out


def _check_keys(errors: list, where: str, obj, table: dict) -> bool:
    """Check that ``obj`` is a dict with exactly the keys of ``table`` and the right value kinds.

    Returns False when ``obj`` is not even a dict (the caller then skips the
    nested checks, which would only repeat the same failure).
    """
    if not isinstance(obj, dict):
        errors.append(f"{where}: expected an object, not {type(obj).__name__}")
        return False
    missing = [k for k in table if k not in obj]
    extra = [k for k in obj if k not in table]
    if missing:
        errors.append(f"{where}: missing key(s) {', '.join(missing)}")
    if extra:
        errors.append(f"{where}: unexpected key(s) {', '.join(sorted(map(str, extra)))}")
    for key, (kind, nullable) in table.items():
        if key not in obj:
            continue
        v = obj[key]
        if v is None:
            _check(errors, f"{where}.{key}", nullable, "must not be null")
            continue
        if kind == "str":
            _check(errors, f"{where}.{key}", isinstance(v, str), f"expected a string, not {v!r}")
        elif kind == "int":
            _check(errors, f"{where}.{key}", _is_int(v) and v >= 0, f"expected an integer >= 0, not {v!r}")
        elif kind == "num":
            _check(errors, f"{where}.{key}", _is_num(v), f"expected a finite number, not {v!r}")
        elif kind == "bool":
            _check(errors, f"{where}.{key}", isinstance(v, bool), f"expected true or false, not {v!r}")
        elif kind == "list":
            _check(errors, f"{where}.{key}", isinstance(v, list), f"expected a list, not {type(v).__name__}")
        elif kind == "dict":
            _check(errors, f"{where}.{key}", isinstance(v, dict), f"expected an object, not {type(v).__name__}")
    return True


def validate_turn(rec) -> None:
    """Validate one turns.jsonl record against the contract; ResultsError lists every problem.

    Beyond the key set and value kinds this checks the cross-field facts that
    are cheap and catch real bugs: the answer hash matches the answer, the read
    tokens equal prompt minus reused, shares are fractions, passed <= total,
    and the typing variant is one the trace generator knows.
    """
    errors: list[str] = []
    if not _check_keys(errors, "turn", rec, TURN_KEYS):
        raise ResultsError("; ".join(errors))

    # -- top-level cross-field checks -------------------------------------
    if isinstance(rec.get("typing"), str):
        _check(errors, "turn.typing", rec["typing"] in TYPING_VARIANTS,
               f"unknown typing variant {rec['typing']!r} (one of {', '.join(TYPING_VARIANTS)})")
    if _is_int(rec.get("rep")):
        _check(errors, "turn.rep", rec["rep"] >= 1, "repetitions count from 1")
    if isinstance(rec.get("answer"), str) and isinstance(rec.get("answer_sha256"), str):
        digest = hashlib.sha256(rec["answer"].encode("utf-8")).hexdigest()
        _check(errors, "turn.answer_sha256", rec["answer_sha256"] == digest,
               "does not match sha256 of the answer text (UTF-8)")
    for key in ("typing_ms", "ttft_ms", "wall_ms", "energy_j"):
        v = rec.get(key)
        if _is_num(v):
            _check(errors, f"turn.{key}", v >= 0, f"must be >= 0, not {v!r}")

    # -- requests ------------------------------------------------------------
    for i, req in enumerate(rec.get("requests") or []):
        where = f"turn.requests[{i}]"
        if not _check_keys(errors, where, req, REQUEST_KEYS):
            continue
        p, r, rd = req.get("prompt_tokens"), req.get("reused_tokens"), req.get("read_tokens")
        if _is_int(p) and _is_int(r) and _is_int(rd):
            _check(errors, where, r <= p, f"reused_tokens {r} exceeds prompt_tokens {p}")
            _check(errors, where, rd == p - r, f"read_tokens {rd} != prompt_tokens - reused_tokens ({p - r})")
        for share in ("hit_rate", "pcie_share"):
            v = req.get(share)
            if _is_num(v):
                _check(errors, f"{where}.{share}", 0.0 <= v <= 1.0, f"must be a fraction 0..1, not {v!r}")
        tms = req.get("token_ms")
        if isinstance(tms, list):
            bad = [x for x in tms if not _is_num(x) or x < 0]
            _check(errors, f"{where}.token_ms", not bad, f"holds non-numbers or negatives: {bad[:3]!r}")
            if not bad:
                _check(errors, f"{where}.token_ms", all(a <= b for a, b in zip(tms, tms[1:])),
                       "arrival times must not decrease")

    # -- tool calls ------------------------------------------------------------
    for i, call in enumerate(rec.get("tool_calls") or []):
        _check_keys(errors, f"turn.tool_calls[{i}]", call, TOOL_CALL_KEYS)

    # -- speculation -------------------------------------------------------------
    spec = rec.get("speculation")
    if isinstance(spec, dict) and _check_keys(errors, "turn.speculation", spec, SPECULATION_KEYS):
        if isinstance(spec.get("index_level"), str):
            _check(errors, "turn.speculation.index_level", spec["index_level"] in INDEX_LEVELS,
                   f"unknown level {spec['index_level']!r} (one of {', '.join(map(repr, INDEX_LEVELS))})")
        for i, pred in enumerate(spec.get("predicted") or []):
            if _check_keys(errors, f"turn.speculation.predicted[{i}]", pred, PREDICTED_KEYS):
                c = pred.get("confidence")
                if _is_num(c):
                    _check(errors, f"turn.speculation.predicted[{i}].confidence", 0.0 <= c <= 1.0,
                           f"must be 0..1, not {c!r}")

    # -- checks ----------------------------------------------------------------
    chk = rec.get("checks")
    if isinstance(chk, dict) and _check_keys(errors, "turn.checks", chk, CHECKS_KEYS):
        if _is_int(chk.get("passed")) and _is_int(chk.get("total")):
            _check(errors, "turn.checks", chk["passed"] <= chk["total"],
                   f"passed {chk['passed']} exceeds total {chk['total']}")
        if isinstance(chk.get("failed"), list):
            _check(errors, "turn.checks.failed", all(isinstance(x, str) for x in chk["failed"]),
                   "items must be strings describing the failed checks")
            if _is_int(chk.get("passed")) and _is_int(chk.get("total")):
                _check(errors, "turn.checks.failed", len(chk["failed"]) == chk["total"] - chk["passed"],
                       "one entry per failed check expected")

    if errors:
        raise ResultsError("; ".join(errors))


def blank_speculation() -> dict:
    """The speculation block of a turn on which no speculative feature ran (config B0)."""
    return {"ahead_calls": 0, "ahead_read_tokens": 0, "ahead_ms": 0.0, "prefix_tokens_at_enter": 0,
            "speculator_runs": 0, "speculator_ms": 0.0, "predicted": [], "cache_hits": 0, "cache_misses": 0,
            "context_block_tokens": 0, "warm_reads": 0, "wasted_ms": 0.0, "context_pointer_hits": 0,
            "main_parked_at_enter": False, "ahead_in_flight_at_enter": False, "index_lookups": 0,
            "index_level": "", "index_moved": 0, "index_place_ms": 0.0, "index_stopped": 0}


def answer_digest(answer: str) -> str:
    """sha256 hex of the answer text as UTF-8, the value of ``answer_sha256``."""
    if not isinstance(answer, str):
        raise ResultsError(f"answer: expected a string, not {type(answer).__name__}")
    return hashlib.sha256(answer.encode("utf-8")).hexdigest()


# ===========================================================================
# turns.jsonl writer
# ===========================================================================

def _turn_identity(rec: dict) -> tuple:
    """The key that must be unique within a run: one record per (hw, config, rep, session, turn)."""
    return (rec.get("hw"), rec.get("config"), rec.get("rep"), rec.get("workspace"), rec.get("session"),
            rec.get("turn"))


class TurnsWriter:
    """Append-only writer for ``turns.jsonl``.

    Every record is validated first, must carry this run's id, and must not
    repeat a (hw, config, rep, workspace, session, turn) already in the file.
    Each line is flushed and fsynced, so a crash mid-run loses at most the
    turn being written.  Existing lines (a resumed run) are read once on open
    to seed the duplicate check; a corrupt existing line is an error rather
    than something to append past.
    """

    FILE_NAME = "turns.jsonl"

    def __init__(self, run_dir: str | os.PathLike, run_id: str):
        if not is_run_id(run_id):
            raise ResultsError(f"not a run id: {run_id!r}")
        self.run_dir = Path(run_dir)
        if not self.run_dir.is_dir():
            raise ResultsError(f"run folder does not exist: {self.run_dir}")
        self.run_id = run_id
        self.path = self.run_dir / self.FILE_NAME
        self._seen: set = set()
        # Seed the duplicate check from a file that already has turns in it.
        if self.path.exists():
            for rec in load_turns(self.path):
                if rec.get("run_id") != run_id:
                    raise ResultsError(f"{self.path}: holds turns of run {rec.get('run_id')!r}, not {run_id!r}")
                self._seen.add(_turn_identity(rec))

    def append(self, rec: dict) -> None:
        """Validate ``rec`` and append it as one JSON line; ResultsError on any mismatch."""
        validate_turn(rec)
        if rec["run_id"] != self.run_id:
            raise ResultsError(f"turn.run_id {rec['run_id']!r} does not match the writer's run {self.run_id!r}")
        ident = _turn_identity(rec)
        if ident in self._seen:
            raise ResultsError(f"duplicate turn {ident!r}: turns.jsonl is append-only, one record per turn")
        # ensure_ascii keeps the file 7-bit clean; the answer's characters
        # survive as \\u escapes and load back unchanged.
        line = json.dumps(rec, ensure_ascii=True, sort_keys=False, allow_nan=False)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._seen.add(ident)

    def __len__(self) -> int:
        return len(self._seen)


def upgrade_turn(rec):
    """Bring a turn record read from disk up to the current schema; returns the same object.

    Only keys listed in SPECULATION_ADDED_DEFAULTS are filled in, and only when
    the record's speculation block is an object that lacks them: a record
    written before those keys existed.  A present key is never touched, so a
    wrong value still fails validation.  Anything that is not a record with a
    speculation object is returned unchanged for validate_turn to report.
    """
    if not isinstance(rec, dict):
        return rec
    spec = rec.get("speculation")
    if not isinstance(spec, dict):
        return rec
    # -- fill each later-added key with its "not in use" value, keep every present one ---------
    for key, default in SPECULATION_ADDED_DEFAULTS.items():
        if key not in spec:
            spec[key] = default
    return rec


def load_turns(path: str | os.PathLike) -> list[dict]:
    """Read and validate every line of a turns.jsonl file; ResultsError names the bad line.

    Records written before a later-added speculation key existed are read with
    that key's default (upgrade_turn), so they validate like current records.
    """
    p = Path(path)
    out: list[dict] = []
    with open(p, "r", encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue                                  # a trailing blank line is harmless
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise ResultsError(f"{p}:{n}: not valid JSON ({e.msg})") from None
            # -- an older record: the later-added speculation keys take their defaults ----------
            rec = upgrade_turn(rec)
            try:
                validate_turn(rec)
            except ResultsError as e:
                raise ResultsError(f"{p}:{n}: {e}") from None
            out.append(rec)
    return out


# ===========================================================================
# Manifest
# ===========================================================================

MANIFEST_KEYS = ("run_id", "started", "ended", "host", "gpus", "engine_commit", "harness_commit", "model",
                 "server_configs", "matrix", "executed_order", "budget", "preflight")
HOST_KEYS = ("os", "cpu", "ram_gib")
GPU_KEYS = ("index", "name", "vram_mib", "power_limit_w", "driver", "pcie_gen", "pcie_width")


def validate_manifest(m) -> None:
    """Check a manifest dict has every field the contract asks for; ResultsError lists the gaps.

    ``ended`` may be null while the run is still going (the manifest is written
    at the start and rewritten at the end), every other field is required.
    """
    errors: list[str] = []
    if not isinstance(m, dict):
        raise ResultsError(f"manifest: expected an object, not {type(m).__name__}")
    missing = [k for k in MANIFEST_KEYS if k not in m]
    if missing:
        errors.append(f"manifest: missing key(s) {', '.join(missing)}")
    if "run_id" in m:
        _check(errors, "manifest.run_id", is_run_id(m["run_id"]), f"not a run id: {m['run_id']!r}")
    if "started" in m:
        _check(errors, "manifest.started", isinstance(m["started"], str) and bool(m["started"]),
               "expected an ISO timestamp string")
    if "ended" in m:
        _check(errors, "manifest.ended", m["ended"] is None or isinstance(m["ended"], str),
               "expected an ISO timestamp string or null")
    host = m.get("host")
    if "host" in m:
        if isinstance(host, dict):
            lacking = [k for k in HOST_KEYS if k not in host]
            _check(errors, "manifest.host", not lacking, f"missing {', '.join(lacking)}")
        else:
            errors.append("manifest.host: expected an object")
    gpus = m.get("gpus")
    if "gpus" in m:
        if isinstance(gpus, list) and gpus:
            for i, g in enumerate(gpus):
                if not isinstance(g, dict):
                    errors.append(f"manifest.gpus[{i}]: expected an object")
                    continue
                lacking = [k for k in GPU_KEYS if k not in g]
                _check(errors, f"manifest.gpus[{i}]", not lacking, f"missing {', '.join(lacking)}")
        else:
            errors.append("manifest.gpus: expected a non-empty list")
    model = m.get("model")
    if "model" in m:
        _check(errors, "manifest.model", isinstance(model, dict) and "file" in model and "size_bytes" in model,
               "expected {\"file\": ..., \"size_bytes\": ...}")
    if "server_configs" in m:
        _check(errors, "manifest.server_configs", isinstance(m["server_configs"], dict),
               "expected {hw: full server config}")
    # -- optional (abbench writes it): the effective server config of every (hw, config) ------
    if "server_profiles" in m:
        _check_server_profiles(errors, m["server_profiles"])
    if "executed_order" in m:
        _check(errors, "manifest.executed_order", isinstance(m["executed_order"], list), "expected a list")
    budget = m.get("budget")
    if "budget" in m:
        _check(errors, "manifest.budget", isinstance(budget, dict) and isinstance(budget.get("dropped"), list),
               "expected an object with a \"dropped\" list")
    if errors:
        raise ResultsError("; ".join(errors))


SERVER_PROFILE_ENTRY_KEYS = ("profile", "engine_overlay", "config_file", "config")


def _check_server_profiles(errors: list, sp) -> None:
    """Check manifest.server_profiles: {hw: {config: {"profile", "engine_overlay", "config_file", "config"}}}."""
    where = "manifest.server_profiles"
    if not isinstance(sp, dict):
        errors.append(f"{where}: expected {{hw: {{config: entry}}}}")
        return
    for hw, per_cfg in sp.items():
        if not isinstance(per_cfg, dict):
            errors.append(f"{where}.{hw}: expected {{config: entry}}")
            continue
        for cfg, entry in per_cfg.items():
            at = f"{where}.{hw}.{cfg}"
            if not isinstance(entry, dict):
                errors.append(f"{at}: expected an object")
                continue
            lacking = [k for k in SERVER_PROFILE_ENTRY_KEYS if k not in entry]
            if lacking:
                errors.append(f"{at}: missing {', '.join(lacking)}")
                continue
            _check(errors, f"{at}.profile", entry["profile"] in SERVER_PROFILES,
                   f"unknown profile {entry['profile']!r} (one of {', '.join(SERVER_PROFILES)})")
            _check(errors, f"{at}.engine_overlay", isinstance(entry["engine_overlay"], dict), "expected an object")
            _check(errors, f"{at}.config_file", isinstance(entry["config_file"], str) and bool(entry["config_file"]),
                   "expected the path of the config file the server was started with")
            _check(errors, f"{at}.config", isinstance(entry["config"], dict), "expected the full server config")
            # The recorded overlay must actually be in the recorded config, or the entry contradicts itself.
            if isinstance(entry["engine_overlay"], dict) and isinstance(entry["config"], dict):
                engine = entry["config"].get("engine")
                engine = engine if isinstance(engine, dict) else {}
                off = [k for k, v in entry["engine_overlay"].items() if engine.get(k) != v]
                _check(errors, f"{at}.config", not off, f"engine section lacks the overlay key(s) {', '.join(off)}")


def write_manifest(run_dir: str | os.PathLike, manifest: dict) -> Path:
    """Validate and write ``manifest.json`` atomically (temp file then rename).

    The run writes the manifest at the start (``ended`` null) and again at the
    end; the rename means a reader never sees half a file.
    """
    validate_manifest(manifest)
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise ResultsError(f"run folder does not exist: {run_dir}")
    if manifest["run_id"] != run_dir.name:
        raise ResultsError(f"manifest.run_id {manifest['run_id']!r} does not match folder {run_dir.name!r}")
    path = run_dir / "manifest.json"
    tmp = run_dir / "manifest.json.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def load_manifest(run_dir: str | os.PathLike) -> dict:
    """Read and validate ``manifest.json`` from a run folder."""
    path = Path(run_dir) / "manifest.json"
    try:
        with open(path, "r", encoding="utf-8") as f:
            m = json.load(f)
    except OSError as e:
        raise ResultsError(f"{path}: cannot read ({e.strerror or e})") from None
    except json.JSONDecodeError as e:
        raise ResultsError(f"{path}: not valid JSON ({e.msg})") from None
    validate_manifest(m)
    return m


# ===========================================================================
# power.csv reader (the writer is hygiene.PowerSampler)
# ===========================================================================

POWER_COLUMNS = ("t_ms", "gpu", "power_w", "temp_c", "util_pct", "mem_mib")


def load_power(path: str | os.PathLike) -> list[dict]:
    """Read power.csv into dicts of floats (gpu as int); ResultsError names a malformed row."""
    p = Path(path)
    rows: list[dict] = []
    with open(p, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None or tuple(h.strip() for h in header) != POWER_COLUMNS:
            raise ResultsError(f"{p}: header must be {','.join(POWER_COLUMNS)}, got {header!r}")
        for n, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(POWER_COLUMNS):
                raise ResultsError(f"{p}:{n}: expected {len(POWER_COLUMNS)} fields, got {len(row)}")
            try:
                rec = {k: float(v) for k, v in zip(POWER_COLUMNS, row)}
            except ValueError:
                raise ResultsError(f"{p}:{n}: non-numeric field in {row!r}") from None
            rec["gpu"] = int(rec["gpu"])
            rows.append(rec)
    return rows


# ===========================================================================
# Loader used by the report
# ===========================================================================

def load_run(run_dir: str | os.PathLike) -> dict:
    """Load one run folder: {"run_dir", "manifest", "turns", "power"}.

    The manifest and every turn are validated; power.csv is optional (a run
    without a sampler, or a test run) and comes back as an empty list.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise ResultsError(f"not a run folder: {run_dir}")
    manifest = load_manifest(run_dir)
    turns_path = run_dir / TurnsWriter.FILE_NAME
    turns = load_turns(turns_path) if turns_path.exists() else []
    for i, t in enumerate(turns):
        if t["run_id"] != manifest["run_id"]:
            raise ResultsError(f"{turns_path}: record {i} belongs to run {t['run_id']!r}")
    power_path = run_dir / "power.csv"
    power = load_power(power_path) if power_path.exists() else []
    return {"run_dir": str(run_dir), "manifest": manifest, "turns": turns, "power": power}


# ===========================================================================
# Statistics
# ===========================================================================

def _clean(values: Iterable) -> list[float]:
    """The finite numbers of ``values`` as floats; None and non-numbers are dropped."""
    return [float(v) for v in values if _is_num(v)]


def percentile(values: Iterable, q: float) -> float | None:
    """The q-th percentile (0..100) with linear interpolation between order statistics.

    Same definition as numpy's default ("linear"), so report.py and the
    harness agree to the last digit.  None for an empty input.
    """
    if not _is_num(q) or not 0.0 <= float(q) <= 100.0:
        raise ResultsError(f"percentile: q must be 0..100, not {q!r}")
    xs = sorted(_clean(values))
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    # Rank on a 0..n-1 scale, then interpolate between its two neighbours.
    rank = (len(xs) - 1) * float(q) / 100.0
    lo = math.floor(rank)
    hi = min(lo + 1, len(xs) - 1)
    frac = rank - lo
    return xs[lo] + (xs[hi] - xs[lo]) * frac


def median(values: Iterable) -> float | None:
    """The median (50th percentile, interpolated); None for an empty input."""
    return percentile(values, 50.0)


def summarize(values: Iterable) -> dict:
    """n, mean, median, p5, p95, min and max of the finite values (None fields when empty)."""
    xs = _clean(values)
    if not xs:
        return {"n": 0, "mean": None, "median": None, "p5": None, "p95": None, "min": None, "max": None}
    return {"n": len(xs), "mean": sum(xs) / len(xs), "median": percentile(xs, 50), "p5": percentile(xs, 5),
            "p95": percentile(xs, 95), "min": min(xs), "max": max(xs)}


def token_times(token_ms: Sequence, counts: Sequence | None = None) -> list[float]:
    """Expand chunk arrival times into one arrival time per token.

    ``token_ms[i]`` is when streamed chunk i arrived; ``counts[i]`` is how many
    tokens it carried (default 1 each).  A chunk of k tokens contributes k
    entries at its arrival time: tokens accepted together in one verify window
    really do reach the client together, and pretending otherwise would invent
    a smooth rate the engine never produced.
    """
    if token_ms is None:
        return []
    if counts is not None and len(counts) != len(token_ms):
        raise ResultsError(f"token_times: {len(token_ms)} arrival times but {len(counts)} counts")
    out: list[float] = []
    for i, t in enumerate(token_ms):
        if not _is_num(t):
            raise ResultsError(f"token_times: arrival time {i} is not a number: {t!r}")
        k = 1 if counts is None else counts[i]
        if not _is_int(k) or k < 0:
            raise ResultsError(f"token_times: count {i} must be an integer >= 0, not {k!r}")
        out.extend([float(t)] * k)
    return out


def p5_roll32(token_ms: Sequence, counts: Sequence | None = None, window: int = 32) -> float | None:
    """The 5th percentile of tokens per second over a rolling ``window``-token window.

    Built on the per-token timeline of token_times().  The window ending at
    token j covers the ``window`` token arrivals after token j-window, so its
    rate is ``window / (t[j] - t[j-window])`` in tokens per second (times are
    ms).  A window whose span is zero (every token in it arrived in one burst)
    has no finite rate and is skipped.  None when the answer has fewer than
    ``window + 1`` timed tokens or no window has a positive span.
    """
    if not _is_int(window) or window < 1:
        raise ResultsError(f"p5_roll32: window must be an integer >= 1, not {window!r}")
    ts = token_times(token_ms, counts)
    if len(ts) < window + 1:
        return None
    rates = []
    for j in range(window, len(ts)):
        span_ms = ts[j] - ts[j - window]
        if span_ms > 0:
            rates.append(window * 1000.0 / span_ms)
    if not rates:
        return None
    return percentile(rates, 5.0)
