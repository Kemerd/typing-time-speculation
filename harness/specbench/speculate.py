"""The speculation layer: work done for a user turn while the user is still typing it.

One ``Speculation`` object serves one session (one conversation in one
workspace sandbox).  The benchmark driver feeds it three kinds of events:

    on_session_open()             once, when the session starts
    on_draft(history, draft)      at every debounce fire point while typing
    on_enter(history, final)      when the user presses Enter

and, right after the turn's last request, ``on_turn_end(actual, history)`` to
score it (and, with S1 on and ``history`` given, to read the finished turn
ahead for the next one).

Features (docs/PLAN.md), each switched on its own by ``SpecConfig``:

    S1 ahead      reads the typed draft into the main conversation's slot
                  (POST /v1/ahead/prefill), always the first step of a draft
                  cycle.  Idle-time reads too: at session open the system
                  prompt and tools (build_messages([], "")), and at turn end
                  the finished turn in the form the next request sends it
                  (build_messages(history, "")).  After a warm-up read or a
                  search (the only side requests left) an ahead read of the
                  main conversation always follows, even for an unchanged
                  draft, so with one slot the main conversation is the one in
                  the slot at Enter.
    S2 speculator rides the draft: an ordinary chat request in the MAIN
                  session whose final user message is the draft plus a fixed
                  suffix (a separator line, "this is an unfinished draft, do
                  not answer it, reply with one JSON object", then a compact
                  workspace summary).  It carries the agent's own tools and
                  request parameters, so its prompt extends what the ahead
                  read just put in the slot and the suffix is all it reads.
                  The JSON holds the likely request, intent, files, greps and
                  web searches, each with a confidence.  A finished draft read
                  leaves a checkpoint at the draft's end, so the next ahead
                  read (or the real request) resumes from there: no second
                  conversation, nothing parked.
    S7 rehearse   Prediction++, in place of the speculator: the real request
                  for the draft, sent ahead in the MAIN session as it would be
                  sent at Enter (the same messages, tools and parameters) but
                  as a fork and with its own token cap.  Nothing is appended
                  to the draft, so the run reads nothing the ahead read did
                  not, and its reply is the opening reply the turn would get
                  if Enter came now.  The server takes where that reply routed
                  as the session's prediction (the expert index's lookup by
                  kind of work places it), and the reply's read-only tool
                  calls are run ahead with their exact arguments (S3).
    S3 tool cache predicted read and grep calls run ahead through a read-only
                  Toolbox; results wait in a ToolCache the agent consults
    S4 context    confident files that held still across two speculator
                  updates go into an append-only context block in front of the
                  user message, so their KV is built by the ahead read
    S5 warm-up    throwaway raw completions under "<main>-warm", the lowest
                  priority work: recent diffs, build files and a source sample
                  at session open (only until the first draft arrives), and
                  during a turn at most one read of the low-confidence
                  predicted files per draft cycle, started only when the
                  worker is otherwise idle and no draft is waiting; only
                  expert placement survives them
    web           optional, off by default: a pluggable search function that
                  only ever sees the speculator's derived query
    expert_index  the server's expert index: every chat and ahead request
                  names the workspace as its project (x-basalt-project), and
                  the session's open announces it (POST /v1/project/open) so
                  the server places the project's experts before the first
                  keystroke.  The server's answers (the announce's, and an
                  ahead read's "placement") are recorded per turn.

One draft cycle, in order, on the single worker:

    (a) the ahead read of the draft with the current context block (S1)
    (b) the speculator riding it (or, with S7 on, the rehearsal of the real
        request), when the draft is long enough and changed enough since the
        last run; never once Enter has come, never started while a newer
        draft waits, and cut by a newer draft unless it is already decoding
    (c) tool-cache fills for confident predictions and the context block
        update (no GPU)
    (d) when (c) grew the context block, one more ahead read, so the block and
        the draft are in the slot in their final order (the block precedes the
        draft inside the user message, so this re-reads the draft after the
        block: the price of an accepted file, paid in idle time)

and, afterwards, at most one low-confidence warm-up read (S5) followed by the
ahead read that brings the main conversation back.

Threading model
---------------
All speculative work runs on ONE background worker thread, so at most one
speculative request is in flight at any time.  ``on_draft`` only records the
newest draft and wakes the worker (latest wins: a draft that was replaced
before the worker took it is skipped, and a job whose draft has been replaced
skips its remaining GPU steps).  ``on_enter`` cancels the in-flight request,
waits for the worker to go idle and returns an ``EnterState``.  Between
``on_enter`` and the next draft the worker issues nothing, so the real turn has
the GPU to itself: every step that sends a request first checks that Enter has
not come, and a cancelled stream never connects.  (A session-open job, which
only scans the workspace and runs git, is not waited for.)  Each job writes
only to the turn it was taken in, so one that outlives Enter cannot reach the
next turn's state.

Job order, highest first: the session-open scan, the expert index's
announce, the newest draft, a queued
session-open warm-up read, one idle-time ahead read (session open or turn
end; a newer one replaces a queued one), then the turn's low-confidence
warm-up read.  A draft drops a queued idle-time read and a queued warm-up
read, and makes a running idle-time read the last thing it does, like any
other step of a replaced job: its prompt is a prefix of every draft of the
turn, so letting the read finish keeps its work.  Enter cancels it like any
request in flight.

Determinism
-----------
Given the same events and the same server replies every decision is the same.
The only wall-clock-dependent outcome is cancellation (what was still in flight
when Enter came).  Wall times are measured and reported, never used to decide.

Clients and the agent
---------------------
``client_factory(session_id)`` returns a client for one session id.  The main
id is the agent's own (``agent.client.session_id``); the layer asks for that id
(ahead reads and the speculator go into the conversation's slot) and the id
plus ``"-warm"`` (warm-up reads, S5 only).  For a real ``ChatClient`` the
speculator and warm-up requests are sent by this module's own cancellable
stream reader (``ChatClient.chat`` has no cancel), so Enter can close their
sockets, which the server treats as the client leaving.  Any other client
object (the tests' fakes) must accept ``tools=``, ``cancel=`` and ``abort=`` on
``chat`` and ``cancel=`` on ``raw_complete``; with the expert index on, it
takes a ``project`` attribute and has ``project_open(path, cancel=)``.

The ahead read and the speculator carry the agent's own tool list
(``agent.tools``) and request parameters (``agent.request_params()``), and
their messages come from ``agent.build_messages``, so the ahead body is the
real request's body and the speculator's prompt extends it.  With S3 on,
the layer's ``SpecToolCache`` becomes ``agent.tool_cache`` (when the agent has
none), which ``Agent.run_turn`` consults for read tools.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import select
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Callable

from specbench.agent import CONTEXT_CLOSE, CONTEXT_OPEN
from specbench.client import (CANCEL_POLL_S, CHAT_PATH, PROJECT_HEADER, RAW_PATH, SESSION_HEADER, ChatClient,
                              ChatResult, _error_text, valid_header_value)
from specbench.tools import READ_TOOLS, Toolbox, ToolCache, is_error

try:                                                    # the regex parser: re._parser from 3.11, sre_parse before
    import re._parser as _sre_parse
except ImportError:
    import sre_parse as _sre_parse

# ===========================================================================
# Constants
# ===========================================================================

# Session id suffix of the warm-up reads (S5), appended to the main session id.  The speculator has no
# session of its own: it rides the draft in the main conversation.
WARM_SUFFIX = "-warm"

# Base of the side session ids when the main conversation names no session.
FALLBACK_SESSION = "specbench"

# The error text a cancelled speculative stream carries.
CANCELLED_ERROR = "cancelled by the speculation layer"

# The error text of a speculator run cut by a newer draft before it decoded anything.
SUPERSEDED_ERROR = "superseded by a newer draft before decoding"

# How long a runner gives the session-open work (scan, warm-up reads, the open ahead read) before
# the first keystroke of turn 0: a session is opened up to this long before the user starts typing.
SESSION_OPEN_WAIT_S = 8.0

# ---------------------------------------------------------------------------
# The speculator's suffix.  It follows the draft inside the final user message:
#
#     [<workspace_context> block]  draft text  \n\n  SEPARATOR  \n  INSTRUCTION
#     \n\n  workspace summary  \n\n  recently mentioned files
#
# Everything up to the end of the draft is exactly what the ahead read put in
# the slot, so the speculator request reads only this suffix.  The summary
# comes after the instruction so the main conversation's prefix is untouched.
# ---------------------------------------------------------------------------
SPECULATOR_SEPARATOR = "-------- END OF DRAFT. SPECULATOR REQUEST BELOW, NOT WRITTEN BY THE USER --------"

SPECULATOR_INSTRUCTION = (
    "Everything above this line in this message is an unfinished draft the user is still typing "
    "(files in a <workspace_context> block are only context). Do not answer it, do not act on it, "
    "and do not call tools. Reply with one JSON object only, in this shape:\n"
    '{"likely_request": "the full request you expect the user to send", '
    '"intent": "a few words: question, edit, write, review, ...", "complete": 0.0, '
    '"files": [{"path": "relative/path", "confidence": 0.0}], '
    '"greps": [{"pattern": "a regular expression", "glob": "a file glob or empty", "confidence": 0.0}], '
    '"searches": [{"query": "a web search query", "confidence": 0.0}]}\n'
    "Every confidence is your probability (0 to 1) that the assistant will need that item for the finished "
    "request; \"complete\" is your probability that the draft already says everything. List at most 6 files, "
    "only paths from the workspace summary below, most likely first; at most 3 greps (an empty glob searches "
    "every file); web searches only for facts from outside the workspace, else an empty list. When the draft "
    "is too short to tell, give low confidences and short lists.")

# Kinds of work the worker can be doing at any instant (Speculation._step), for the Enter record.
STEP_AHEAD = "ahead"
STEP_SPECULATOR = "speculator"
STEP_WARM = "warm"
STEP_ANNOUNCE = "announce"     # the expert index's session-open announce (/v1/project/open)

# Kinds of ahead read, as recorded in each ahead call's "kind": a draft's read, and the two idle-time reads.
AHEAD_DRAFT = "draft"
AHEAD_OPEN = "open"            # at session open: the system prompt and tools
AHEAD_TURN_END = "turn_end"    # at turn end: the finished turn, as the next request will send it

# Ahead replies after which the main conversation is back in the slot.  "skipped" means nothing was left
# to read (the server says so when the prompt adds nothing readable), which the caller treats as success.
_AHEAD_RESTORED = ("done", "skipped")

# Directory names that are never read, at any depth (docs/CONTRACT.md deny list).
_DENY_DIRS = frozenset({".ssh", ".aws", ".gnupg", ".git"})

# Build-system and project files named exactly like this count as build/config files.
_BUILD_NAMES = frozenset({
    "cmakelists.txt", "cmakepresets.json", "makefile", "gnumakefile", "meson.build", "build", "build.bazel",
    "workspace", "build.gradle", "build.gradle.kts", "settings.gradle", "pom.xml", "cargo.toml",
    "pyproject.toml", "setup.py", "setup.cfg", "tox.ini", "noxfile.py", "package.json", "tsconfig.json",
    "go.mod", "gemfile", "dockerfile", "rust-toolchain.toml", "rustfmt.toml", ".clang-format",
    ".clang-tidy", ".editorconfig", "conftest.py",
})

# File suffixes that mark a configuration file.
_CONFIG_SUFFIXES = frozenset({".toml", ".ini", ".cfg", ".yaml", ".yml", ".cmake"})

# Contract feature table (docs/CONTRACT.md, "Configs").  B0C has no feature on; it differs from B0
# only in the server it runs on (results.CONFIG_SERVER_PROFILE), so the two measure the server change.
NAMED_CONFIGS = {
    "B0": {},
    "B0C": {},
    "S1": {"ahead": True},
    "S23": {"speculator": True, "tool_cache": True},
    "S5": {"warmup": True},
    "S123": {"ahead": True, "speculator": True, "tool_cache": True},
    "FULL": {"ahead": True, "speculator": True, "tool_cache": True, "context": True, "warmup": True},
    # Read-ahead with expert warm-up and no prediction: the pair on its own.
    "S15": {"ahead": True, "warmup": True},
    # Read-ahead with the server's expert index.  The two differ only in how the cell's index starts
    # (results.EXPERT_INDEX_CONFIGS): learned from the cell's own requests, or built by the indexer first.
    "S16": {"ahead": True, "expert_index": True},
    "S16I": {"ahead": True, "expert_index": True},
    # The index with its per-file lookup (results.INDEX_FILES_CONFIGS), learned in the cell: under read-ahead
    # alone, and under read-ahead with prediction and the tool cache.
    "S16F": {"ahead": True, "expert_index": True},
    "S123F": {"ahead": True, "speculator": True, "tool_cache": True, "expert_index": True},
    # The same two with the index's lookup by kind of work in place of the per-file one (results.INDEX_KINDS_CONFIGS).
    "S16K": {"ahead": True, "expert_index": True},
    "S123K": {"ahead": True, "speculator": True, "tool_cache": True, "expert_index": True},
    # Prediction++ in place of the speculator: the real request for the draft, run ahead as a fork, with the tool
    # cache.  Without the index, and with its lookup by kind of work (which places where the rehearsed reply routed).
    "S137": {"ahead": True, "rehearse": True, "tool_cache": True},
    "S137K": {"ahead": True, "rehearse": True, "tool_cache": True, "expert_index": True},
}

# The server's answers to a session-open announce (/v1/project/open) and to an ahead read that placed
# experts (its "placement"): the statuses that are a lookup, and those that moved or stopped experts.
_INDEX_LOOKUP = ("placed", "stopped", "kept", "no_index")
_INDEX_PLACED = ("placed", "stopped")

# The JSON schema the server's grammar holds the speculator's reply to.  The
# server takes response_format {"type": "json_schema", ...} on the chat path
# (serve/api/structured.py); "strict": true makes the engine enforce it even
# when the server's grammar option is off (serve/api/grammar.py).
SPECULATOR_SCHEMA = {
    "type": "object",
    "properties": {
        "likely_request": {"type": "string"},
        "intent": {"type": "string"},
        "complete": {"type": "number"},
        "files": {"type": "array", "items": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "confidence": {"type": "number"}},
            "required": ["path", "confidence"], "additionalProperties": False}},
        "greps": {"type": "array", "items": {
            "type": "object",
            "properties": {"pattern": {"type": "string"}, "glob": {"type": "string"},
                           "confidence": {"type": "number"}},
            "required": ["pattern", "glob", "confidence"], "additionalProperties": False}},
        "searches": {"type": "array", "items": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "confidence": {"type": "number"}},
            "required": ["query", "confidence"], "additionalProperties": False}},
    },
    "required": ["likely_request", "intent", "complete", "files", "greps", "searches"],
    "additionalProperties": False,
}

SPECULATOR_RESPONSE_FORMAT = {"type": "json_schema",
                              "json_schema": {"name": "speculation", "strict": True, "schema": SPECULATOR_SCHEMA}}

# Opening of the context block: what the model is told about the files in it.
CONTEXT_HEADER = ("Workspace files the assistant may need for the request below. Each file is given in full, "
                  "exactly as it is on disk now; there is no need to read these files again.\n")

# Parse limits for the speculator's reply (anything longer is malformed).
_MAX_ITEMS = 16
_MAX_TEXT = 400


# ===========================================================================
# Configuration
# ===========================================================================

@dataclass
class SpecConfig:
    """Feature switches and limits of the speculation layer.

    Every feature defaults to off; ``SpecConfig.named("FULL")`` gives the
    contract's named configs.  ``request_params`` must equal the parameters
    the agent sends with its real chat request (sampling, seed,
    chat_template_kwargs, max_tokens), because the ahead read carries exactly
    that body.
    """

    # -- feature switches ---------------------------------------------------
    ahead: bool = False                 # S1
    speculator: bool = False            # S2
    tool_cache: bool = False            # S3
    context: bool = False               # S4
    warmup: bool = False                # S5
    web: bool = False                   # optional web-search hook
    # The server's expert index: every chat and ahead request names the workspace as its project, and the
    # session's open announces it so the server places the project's experts before the first keystroke.
    expert_index: bool = False
    # S7, Prediction++: the real request for the draft is sent ahead as a fork, in place of the speculator's
    # list of guesses (the two cannot both be on: one prediction request rides a draft).
    rehearse: bool = False

    # -- S1 ahead prefill -----------------------------------------------------
    min_new_chars: int = 8              # skip an ahead read unless the draft gained this many characters
    request_params: dict = field(default_factory=dict)   # used only when the agent has no request_params()

    # -- S2 speculator --------------------------------------------------------
    # The speculator sends the agent's own request parameters (sampling, seed, thinking switch) so its
    # prompt renders exactly like the ahead read's; only max_tokens and response_format differ.
    min_chars: int = 12                 # no speculator run for a shorter draft
    spec_min_new_chars: int = 24        # and none until the draft changed this much since the last run
    speculator_max_tokens: int = 256    # the JSON reply's cap: decode time is the run's main cost
    summary_max_files: int = 120        # file-tree lines in the workspace summary
    summary_max_chars: int = 3000       # cap on the whole summary: it is re-read on every run
    recent_files: int = 10              # recently mentioned files listed per turn

    # -- S7 rehearsal -----------------------------------------------------------
    # A rehearsal runs under the speculator's rules (min_chars, spec_min_new_chars) and sends the agent's own
    # request parameters.  Its cap is the smaller of this and the request's own max_tokens, so a long reply
    # costs no more decode time than a speculator run; 0 leaves the request's own cap in force.
    rehearse_max_tokens: int = 256

    # -- S3 read-only tool cache ----------------------------------------------
    cache_threshold: float = 0.5        # predictions at or above this are read ahead

    # -- S4 predicted context ---------------------------------------------------
    context_threshold: float = 0.8      # and held this across two consecutive updates
    context_budget_tokens: int = 6000
    chars_per_token: float = 3.5

    # -- S5 warm-up ---------------------------------------------------------------
    warm_min_confidence: float = 0.15   # low-confidence band: [warm_min_confidence, cache_threshold)
    warm_max_tokens: int = 32
    warm_text_chars: int = 8000         # cap per text (one diff, one file)
    warm_request_chars: int = 8000      # one warm read is at most this long, so each read is bounded
    warm_open_total_chars: int = 48000  # everything read at session open (a few reads, inside the open wait)
    warm_sample_files: int = 8          # source files sampled at session open
    warm_sample_per_ext: int = 2

    # -- speculative read caps (docs/CONTRACT.md) -------------------------------
    file_cap_bytes: int = 64 * 1024
    turn_cap_bytes: int = 256 * 1024

    # -- web hook -------------------------------------------------------------------
    web_threshold: float = 0.8
    web_max_per_turn: int = 3

    # -- enter --------------------------------------------------------------------
    enter_wait_s: float = 30.0          # upper bound on waiting for the worker at enter

    def __post_init__(self):
        problems = self.problems()
        if problems:
            raise ValueError("SpecConfig: " + "; ".join(problems))

    def problems(self) -> list:
        """Every invalid field, as text (empty when the config is usable)."""
        out = []
        # -- switches are real booleans --------------------------------------
        for name in ("ahead", "speculator", "tool_cache", "context", "warmup", "web", "expert_index", "rehearse"):
            if not isinstance(getattr(self, name), bool):
                out.append(f"{name} must be true or false")
        # -- one prediction request rides a draft: the speculator's guesses or the rehearsal, not both --
        if self.speculator is True and self.rehearse is True:
            out.append("speculator and rehearse cannot both be on")
        # -- positive integers -----------------------------------------------
        for name in ("min_new_chars", "min_chars", "spec_min_new_chars", "speculator_max_tokens",
                     "rehearse_max_tokens",
                     "summary_max_files", "summary_max_chars", "recent_files",
                     "context_budget_tokens", "warm_max_tokens", "warm_text_chars", "warm_request_chars",
                     "warm_open_total_chars", "warm_sample_files", "warm_sample_per_ext", "file_cap_bytes",
                     "turn_cap_bytes", "web_max_per_turn"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                out.append(f"{name} must be an integer >= 0, not {v!r}")
        # -- fractions -----------------------------------------------------------
        for name in ("cache_threshold", "context_threshold", "warm_min_confidence", "web_threshold"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0:
                out.append(f"{name} must be a number from 0 to 1, not {v!r}")
        # -- positive reals ------------------------------------------------------
        for name in ("chars_per_token", "enter_wait_s"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0 or not math.isfinite(v):
                out.append(f"{name} must be a positive number, not {v!r}")
        # -- the speculator needs room for at least a minimal JSON object ----------
        if isinstance(self.speculator_max_tokens, int) and not isinstance(self.speculator_max_tokens, bool) \
                and 0 <= self.speculator_max_tokens < 16:
            out.append(f"speculator_max_tokens must be at least 16, not {self.speculator_max_tokens}")
        # -- parameter dicts -------------------------------------------------------
        v = self.request_params
        if not isinstance(v, dict):
            out.append("request_params must be an object")
        elif any(k in v for k in ("model", "messages", "stream", "stream_options", "tools", "prompt")):
            out.append("request_params may not set model, messages, stream, stream_options, tools or prompt")
        return out

    @classmethod
    def named(cls, name: str, **overrides) -> "SpecConfig":
        """One of the contract's named configs (NAMED_CONFIGS), with optional overrides."""
        if name not in NAMED_CONFIGS:
            raise ValueError(f"unknown config {name!r} (one of {', '.join(NAMED_CONFIGS)})")
        return cls(**{**NAMED_CONFIGS[name], **overrides})

    @classmethod
    def from_dict(cls, obj: dict) -> "SpecConfig":
        """A config from a JSON object; unknown keys are an error, not ignored."""
        if not isinstance(obj, dict):
            raise ValueError("SpecConfig.from_dict: expected an object")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(obj) - known)
        if unknown:
            raise ValueError(f"SpecConfig: unknown key(s) {', '.join(unknown)}")
        return cls(**obj)

    def any_on(self) -> bool:
        """True when at least one feature can issue work."""
        return self.ahead or self.speculator or self.rehearse or self.warmup or self.expert_index


# ===========================================================================
# Paths: normalisation, deny list, workspace confinement
# ===========================================================================

def is_denied(rel: str) -> bool:
    """True for a path the speculative layer must never read (docs/CONTRACT.md deny list).

    Checked on every component, case-insensitively: ``.env*``, ``*.pem``,
    ``*.key``, ``id_*``, ``*secret*``, ``*credential*``, and anything under
    ``.ssh/``, ``.aws/``, ``.gnupg/`` or ``.git/``.
    """
    if not isinstance(rel, str):
        return True
    for part in rel.replace("\\", "/").split("/"):
        low = part.lower()
        if not low:
            continue
        if low in _DENY_DIRS:
            return True
        if low.startswith(".env") or low.endswith(".pem") or low.endswith(".key") or low.startswith("id_"):
            return True
        if "secret" in low or "credential" in low:
            return True
    return False


def normalize_rel(path) -> str | None:
    """A workspace-relative path in canonical form ("a/b.c"), or None when it is not one.

    Rejects non-strings, empty paths, absolute paths, drive letters, NUL and
    any ``..`` component.  Backslashes become slashes and leading ``./`` goes.
    """
    if not isinstance(path, str):
        return None
    p = path.strip().replace("\\", "/")
    if not p or "\x00" in p or len(p) > 1024:
        return None
    while p.startswith("./"):
        p = p[2:]
    if p.startswith("/") or ":" in p:
        return None                                # absolute, drive letter or URL-ish
    parts = [x for x in p.split("/") if x not in ("", ".")]
    if not parts or any(x == ".." for x in parts):
        return None
    return "/".join(parts)


def workspace_file(root: Path, rel) -> tuple[str, Path] | None:
    """(canonical rel, resolved path) for a readable workspace file, or None.

    The path must normalise, pass the deny list, resolve (symlinks included)
    to somewhere under ``root`` and be a regular file.  The resolved target is
    deny-checked too, so a link cannot smuggle a secret in under a harmless name.
    """
    norm = normalize_rel(rel)
    if norm is None or is_denied(norm):
        return None
    try:
        base = root.resolve()
        full = (base / norm).resolve()
        inside = full.relative_to(base).as_posix()
    except (OSError, ValueError, RuntimeError):
        return None                                # escapes the root, or a link loop
    if is_denied(inside):
        return None
    try:
        if not full.is_file():
            return None
    except OSError:
        return None
    return norm, full


def _read_capped(full: Path, cap: int) -> bytes | None:
    """The bytes of a text file no larger than ``cap``; None for big, binary or unreadable files."""
    try:
        if full.stat().st_size > cap:
            return None
        data = full.read_bytes()
    except OSError:
        return None
    if len(data) > cap or b"\x00" in data[:4096]:
        return None
    return data


def _sha256(data: bytes) -> str:
    """Hex sha256 of a byte string."""
    return hashlib.sha256(data).hexdigest()


# ===========================================================================
# Workspace facts: file list, build files, git, history mentions
# ===========================================================================

def scan_workspace(root: Path) -> list:
    """Every readable workspace file as (rel, size), sorted by path.

    Denied directories are pruned during the walk, symlinks are not followed
    into directories, and a file whose real location leaves the root is left out.
    """
    out = []
    try:
        base = root.resolve()
    except OSError:
        return out
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        # -- prune denied directories in place, in a fixed order -----------
        dirnames[:] = sorted(d for d in dirnames if not is_denied(d))
        for name in sorted(filenames):
            full = Path(dirpath) / name
            try:
                rel = full.relative_to(base).as_posix()
            except ValueError:
                continue
            hit = workspace_file(base, rel)
            if hit is None:
                continue
            try:
                size = hit[1].stat().st_size
            except OSError:
                continue
            out.append((rel, size))
    out.sort()
    return out


def is_build_file(rel: str) -> bool:
    """True for a build-system, project or configuration file (by name or suffix)."""
    name = rel.rsplit("/", 1)[-1].lower()
    if name in _BUILD_NAMES:
        return True
    if name.startswith("requirements") and name.endswith(".txt"):
        return True
    return Path(name).suffix in _CONFIG_SUFFIXES


def _git_read(root: Path, args: list, timeout: float = 20.0) -> str | None:
    """Output of a read-only git command in ``root``, or None (no repo, no git, failure).

    Only log-style commands are passed here.  Optional locks are off, the
    pager, colour, external diff and textconv are off, so nothing the user's
    configuration says can make the command write or run a helper.
    """
    if not (root / ".git").exists():
        return None
    env = dict(os.environ)
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_TERMINAL_PROMPT"] = "0"
    for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY"):
        env.pop(k, None)
    try:
        # core.quotePath=false keeps non-ASCII names as plain UTF-8; names with control characters,
        # quotes or backslashes still come back C-quoted, which _git_unquote() decodes.
        cp = subprocess.run(["git", "-C", str(root), "--no-pager", "-c", "core.quotePath=false", *args], env=env,
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if cp.returncode != 0:
        return None
    return cp.stdout.decode("utf-8", errors="replace")


# Single-character escapes of git's C-style path quoting (quote.c, sq_quote / quote_c_style).
_C_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, '"': 34, "\\": 92}


def _git_unquote(text) -> str | None:
    """A path as git printed it: plain text unchanged, a C-quoted ``"..."`` decoded; None when malformed.

    git quotes a path that holds control characters, a double quote or a
    backslash (and, without core.quotePath=false, any non-ASCII byte) as a C
    string with octal escapes for raw bytes.  Anything that does not decode
    cleanly comes back as None so the caller can drop it (fail closed).
    """
    if not isinstance(text, str) or not text:
        return None
    if not text.startswith('"'):
        return text
    if len(text) < 2 or not text.endswith('"'):
        return None
    body, out, i = text[1:-1], bytearray(), 0
    while i < len(body):
        c = body[i]
        # -- an unescaped quote inside means this is not one quoted string ------
        if c == '"':
            return None
        if c != "\\":
            out += c.encode("utf-8")
            i += 1
            continue
        # -- an escape: one letter, or three octal digits for one raw byte --------
        nxt = body[i + 1:i + 2]
        if nxt in _C_ESCAPES:
            out.append(_C_ESCAPES[nxt])
            i += 2
            continue
        digits = body[i + 1:i + 4]
        if len(digits) == 3 and all(ch in "01234567" for ch in digits) and int(digits, 8) <= 255:
            out.append(int(digits, 8))
            i += 4
            continue
        return None
    # Bytes that are not UTF-8 become U+FFFD; the name's shape (a ".pem" suffix) stays visible.
    return out.decode("utf-8", errors="replace")


def _split_quoted(text: str) -> tuple[str, str] | None:
    """Split ``"<quoted>" <rest>`` after its first quoted string; None when there is no closing quote."""
    i = 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == '"':
            rest = text[i + 1:]
            return (text[:i + 1], rest[1:]) if rest.startswith(" ") else None
        i += 1
    return None


def diff_header_paths(header: str) -> tuple[str, str] | None:
    """The (old, new) paths of a ``diff --git`` header body, or None when it cannot be split for sure.

    The log runs with ``--no-renames`` and explicit ``a/`` and ``b/`` prefixes,
    so both sides name the same path: ``a/P b/P`` unquoted, or two C-quoted
    strings.  A plain header is accepted only when it is exactly that shape
    (a path holding " b/" is then still split right); anything else is None.
    """
    if not isinstance(header, str) or not header:
        return None
    if header.startswith('"'):
        # -- both sides quoted: decode each, then strip the prefixes ---------------
        parts = _split_quoted(header)
        # Without renames both sides are the same path, so git quotes both or neither.
        if parts is None or not parts[1].startswith('"'):
            return None
        a, b = _git_unquote(parts[0]), _git_unquote(parts[1])
        if a is None or b is None or not a.startswith("a/") or not b.startswith("b/"):
            return None
        return a[2:], b[2:]
    # -- plain: "a/" + P + " b/" + P, so P's length follows from the header's ----------
    if (len(header) - 5) % 2 or len(header) < 7:
        return None
    path = header[2:2 + (len(header) - 5) // 2]
    if header != f"a/{path} b/{path}":
        return None
    return path, path


def recent_commits(root: Path, n: int = 3) -> list:
    """The last ``n`` commits as {"subject", "paths"} (denied or unreadable paths dropped), newest first."""
    text = _git_read(root, ["log", f"-{n}", "--no-color", "--no-renames", "--name-only", "--format=%x1e%s"])
    if not text:
        return []
    out = []
    for block in text.split("\x1e"):
        lines = [ln.strip() for ln in block.strip("\n").splitlines()]
        if not lines or not lines[0]:
            continue
        # -- quoted names are decoded first, so the deny list sees the real name ----------
        names = [_git_unquote(p) for p in lines[1:] if p]
        paths = [p for p in names if p and normalize_rel(p) and not is_denied(p)]
        out.append({"subject": lines[0][:200], "paths": paths})
    return out


def recent_diffs(root: Path, n: int = 3) -> list:
    """The patches of the last ``n`` commits as {"subject", "diff"}, newest first.

    File sections whose path is on the deny list are cut out of each patch, and
    so is any section whose header cannot be parsed for sure (fail closed).
    """
    text = _git_read(root, ["log", f"-{n}", "-p", "--no-color", "--no-ext-diff", "--no-textconv", "--no-renames",
                            "--src-prefix=a/", "--dst-prefix=b/", "--format=%x1e%s"])
    if not text:
        return []
    out = []
    for block in text.split("\x1e"):
        block = block.strip("\n")
        if not block:
            continue
        subject, _, body = block.partition("\n")
        # -- split the patch into per-file sections and drop denied or unparsable ones -----
        kept, section, keep = [], [], True
        for line in body.splitlines(keepends=True):
            if line.startswith("diff --git "):
                if section and keep:
                    kept.append("".join(section))
                section = [line]
                paths = diff_header_paths(line[len("diff --git "):].rstrip("\r\n"))
                keep = paths is not None and not (is_denied(paths[0]) or is_denied(paths[1]))
            else:
                section.append(line)
        if section and keep:
            kept.append("".join(section))
        out.append({"subject": subject.strip()[:200], "diff": "".join(kept).strip("\n")})
    return out


def _message_text(msg) -> str:
    """All the text of one chat message: content (string or parts) plus tool-call arguments."""
    if not isinstance(msg, dict):
        return ""
    parts = []
    content = msg.get("content")
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        for p in content:
            if isinstance(p, dict) and isinstance(p.get("text"), str):
                parts.append(p["text"])
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
            parts.append(fn["arguments"])
    return "\n".join(parts)


def strip_context_block(text: str) -> str:
    """The user's own words of a user message: a leading ``<workspace_context>`` block (S4) cut off.

    Agent.user_content puts the predicted-context block first in the user
    message it sends and keeps in the history; the files in it were chosen by
    the speculator, not named by the user, so hints must not read them.
    """
    if not isinstance(text, str) or not text.startswith(CONTEXT_OPEN):
        return text if isinstance(text, str) else ""
    end = text.find(CONTEXT_CLOSE)
    if end < 0:
        return ""                                   # an unterminated block: nothing of it is the user's
    rest = text[end + len(CONTEXT_CLOSE):]
    return rest[2:] if rest.startswith("\n\n") else rest.lstrip("\n")


def _own_text(msg) -> str:
    """A message's text for hints: everything for assistant and tool messages, the user's own words for user ones."""
    text = _message_text(msg)
    if isinstance(msg, dict) and msg.get("role") == "user":
        text = strip_context_block(text)
    return text


def recent_files(history, files: list, limit: int) -> list:
    """Workspace files mentioned in the history, newest mention first, at most ``limit``.

    A file counts as mentioned when its relative path appears in a message, or
    its base name appears as a whole word and no other file shares that name.
    A user message's context block is not a mention (see strip_context_block).
    """
    if not isinstance(history, list) or not files or limit <= 0:
        return []
    rels = [r for r, _ in files]
    # -- unique base names, for mentions like "watcher.cpp" -----------------
    by_name: dict = {}
    for r in rels:
        by_name.setdefault(r.rsplit("/", 1)[-1], []).append(r)
    unique = {name: rs[0] for name, rs in by_name.items() if len(rs) == 1}
    found: list = []
    for msg in reversed(history):
        text = _own_text(msg)
        if not text:
            continue
        hits = []
        for r in rels:
            at = text.find(r)
            if at >= 0:
                hits.append((at, r))
        for name, r in unique.items():
            m = re.search(r"(?<![\w./-])" + re.escape(name) + r"(?![\w-])", text)
            if m:
                hits.append((m.start(), r))
        # -- within a message, order by first position, then path ------------
        for _, r in sorted(hits):
            if r not in found:
                found.append(r)
            if len(found) >= limit:
                return found
    return found


def build_summary(files: list, commits: list, max_files: int, max_chars: int | None = None) -> str:
    """The compact, session-stable workspace summary the speculator reads.

    File tree with sizes, the build and config file names, and the last three
    commit subjects with the paths they changed.  Byte-identical for the same
    inputs, so the speculator's suffix is the same text on every run.

    ``max_chars`` caps the whole text (the suffix is re-read on every
    speculator run, so its size is paid each time).  The tail (build files and
    commits) is cut to fit first only when it alone is too long; the file tree
    then takes whatever room is left, in path order, and says how many files it
    left out.
    """
    files = files if isinstance(files, list) else []
    commits = commits if isinstance(commits, list) else []
    max_files = max(0, int(max_files)) if isinstance(max_files, int) else 0
    # -- the tail: build/config files and the last commits -------------------------
    builds = [rel for rel, _ in files if is_build_file(rel)]
    tail = ["", "Build and config files: " + (", ".join(builds) if builds else "none"), "",
            "Last commits, newest first:"]
    if commits:
        for c in commits:
            paths = c.get("paths") if isinstance(c, dict) else None
            subject = c.get("subject", "") if isinstance(c, dict) else ""
            tail.append(f"  - {subject}: " + (", ".join(paths) if paths else "(no files)"))
    else:
        tail.append("  (no git history)")
    head = ["# Workspace", "", "File tree (path, size in bytes):"]
    tail_text = "\n".join(tail)
    # -- no cap: the tree up to max_files, as before ---------------------------------
    cap = max_chars if isinstance(max_chars, int) and not isinstance(max_chars, bool) and max_chars > 0 else None
    if cap is not None and len("\n".join(head)) + len(tail_text) + 1 > cap // 2:
        # The tail alone would crowd out the tree: keep at most half the cap for it.
        tail_text = tail_text[:cap // 2].rstrip()
    lines = list(head)
    used = len("\n".join(head)) + 1 + len(tail_text)
    shown = 0
    for rel, size in files[:max_files]:
        line = f"  {rel} {size}"
        # Room for this line plus a possible "(and N more files)" note.
        if cap is not None and used + len(line) + 1 + 32 > cap:
            break
        lines.append(line)
        used += len(line) + 1
        shown += 1
    if len(files) > shown:
        lines.append(f"  (and {len(files) - shown} more files)")
    text = "\n".join(lines) + "\n" + tail_text
    return text[:cap] if cap is not None else text


# ===========================================================================
# The speculator's reply
# ===========================================================================

def _confidence(v) -> float | None:
    """A confidence clamped to 0..1, or None when ``v`` is not a finite number."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    if not math.isfinite(v):
        return None
    return min(1.0, max(0.0, v))


def _short_text(v) -> str:
    """A string field, stripped and capped; anything else becomes ''."""
    return v.strip()[:_MAX_TEXT] if isinstance(v, str) else ""


def _safe_glob(v) -> str | None:
    """A grep glob that stays inside the workspace ('' means every file), or None."""
    if not isinstance(v, str):
        return None
    g = v.strip().replace("\\", "/")
    if not g:
        return ""
    if len(g) > 200 or "\x00" in g or g.startswith("/") or ":" in g:
        return None
    if any(part == ".." for part in g.split("/")) or is_denied(g.replace("*", "x")):
        return None
    return g


def parse_prediction(text, root: Path) -> dict | None:
    """Parse the speculator's reply into a prediction, or None when it is not usable JSON.

    Tolerates text around the object (a fence, a stray word).  Every item is
    checked on its own: a file must be a readable, non-denied file inside the
    workspace; a grep pattern must compile; confidences are clamped to 0..1.
    Bad items are dropped and counted in ``dropped``.  Files come out sorted
    by confidence (highest first), then path, so the order is deterministic.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    dropped = 0

    # -- files: inside the workspace, deduplicated at their best confidence --
    best: dict = {}
    raw_files = obj.get("files") if isinstance(obj.get("files"), list) else []
    for item in raw_files[:_MAX_ITEMS * 2]:
        conf = _confidence(item.get("confidence")) if isinstance(item, dict) else None
        hit = workspace_file(root, item.get("path")) if isinstance(item, dict) else None
        if conf is None or hit is None:
            dropped += 1
            continue
        rel = hit[0]
        best[rel] = max(conf, best.get(rel, 0.0))
    files = [{"path": p, "confidence": c} for p, c in sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))]

    # -- greps: compiling pattern, a glob that stays inside ------------------
    greps, seen = [], set()
    raw_greps = obj.get("greps") if isinstance(obj.get("greps"), list) else []
    for item in raw_greps[:_MAX_ITEMS]:
        if not isinstance(item, dict):
            dropped += 1
            continue
        conf, pattern, glob = _confidence(item.get("confidence")), item.get("pattern"), _safe_glob(item.get("glob", ""))
        ok = conf is not None and glob is not None and isinstance(pattern, str) and 0 < len(pattern.strip()) <= 200
        if ok:
            try:
                re.compile(pattern)
            except re.error:
                ok = False
        # A pattern that can backtrack catastrophically would hold the GIL in the worker's grep.
        if ok and risky_regex(pattern):
            ok = False
        if not ok or (pattern, glob) in seen:
            dropped += 1
            continue
        seen.add((pattern, glob))
        greps.append({"pattern": pattern, "glob": glob, "confidence": conf})
    greps.sort(key=lambda g: (-g["confidence"], g["pattern"], g["glob"]))

    # -- searches: plain queries ------------------------------------------------
    searches, seen_q = [], set()
    raw_searches = obj.get("searches") if isinstance(obj.get("searches"), list) else []
    for item in raw_searches[:_MAX_ITEMS]:
        conf = _confidence(item.get("confidence")) if isinstance(item, dict) else None
        query = _normalize_query(item.get("query")) if isinstance(item, dict) else ""
        if conf is None or not query or query in seen_q:
            dropped += 1
            continue
        seen_q.add(query)
        searches.append({"query": query, "confidence": conf})
    searches.sort(key=lambda s: (-s["confidence"], s["query"]))

    complete = _confidence(obj.get("complete"))
    return {"likely_request": _short_text(obj.get("likely_request")), "intent": _short_text(obj.get("intent")),
            "complete": 0.0 if complete is None else complete, "files": files, "greps": greps,
            "searches": searches, "dropped": dropped}


def _subpatterns(av):
    """Every parsed sub-pattern held (at any depth of tuples and lists) in one regex node's argument."""
    if isinstance(av, _sre_parse.SubPattern):
        yield av
    elif isinstance(av, (tuple, list)):
        for x in av:
            yield from _subpatterns(x)


_REPEAT_OPS = tuple(op for op in (getattr(_sre_parse, n, None) for n in ("MAX_REPEAT", "MIN_REPEAT",
                                                                          "POSSESSIVE_REPEAT")) if op is not None)


def risky_regex(pattern: str) -> bool:
    """True for a pattern that can backtrack catastrophically (or cannot be parsed).

    Python's re keeps the GIL for a whole match, so a speculative grep with
    such a pattern would stall the typing replay and on_enter, not only the
    worker.  Flagged shapes: a repeat inside an unbounded repeat (``(a+)+``,
    ``(\\w+\\s?)*``) and alternatives inside an unbounded repeat
    (``(a|ab)*``).  A false alarm only means one prediction is not prefetched.
    """
    try:
        parsed = _sre_parse.parse(pattern)
    except Exception:
        return True

    def walk(sub, in_unbounded: bool) -> bool:
        for op, av in sub:
            # -- a repeat: nested in an unbounded one is the classic blow-up ----------
            if op in _REPEAT_OPS:
                _lo, hi, body = av
                if in_unbounded and hi > 1:
                    return True
                if walk(body, in_unbounded or hi == _sre_parse.MAXREPEAT):
                    return True
                continue
            # -- alternatives under an unbounded repeat can overlap and backtrack ---------
            if op == _sre_parse.BRANCH and in_unbounded:
                return True
            for child in _subpatterns(av):
                if walk(child, in_unbounded):
                    return True
        return False

    return walk(parsed, False)


def _normalize_query(q) -> str:
    """A web query with collapsed whitespace, capped; '' for anything unusable."""
    if not isinstance(q, str):
        return ""
    return " ".join(q.split())[:200]


# ===========================================================================
# Metrics helpers
# ===========================================================================

def file_precision_recall(predicted, actual) -> dict:
    """Precision and recall of predicted files against the files the real turn read.

    precision = |P and A| / |P| (None when nothing was predicted),
    recall    = |P and A| / |A| (None when the turn read no files).
    Paths are compared in canonical form; invalid entries are ignored.
    """
    p = {n for n in (normalize_rel(x) for x in (predicted or [])) if n}
    a = {n for n in (normalize_rel(x) for x in (actual or [])) if n}
    tp = len(p & a)
    return {"predicted": len(p), "actual": len(a), "true_positives": tp,
            "precision": (tp / len(p)) if p else None, "recall": (tp / len(a)) if a else None}


def common_prefix_len(a: str, b: str) -> int:
    """Length of the longest common prefix of two strings."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def render_context_block(files: list) -> str:
    """The context block for accepted files ({"path", "sha256", "content"}), '' when there are none.

    The agent wraps the block in ``<workspace_context>`` tags
    (Agent.user_content), so the block itself is a header line and the files.
    Appending a file only adds text at the end, so the block for files [A, B]
    is a prefix of the block for [A, B, C]: an ahead read made before the
    append stays a valid token prefix of the real prompt.
    """
    if not files:
        return ""
    parts = [CONTEXT_HEADER]
    for f in files:
        content = f["content"]
        tail = "" if content.endswith("\n") else "\n"
        parts.append(f'<file path="{f["path"]}" sha256="{f["sha256"]}">\n{content}{tail}</file>\n')
    return "".join(parts)


def turn_read_files(turn_result) -> list:
    """The paths a finished turn read: every ``read`` call in ``TurnResult.tool_calls`` (dicts with tool, args)."""
    calls = getattr(turn_result, "tool_calls", None)
    out = []
    for c in calls if isinstance(calls, list) else []:
        if isinstance(c, dict) and c.get("tool") == "read" and isinstance(c.get("args"), dict):
            path = c["args"].get("path")
            if isinstance(path, str):
                out.append(path)
    return out


# ===========================================================================
# Read-only tool cache (S3)
# ===========================================================================

class SpecToolCache(ToolCache):
    """The agent's ``tools.ToolCache`` with the accounting speculation needs.

    Same interface the agent uses (``get(key)`` returns {"result", "ms"} or
    None), plus: every ``get`` is counted as a hit or a miss, each entry
    remembers which speculator run produced it and how often it was hit, and
    ``reset()`` clears entries and counters at the start of a turn.
    Thread-safe (the speculation worker puts, the agent thread gets).
    """

    def __init__(self):
        super().__init__()
        self._meta_lock = threading.Lock()
        self._meta: dict = {}        # key -> {"name", "args", "chars", "ms", "source", "hits"}
        self.hits = 0
        self.misses = 0

    def put(self, key: str, result: str, ms: float, source=None, name: str = "", args: dict | None = None) -> None:
        """Store ``result`` under ``key`` (tools.ToolCache.put) and remember where it came from."""
        super().put(key, result, ms)
        with self._meta_lock:
            self._meta[key] = {"name": str(name), "args": dict(args) if isinstance(args, dict) else {},
                               "chars": len(result), "ms": float(ms), "source": source, "hits": 0}

    def get(self, key) -> dict | None:
        """The entry for ``key`` ({"result", "ms"}) on a hit, None on a miss; both are counted."""
        entry = super().get(key)
        with self._meta_lock:
            if entry is None:
                self.misses += 1
            else:
                self.hits += 1
                if key in self._meta:
                    self._meta[key]["hits"] += 1
        return entry

    def __contains__(self, key) -> bool:
        """True when ``key`` is stored (no hit or miss is counted)."""
        with self._meta_lock:
            return key in self._meta

    def entries(self) -> list:
        """A snapshot of the stored entries (without their result text), in insertion order."""
        with self._meta_lock:
            return [dict(m, key=k, args=dict(m["args"])) for k, m in self._meta.items()]

    def reset(self) -> None:
        """Forget every entry and counter (start of a new turn)."""
        self.clear()
        with self._meta_lock:
            self._meta.clear()
            self.hits = 0
            self.misses = 0


# ===========================================================================
# Cancellable requests
# ===========================================================================

def _sse_post(client: ChatClient, path: str, body: dict, session_id: str | None, cancel: threading.Event,
              result: ChatResult, on_event: Callable[[dict, float], None],
              abort: Callable[[], bool] | None = None) -> None:
    """POST ``body`` and feed each SSE JSON event to ``on_event``; stop at once when ``cancel`` is set.

    The same protocol as ChatClient._stream (HTTP/1.0, the stream ends when
    the server closes it after ``data: [DONE]``), but the waiting thread polls
    the socket every CANCEL_POLL_S and, when ``cancel`` is set, shuts the connection
    down and closes it, which the server treats as the client leaving and
    stops the engine.  Never raises; failures land in ``result.error``.

    ``abort``: asked at every poll while nothing has been decoded yet
    (``result.t_first`` still None).  When it answers True the request is
    dropped the same way, with SUPERSEDED_ERROR: work that is still reading
    its prompt is given up for newer work, a request that already decodes is
    left to finish.
    """
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    head = (f"POST {path} HTTP/1.0\r\nHost: {client.host}:{client.port}\r\n"
            f"Content-Type: application/json\r\nAccept: text/event-stream\r\n"
            f"Content-Length: {len(data)}\r\n")
    if session_id:
        head += f"{SESSION_HEADER}: {session_id}\r\n"
    project = getattr(client, "project", None)
    if project and path == CHAT_PATH:                   # the expert index reads it on the chat path only
        head += f"{PROJECT_HEADER}: {project}\r\n"
    head += "\r\n"
    clock = client.clock
    result.wall_send = time.time()
    result.t_send = clock()
    # -- already cancelled: send nothing (a sent body would reach the server whole) --
    if cancel is not None and cancel.is_set():
        result.error = CANCELLED_ERROR
        result.t_end = result.t_send
        return
    sock = None
    try:
        # -- connect and send the whole request ------------------------------
        sock = socket.create_connection((client.host, client.port), timeout=client.connect_timeout)
        sock.settimeout(client.read_timeout)
        sock.sendall(head.encode("utf-8") + data)
        buf, header_done, done = b"", False, False
        pending: list = []
        pending_t = None
        last_data = clock()
        while not done:
            # -- cancel and timeouts are checked every CANCEL_POLL_S --------------
            if cancel is not None and cancel.is_set():
                result.error = CANCELLED_ERROR
                return
            # -- still reading the prompt: newer work may take its place ---------------
            if abort is not None and result.t_first is None:
                try:
                    stale = bool(abort())
                except Exception:
                    stale = False                          # a broken predicate never cuts a request
                if stale:
                    result.error = SUPERSEDED_ERROR
                    return
            now = clock()
            if now - result.t_send > client.total_timeout:
                result.error = f"request exceeded the total timeout of {client.total_timeout:.0f} s"
                return
            readable, _, _ = select.select([sock], [], [], CANCEL_POLL_S)
            if not readable:
                if clock() - last_data > client.read_timeout:
                    result.error = f"timed out after {client.read_timeout:.0f} s without data"
                    return
                continue
            chunk = sock.recv(65536)
            now = clock()
            if not chunk:
                break                                              # the server closed the stream
            last_data = now
            buf += chunk
            # -- status line and headers, once ------------------------------------
            if not header_done:
                at = buf.find(b"\r\n\r\n")
                if at < 0:
                    if len(buf) > 65536:
                        result.error = "reply headers too long"
                        return
                    continue
                header, buf = buf[:at].decode("latin-1"), buf[at + 4:]
                lines = header.split("\r\n")
                status_parts = lines[0].split(" ", 2)
                try:
                    result.http_status = int(status_parts[1])
                except (IndexError, ValueError):
                    result.error = f"malformed status line {lines[0][:100]!r}"
                    return
                headers = {}
                for ln in lines[1:]:
                    k, _, v = ln.partition(":")
                    headers[k.strip().lower()] = v.strip()
                result.request_id = headers.get("x-request-id")
                if result.http_status != 200:
                    rest = buf
                    while len(rest) < 65536:
                        readable, _, _ = select.select([sock], [], [], 0.5)
                        if not readable:
                            break
                        more = sock.recv(65536)
                        if not more:
                            break
                        rest += more
                    result.error = _error_text(result.http_status, rest)
                    return
                if "text/event-stream" not in headers.get("content-type", "").lower():
                    result.error = f"expected an event stream, got Content-Type {headers.get('content-type') or 'none'}"
                    return
                header_done = True
            # -- complete lines of the event stream ---------------------------------
            while True:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                line, buf = buf[:nl].decode("utf-8", errors="replace").rstrip("\r"), buf[nl + 1:]
                if line.startswith(":"):
                    continue                                       # keep-alive
                if line.startswith("data:"):
                    if not pending:
                        pending_t = now
                    pending.append(line[5:].lstrip(" "))
                    continue
                if line != "" or not pending:
                    continue
                payload, t_evt = "\n".join(pending), pending_t
                pending, pending_t = [], None
                if payload.strip() == "[DONE]":
                    done = True
                    break
                try:
                    obj = json.loads(payload)
                except ValueError:
                    result.error = f"malformed event from the server: {payload[:200]!r}"
                    return
                if isinstance(obj, dict) and obj.get("error") is not None:
                    err = obj["error"]
                    result.error = "server error mid-stream: " + (err.get("message") if isinstance(err, dict)
                                                                  else str(err))
                    return
                if isinstance(obj, dict):
                    on_event(obj, t_evt)
        if not done:
            result.error = "the stream ended without [DONE] (server closed the connection early)"
    except socket.timeout:
        result.error = f"timed out talking to {client.base_url}{path}"
    except ConnectionRefusedError:
        result.error = f"connection refused by {client.base_url} (is the server running?)"
    except OSError as e:
        result.error = f"{type(e).__name__} talking to {client.base_url}{path}: {e}"
    finally:
        result.t_end = clock()
        if sock is not None:
            # Shut both ways first: a cancelled request must look like the client leaving.
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass


def _spec_chat(client, messages: list, tools, max_tokens: int, cancel: threading.Event, params: dict,
               abort: Callable[[], bool] | None = None, keep_calls: bool = False):
    """One cancellable chat request; returns a ChatResult-like object (content, tool_calls, usage, error).

    ``tools`` is the agent's tool list, sent so the prompt renders exactly as
    the main conversation's (the tools sit in the rendered prefix).  ``abort``
    is handed to _sse_post: a request still reading its prompt is dropped when
    it answers True.  Reasoning text is ignored.  A streamed tool call is kept
    only as a marker (``tool_calls``), since the speculator must not call
    tools; with ``keep_calls`` (a rehearsal, whose calls are the point) the
    calls are put together from their pieces as ChatClient.chat does:
    [{"id", "type", "function": {"name", "arguments"}}], in index order.
    """
    if not isinstance(client, ChatClient):
        return client.chat(messages, tools=tools, max_tokens=max_tokens, cancel=cancel, abort=abort, **params)
    result = ChatResult(path=CHAT_PATH)
    try:
        body = client.chat_body(messages, tools, max_tokens, **params)
    except ValueError as e:
        result.error = f"bad request arguments: {e}"
        return result
    merged: dict = {}                                   # index -> the tool call put together so far (keep_calls)

    def on_event(obj: dict, t: float) -> None:
        # The visible answer, any tool call (a wrong turn), usage and the end of the stream matter here.
        if isinstance(obj.get("usage"), dict):
            result.usage = obj["usage"]
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return
        ch = choices[0]
        if ch.get("finish_reason"):
            result.finish_reason = ch["finish_reason"]
        delta = ch.get("delta") if isinstance(ch.get("delta"), dict) else {}
        c = delta.get("content")
        calls = delta.get("tool_calls")
        # -- the first generated piece of any kind marks the start of decoding ------------
        if (isinstance(c, str) and c) or calls:
            if result.t_first is None:
                result.t_first = t
        if isinstance(c, str) and c:
            result.content += c
        if not isinstance(calls, list) or not calls:
            return
        if not keep_calls:
            if not result.tool_calls:
                result.tool_calls = [{"streamed": True}]
            return
        # -- a call arrives in pieces (its id and name once, its arguments as fragments): merge by index --
        for tc in calls:
            if not isinstance(tc, dict):
                continue
            idx = tc.get("index") if isinstance(tc.get("index"), int) else len(merged)
            cur = merged.setdefault(idx, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
            if tc.get("id"):
                cur["id"] = tc["id"]
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            cur["function"]["name"] += fn.get("name") or ""
            cur["function"]["arguments"] += fn.get("arguments") or ""

    _sse_post(client, CHAT_PATH, body, client.session_id, cancel, result, on_event, abort=abort)
    if keep_calls:
        result.tool_calls = [merged[i] for i in sorted(merged)]
    return result


def _warm_raw(client, prompt: str, max_tokens: int, cancel: threading.Event):
    """One cancellable throwaway raw completion (no chat template); returns a ChatResult-like object."""
    if not isinstance(client, ChatClient):
        return client.raw_complete(prompt, max_tokens, cancel=cancel)
    result = ChatResult(path=RAW_PATH)
    body = {"model": client.model, "prompt": prompt, "max_tokens": max_tokens, "stream": True,
            "temperature": 0.0}

    def on_event(obj: dict, t: float) -> None:
        # The generated text is thrown away; only note that it arrived.
        choices = obj.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            text = choices[0].get("text")
            if isinstance(text, str) and text:
                if result.t_first is None:
                    result.t_first = t
                result.content += text

    _sse_post(client, RAW_PATH, body, client.session_id, cancel, result, on_event)
    return result


# ===========================================================================
# Per-turn state and the value on_enter returns
# ===========================================================================

@dataclass
class EnterState:
    """What on_enter hands the agent: the block to put in front of the user message, and a stats snapshot."""

    context_block: str = ""
    context_files: list = field(default_factory=list)    # [{"path", "sha256"}] in block order
    stats: dict = field(default_factory=dict)
    cancelled: str | None = None                          # kind of job cancelled at enter, if any
    waited_ms: float = 0.0                                # how long enter waited for the worker
    wait_timed_out: bool = False


class _Turn:
    """Everything speculation did for one user turn (reset when the next turn starts)."""

    def __init__(self, index: int):
        self.index = index
        self.drafts = 0                 # on_draft calls that queued a draft
        self.drafts_skipped = 0         # drafts replaced before the worker took them
        self.jobs_cut = 0               # jobs that skipped GPU steps because a newer draft came
        # -- S2 ----------------------------------------------------------------
        self.updates: list = []         # parsed predictions, oldest first
        # {"id", "chars", "ms", "status", "error", "prompt_tokens", "reused_tokens", "read_tokens",
        #  "completion_tokens", "ttft_ms", "ahead_left"}: ahead_left is what the ahead read before the
        #  run left in the slot (its reused + read tokens), which reused_tokens should equal.  "kind" is
        #  "speculator" or "rehearsal"; a rehearsal also has "finish" (the reply's finish reason),
        #  "reply_calls" (tool calls in the reply) and "calls" (those of them that can run ahead)
        self.spec_runs: list = []
        self.last_spec_draft: str | None = None
        # -- S1 ----------------------------------------------------------------
        self.ahead_calls: list = []     # {"draft", "block", "files", "status", "prompt_tokens", ...}
        self.ahead_skipped = 0
        self.last_ahead_draft: str | None = None
        self.last_ahead_block: str | None = None
        self.last_ahead_files: list = []
        # -- S3 ----------------------------------------------------------------
        self.tool_calls: list = []      # {"name", "args", "ms", "chars", "source", "stored"}
        # -- S4 ----------------------------------------------------------------
        self.block: list = []           # {"path", "sha256", "content", "sources"}
        self.block_rebuilds = 0
        self.block_over_budget: list = []
        # -- S5 ----------------------------------------------------------------
        self.warm: list = []            # {"kind", "labels", "chars", "ms", "status"}
        self.warmed: set = set()
        # -- web -----------------------------------------------------------------
        self.web: list = []             # {"query", "status", "ms"}
        # -- caps and enter --------------------------------------------------------
        self.bytes_read = 0
        self.entered = False
        self.enter_final: str | None = None
        self.enter_block = ""
        self.enter_files: list = []
        self.enter_wait_ms = 0.0
        self.enter_cancelled: str | None = None
        # -- the main conversation in the slot ---------------------------------------
        # True from the moment a side request (warm-up read, search) goes out until an
        # ahead read of the main conversation is answered: with one slot the side conversation then
        # holds the slot, and the next ahead read must go out even for an unchanged draft.
        self.main_displaced = False
        self.enter_parked = False       # main_displaced frozen at Enter
        # An ahead read was still running when Enter came: the real request had to wait for it to stop.
        self.enter_ahead_in_flight = False
        # -- the expert index --------------------------------------------------------
        # The server's answer to each lookup this turn: the session-open announce and every ahead read
        # that placed experts.  {"source": "open" | "ahead", "status", "level", "moved", "ms", "stopped",
        #  "paths", "root", "client_ms", "error"}
        self.index_events: list = []
        self.score: dict | None = None  # set when the turn is finished and scored
        self.cache_hits = 0             # the cache's counters frozen at that point
        self.cache_misses = 0
        self.context_pointer_hits = 0   # the agent's pointer answers (TurnResult), taken when the turn ends


# ===========================================================================
# The speculation layer
# ===========================================================================

class Speculation:
    """Speculative work for one session.  See the module docstring for the model.

    ``agent`` must provide ``build_messages(history, user_text, context_block)``
    (the one place prompts are assembled); its ``client.session_id`` names the
    main session, ``tools`` and ``request_params()`` give the ahead body, and
    with S3 on its ``tool_cache`` (None or a SpecToolCache) is where prefetched
    results go.  Optional keywords: ``toolbox`` (the read-only Toolbox for S3;
    built from the agent's toolbox settings when omitted), ``tool_cache`` (a
    SpecToolCache to use instead), ``search_fn(query) -> object`` for the web
    hook.
    """

    def __init__(self, cfg: SpecConfig, client_factory, agent, workspace_root, *, toolbox=None,
                 tool_cache: SpecToolCache | None = None, search_fn: Callable | None = None):
        # -- validate inputs ----------------------------------------------------
        if not isinstance(cfg, SpecConfig):
            raise TypeError("cfg: expected a SpecConfig")
        if not callable(client_factory):
            raise TypeError("client_factory: expected a callable taking a session id")
        if agent is None or not callable(getattr(agent, "build_messages", None)):
            raise TypeError("agent: expected an object with build_messages(history, user_text, context_block)")
        if not isinstance(workspace_root, (str, os.PathLike)) or not Path(workspace_root).is_dir():
            raise ValueError(f"workspace_root: not a folder: {workspace_root!r}")
        if tool_cache is not None and not isinstance(tool_cache, SpecToolCache):
            raise TypeError("tool_cache: expected a SpecToolCache or None")
        if search_fn is not None and not callable(search_fn):
            raise TypeError("search_fn: expected a callable taking a query string, or None")
        if cfg.web and search_fn is None:
            raise ValueError("web is on but no search_fn was given")
        if toolbox is not None and not all(callable(getattr(toolbox, a, None)) for a in ("call", "key", "schema")):
            raise TypeError("toolbox: expected a Toolbox (call, key, schema) or None")
        self.cfg = cfg
        self.agent = agent
        self.root = Path(workspace_root).resolve()
        self._factory = client_factory
        self._toolbox = toolbox
        self._search_fn = search_fn

        # -- session ids: the agent's own (ahead reads and the speculator), plus the warm-up reads' ----
        main = getattr(getattr(agent, "client", None), "session_id", None)
        self.main_session = main if isinstance(main, str) and main else None
        base = self.main_session or FALLBACK_SESSION
        self.warm_session = base + WARM_SUFFIX

        # -- the expert index: the workspace is the project every chat and ahead request names ------
        # The agent's own client carries it on the real requests; _client() gives it to every client
        # the factory makes (ahead reads, the speculator).
        self.project: str | None = None
        if cfg.expert_index:
            project = str(self.root)
            if not valid_header_value(project):
                raise ValueError(f"expert_index: the workspace path cannot go out as a header: {project!r}")
            self.project = project
            if getattr(agent, "client", None) is not None:
                agent.client.project = project

        # -- S3: one cache, shared with the agent -----------------------------------
        self.tool_cache = None
        if cfg.tool_cache:
            current = getattr(agent, "tool_cache", None)
            if tool_cache is not None:
                self.tool_cache = tool_cache
            elif isinstance(current, SpecToolCache):
                self.tool_cache = current
            elif current is None:
                self.tool_cache = SpecToolCache()
            else:
                raise ValueError("agent.tool_cache: must be None or a SpecToolCache when tool_cache is on")
            if current is None:
                agent.tool_cache = self.tool_cache                 # Agent.run_turn consults it
            elif current is not self.tool_cache:
                raise ValueError("tool_cache: the agent already holds a different cache")

        # -- worker and its hand-off state, all guarded by _cond -------------
        self._cond = threading.Condition()
        self._thread: threading.Thread | None = None
        self._closing = False
        self._busy = False
        self._job_kind: str | None = None
        self._cancel: threading.Event | None = None
        self._pending = None                 # (seq, history, draft, paste): the newest draft not yet taken
        self._seq = 0
        self._open_pending = False           # the session-open job is queued
        self._announce_pending = False       # the expert index's session-open announce is queued
        self._open_queue: list = []          # session-open warm requests not yet sent
        self._idle_ahead = None              # (kind, history): the idle-time ahead read not yet taken
        # (turn, pred, history, draft, paste): the low-confidence warm-up read a draft cycle left behind,
        # taken only when the worker would otherwise go idle and no draft waits (lowest priority)
        self._turn_warm = None
        self._drafts_seen = 0
        self._in_turn = False                # between on_enter and the next turn: issue nothing
        self._step: str | None = None        # the request the worker is sending now (STEP_*), or None

        # -- session-level facts and counters ----------------------------------
        self._clients: dict = {}
        self._files: list | None = None
        self._summary: str | None = None
        self._tool_args: dict | None = None
        self._ro_turn = -1                   # the turn the read-only toolbox's budget was last reset for
        self._ahead_unavailable = False
        self._cache_unavailable = False
        self._index_unavailable = False      # the server refused the announce: the index is off there
        self._run_ids = 0
        self.web_results: dict = {}          # query -> search result, session-wide (dedupe + cache)
        self.notes: list = []                # one-line facts worth reporting (each recorded once)
        self.open_stats = {"texts": 0, "requests_queued": 0, "requests_sent": 0, "requests_dropped": 0,
                           "chars": 0}
        self.turn_records: list = []         # finished turns' stats, oldest first
        self._t = _Turn(0)

    # =======================================================================
    # Public events
    # =======================================================================

    def on_session_open(self) -> None:
        """Queue the session-open work; returns at once.

        With S2 or S5 on: the workspace scan and the session-open warm-up reads.
        With S1 on: an ahead read of ``agent.build_messages([], "")``, the system
        prompt and tools, so they are in the slot before the first keystroke.
        It is queued behind the warm-up reads, so with one slot it is the last
        session-open request and leaves the main conversation in the slot.
        With the expert index on: the announce (/v1/project/open), which has
        the server place the project's experts; it goes first of the GPU work,
        so the ahead read and the first draft already run on them.
        """
        scan = self.cfg.speculator or self.cfg.warmup
        ahead = self.cfg.ahead and not self._ahead_unavailable
        announce = self.project is not None and not self._index_unavailable
        if not (scan or ahead or announce):
            return                                             # nothing to prepare: stay inert
        with self._cond:
            if self._closing:
                return
            if scan:
                self._open_pending = True
            if announce:
                self._announce_pending = True
            if ahead:
                self._idle_ahead = (AHEAD_OPEN, [])
            self._ensure_worker_locked()
            self._cond.notify_all()

    def on_draft(self, history, draft_text, paste: bool = False) -> None:
        """Record the newest draft and wake the worker; returns at once.

        ``paste`` marks a fire point right after a paste (the ahead read then
        goes out however little the draft grew).  A draft replaced before the
        worker took it is skipped (latest wins).
        """
        if not isinstance(history, list) or not isinstance(draft_text, str) or not draft_text.strip():
            return
        with self._cond:
            if self._closing:
                return
            # -- a draft after enter starts the next turn (bookkeeping only) -------
            if self._in_turn or self._t.entered:
                self._finish_turn_locked(None)
            if not (self.cfg.ahead or self.cfg.speculator or self.cfg.rehearse):
                return                                         # no draft feature on: nothing is queued
            # -- the first draft ends session-open warm-up --------------------------
            if self._drafts_seen == 0:
                self._drop_open_queue_locked()
                if self._busy and self._job_kind == "open_warm" and self._cancel is not None:
                    self._cancel.set()
            self._drafts_seen += 1
            # A queued idle-time ahead read is superseded: the draft's own ahead read carries the same
            # prefix.  One already running finishes (it is a prefix of this draft's prompt).
            self._idle_ahead = None
            # A warm-up read waits for an idle worker with no draft pending: a new draft takes its place
            # (the new cycle may leave its own behind).
            self._turn_warm = None
            if self._pending is not None:
                self._t.drafts_skipped += 1
            self._seq += 1
            self._pending = (self._seq, list(history), draft_text, bool(paste))
            self._t.drafts += 1
            self._ensure_worker_locked()
            self._cond.notify_all()

    def on_enter(self, history, final_text) -> EnterState:
        """Stop all speculative work and return the context block for the real request.

        Cancels the in-flight request, drops queued work, waits for the worker
        to go idle (at most ``enter_wait_s``; a running session-open job, which
        sends nothing to the GPU, is not waited for) and freezes this turn's block.
        With S1 on, the block is exactly the one sent with the last ahead read
        (cut back only if one of its files changed on disk since).
        """
        if not isinstance(final_text, str):
            final_text = ""
        t0 = time.perf_counter()
        timed_out = False
        with self._cond:
            # -- drop what has not started, cancel what has ------------------------
            if self._pending is not None:
                self._t.drafts_skipped += 1
                self._pending = None
            self._drop_open_queue_locked()
            self._open_pending = False
            self._announce_pending = False
            self._idle_ahead = None
            self._turn_warm = None
            self._in_turn = True
            # The session-open job only scans the workspace and runs git (no GPU request), and it
            # queues no warm read once _in_turn is set: Enter does not wait for it.
            open_job = self._busy and self._job_kind == "open"
            cancelled = self._job_kind if self._busy and not open_job else None
            # An ahead read on the wire now has to be stopped before the real request can have the slot.
            ahead_in_flight = self._busy and self._step == STEP_AHEAD
            if self._cancel is not None:
                self._cancel.set()
            deadline = time.monotonic() + self.cfg.enter_wait_s
            while self._busy and self._job_kind != "open":
                left = deadline - time.monotonic()
                if left <= 0:
                    timed_out = True
                    break
                self._cond.wait(left)
            # -- freeze the block -------------------------------------------------
            t = self._t
            block, files = self._enter_block_locked()
            t.entered = True
            t.enter_final = final_text
            t.enter_block = block
            t.enter_files = files
            t.enter_wait_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            t.enter_cancelled = cancelled
            # The worker is idle (or gave up): whatever went out last decides what the slot holds now.
            t.enter_parked = t.main_displaced
            t.enter_ahead_in_flight = bool(ahead_in_flight)
            if timed_out:
                self._note("the worker did not go idle within enter_wait_s at enter")
            snapshot = self._stats_locked()
        return EnterState(context_block=block, context_files=[dict(f) for f in files], stats=snapshot,
                          cancelled=cancelled, waited_ms=t.enter_wait_ms, wait_timed_out=timed_out)

    def on_turn_end(self, actual=None, history=None) -> dict:
        """Score the finished turn and start the next; returns the turn's stats.

        Call it right after the turn's last request finished.  ``actual``: the
        agent's TurnResult (its ``read`` calls are the files the turn read, its
        ``context_pointer_hits`` the reads answered with a pointer) or a list
        of paths.  A turn that never saw on_enter is entered first (with an
        empty final text), so the worker is idle before the turn state is
        replaced.  Calling this is optional: a draft after enter starts the
        next turn by itself, unscored.

        ``history``: the conversation after this turn (TurnResult.history),
        given when another turn follows.  With S1 on, an ahead read of
        ``agent.build_messages(history, "")`` is then queued: the finished
        turn goes into the slot in the form the next request sends it, while
        the user reads the answer.  It is accounted in the next turn.
        """
        with self._cond:
            entered = self._t.entered
        if not entered:
            self.on_enter([], "")
        with self._cond:
            stats = self._finish_turn_locked(actual)
            # -- the next turn's idle-time read of the finished conversation ------------------
            if history is not None and self.cfg.ahead and not self._ahead_unavailable and not self._closing:
                if not isinstance(history, list) or not all(isinstance(m, dict) for m in history):
                    self._note("on_turn_end: history is not a list of messages; no turn-end ahead read")
                else:
                    self._idle_ahead = (AHEAD_TURN_END, list(history))
                    self._ensure_worker_locked()
                    self._cond.notify_all()
            return stats

    def stats(self) -> dict:
        """A snapshot of the current turn's statistics (see speculation_record() for the contract block)."""
        with self._cond:
            return self._stats_locked()

    def context_block(self) -> str:
        """The context block as it stands now (what the next ahead read would carry)."""
        return self._current_block()[0]

    def speculation_record(self) -> dict:
        """The current turn's ``speculation`` block for turns.jsonl, exactly the contract's keys."""
        with self._cond:
            return self._record_locked(self._t)

    def wait_idle(self, timeout: float | None = None) -> bool:
        """Block until no work is queued or running; False on timeout."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while self._busy or self._has_work_locked():
                left = None if deadline is None else deadline - time.monotonic()
                if left is not None and left <= 0:
                    return False
                self._cond.wait(left)
            return True

    def close(self) -> None:
        """Cancel everything and stop the worker thread."""
        with self._cond:
            self._closing = True
            self._pending = None
            self._open_queue = []
            self._announce_pending = False
            self._idle_ahead = None
            self._turn_warm = None
            if self._cancel is not None:
                self._cancel.set()
            self._cond.notify_all()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=self.cfg.enter_wait_s)

    def __enter__(self) -> "Speculation":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # =======================================================================
    # Worker
    # =======================================================================

    def _ensure_worker_locked(self) -> None:
        """Start the worker thread on first use (an inert session never starts one)."""
        if self._thread is None:
            self._thread = threading.Thread(target=self._worker, name="speculation-worker", daemon=True)
            self._thread.start()

    def _has_work_locked(self) -> bool:
        """True when the worker has something it may start now."""
        if self._closing or self._in_turn:
            return False
        return (self._pending is not None or self._open_pending or self._announce_pending
                or bool(self._open_queue) or self._idle_ahead is not None or self._turn_warm is not None)

    def _take_job_locked(self):
        """The next job, in priority order: session-open facts, the expert index's announce, the newest
        draft, a session-open warm read, the idle-time ahead read (after the open warm reads, so with one
        slot it leaves the main conversation in the slot), then the turn's low-confidence warm read (only
        reached when nothing else waits)."""
        if self._open_pending:
            self._open_pending = False
            return ("open", None)
        if self._announce_pending:
            self._announce_pending = False
            return ("announce", None)
        if self._pending is not None:
            job, self._pending = self._pending, None
            return ("draft", job)
        if self._open_queue:
            return ("open_warm", self._open_queue.pop(0))
        if self._idle_ahead is not None:
            job, self._idle_ahead = self._idle_ahead, None
            return ("idle_ahead", job)
        job, self._turn_warm = self._turn_warm, None
        return ("turn_warm", job)

    def _worker(self) -> None:
        """The one worker thread: take a job, run it, mark idle, repeat until closed."""
        while True:
            with self._cond:
                while not self._closing and not self._has_work_locked():
                    self._cond.wait()
                if self._closing:
                    return
                kind, payload = self._take_job_locked()
                self._busy = True
                self._job_kind = kind
                cancel = self._cancel = threading.Event()
                # The job belongs to the turn that is current now.  It writes only to this object, so
                # a job that outlives on_enter (a wait that timed out) cannot reach the next turn.
                turn = self._t
            try:
                if kind == "open":
                    self._job_open()
                elif kind == "announce":
                    self._job_announce(cancel, turn)
                elif kind == "draft":
                    self._job_draft(payload, cancel, turn)
                elif kind == "open_warm":
                    self._job_open_warm(payload, cancel, turn)
                elif kind == "idle_ahead":
                    self._job_idle_ahead(payload, cancel, turn)
                else:
                    self._job_turn_warm(payload, cancel, turn)
            except Exception as e:                             # a bug must not kill the worker
                with self._cond:
                    self._note(f"{kind} job failed: {type(e).__name__}: {e}")
            finally:
                with self._cond:
                    self._busy = False
                    self._job_kind = None
                    self._cancel = None
                    self._step = None
                    self._cond.notify_all()

    def _set_step(self, step: str | None) -> None:
        """Record which request the worker is sending (STEP_*), or None once it is answered."""
        with self._cond:
            self._step = step

    def _newer_draft(self) -> bool:
        """True when a newer draft is waiting (the running job's draft is stale)."""
        with self._cond:
            return self._pending is not None or self._closing

    def _stop(self, cancel: threading.Event, t: _Turn) -> bool:
        """True when the running job must issue nothing more.

        Enter came (``cancel`` set, or the layer is between on_enter and the
        next turn), the layer is closing, the job's turn is over, or a newer
        draft is waiting.  Checked before every step that sends a request, so
        no speculative request can start after on_enter has cleared the queue.
        """
        with self._cond:
            return (cancel.is_set() or self._in_turn or self._closing or t is not self._t
                    or self._pending is not None)

    def _entered(self, cancel: threading.Event, t: _Turn) -> bool:
        """True once Enter has come for turn ``t`` (or the layer is closing): no request may start then.

        Narrower than _stop(): a newer waiting draft does not count, so a step
        that is due for this draft is not skipped for that reason alone.
        """
        with self._cond:
            return cancel.is_set() or self._in_turn or self._closing or t is not self._t or t.entered

    def _mark_side_request(self, t: _Turn) -> None:
        """A side request (a warm-up read under its own session id, or a search) is going out.

        With one slot the main conversation leaves it; the speculator is not a
        side request, since it rides the draft in the main session."""
        with self._cond:
            t.main_displaced = True

    def _cut(self, cancel: threading.Event, t: _Turn) -> bool:
        """_stop(), counting a cut job when the reason is only a newer draft (Enter is not a cut)."""
        if not self._stop(cancel, t):
            return False
        with self._cond:
            if not (cancel.is_set() or self._in_turn or self._closing) and t is self._t:
                t.jobs_cut += 1
        return True

    # =======================================================================
    # Session open
    # =======================================================================

    def _ensure_workspace(self) -> None:
        """Scan the workspace and build the summary once per session (worker thread only)."""
        if self._files is not None:
            return
        files = scan_workspace(self.root)
        commits = recent_commits(self.root, 3)
        self._files = files
        self._summary = build_summary(files, commits, self.cfg.summary_max_files, self.cfg.summary_max_chars)

    def _job_open(self) -> None:
        """Session-open job: workspace facts, then the warm-up texts packed into queued requests."""
        self._ensure_workspace()
        if not self.cfg.warmup:
            return
        texts = self._open_texts()
        requests = self._pack(texts, self.cfg.warm_request_chars, self.cfg.warm_open_total_chars)
        with self._cond:
            self.open_stats["texts"] = len(texts)
            self.open_stats["requests_queued"] = len(requests)
            if self._drafts_seen == 0 and not self._in_turn and not self._closing:
                self._open_queue = requests
            else:
                self.open_stats["requests_dropped"] += len(requests)

    def _open_texts(self) -> list:
        """(label, text) pairs read at session open: recent diffs, build/config files, a source sample.

        Every text is capped at ``warm_text_chars``; the order is fixed, so the
        same workspace always yields the same requests.
        """
        cap = self.cfg.warm_text_chars
        out = []
        # -- the diffs of the last three commits --------------------------------
        for d in recent_diffs(self.root, 3):
            if d["diff"]:
                out.append((f"diff:{d['subject']}", f"Recent change: {d['subject']}\n{d['diff']}"[:cap]))
        # -- build and config files ---------------------------------------------
        builds = [rel for rel, _ in self._files if is_build_file(rel)]
        for rel in builds:
            text = self._file_text(rel)
            if text:
                out.append((rel, f"File: {rel}\n{text}"[:cap]))
        # -- a deterministic sample of source files by extension -----------------
        for rel in self._source_sample(set(builds)):
            text = self._file_text(rel)
            if text:
                out.append((rel, f"File: {rel}\n{text}"[:cap]))
        return out

    def _source_sample(self, exclude: set) -> list:
        """Up to ``warm_sample_files`` files: the most common extensions first, evenly spaced picks within each."""
        by_ext: dict = {}
        for rel, size in self._files:
            ext = Path(rel).suffix.lower()
            if not ext or rel in exclude or size == 0 or size > self.cfg.file_cap_bytes:
                continue
            by_ext.setdefault(ext, []).append(rel)
        order = sorted(by_ext, key=lambda e: (-len(by_ext[e]), e))
        picks = []
        for ext in order:
            rels = by_ext[ext]
            n = min(self.cfg.warm_sample_per_ext, len(rels))
            for k in range(n):
                picks.append(rels[(k * len(rels)) // n])
                if len(picks) >= self.cfg.warm_sample_files:
                    return picks
        return picks

    @staticmethod
    def _pack(texts: list, per_request: int, total: int) -> list:
        """Pack (label, text) pairs in order into requests of at most ``per_request`` chars, ``total`` overall."""
        requests, cur_labels, cur_parts, cur_len, used = [], [], [], 0, 0
        for label, text in texts:
            if not text or used + len(text) > total:
                continue
            if cur_parts and cur_len + len(text) + 2 > per_request:
                requests.append({"labels": cur_labels, "prompt": "\n\n".join(cur_parts)})
                cur_labels, cur_parts, cur_len = [], [], 0
            cur_labels.append(label)
            cur_parts.append(text[:per_request])
            cur_len += len(text[:per_request]) + 2
            used += len(text)
        if cur_parts:
            requests.append({"labels": cur_labels, "prompt": "\n\n".join(cur_parts)})
        return requests

    def _job_announce(self, cancel: threading.Event, t: _Turn) -> None:
        """The expert index's session-open announce: POST /v1/project/open with the workspace, so the server
        places the project's experts before the first keystroke.  Recorded in turn ``t``; Enter's cancel
        hangs up, which stops the placement on the server."""
        if self.project is None or self._index_unavailable or self._entered(cancel, t):
            return
        client = self._client(self.main_session)
        if client is None:
            return
        announce = getattr(client, "project_open", None)
        if not callable(announce):
            with self._cond:
                self._index_unavailable = True
                self._note("the client has no project_open(): the expert index announce is off")
            return
        self._set_step(STEP_ANNOUNCE)
        try:
            reply = announce(self.project, cancel=cancel)
        except Exception as e:
            reply = {"status": "error", "error": f"{type(e).__name__}: {e}"}
        finally:
            self._set_step(None)
        if not isinstance(reply, dict):
            reply = {"status": "error", "error": f"unexpected reply {reply!r}"[:300]}
        with self._cond:
            if reply.get("status") == "unavailable":
                # The server refused it (the index is off there, or no such folder): recorded once, never retried.
                self._index_unavailable = True
                self._note(f"expert index unavailable on this server: {reply.get('error')}"[:300])
                return
            self._index_event_locked(t, "open", reply)

    def _index_event_locked(self, t: _Turn, source: str, reply: dict) -> None:
        """Record one answer of the expert index in turn ``t``: the announce's reply, or an ahead read's
        "placement".  The level says what the lookup placed from: "project" (the project's own vector),
        "files" (named files' vectors blended in), "kinds" (the entries for a turn's opening reply), "none"
        (nothing indexed yet); "" when it was no lookup
        (the engine was busy, the request was cancelled or failed)."""
        status = reply.get("status") if isinstance(reply.get("status"), str) else "error"
        paths = reply.get("paths") if isinstance(reply.get("paths"), list) else []
        if status in _INDEX_LOOKUP and status != "no_index":
            # a placement for a turn's opening reply names the entries it took as "parts" (the index's kinds lookup)
            parts = reply.get("parts")
            level = "kinds" if isinstance(parts, list) and parts else "files" if paths else "project"
        else:
            level = "none" if status == "no_index" else ""

        def num(v, kind):
            return kind(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else kind(0)

        placed = status in _INDEX_PLACED
        t.index_events.append({
            "source": source, "status": status, "level": level,
            "moved": num(reply.get("moved"), int) if placed else 0,
            "ms": round(num(reply.get("ms"), float), 3) if placed else 0.0,
            "stopped": status == "stopped", "paths": [p for p in paths if isinstance(p, str)],
            "root": reply.get("root") if isinstance(reply.get("root"), str) else None,
            "indexed_files": num(reply.get("indexed_files"), int),
            "client_ms": num(reply.get("client_ms"), float), "error": reply.get("error")})

    def _job_open_warm(self, request: dict, cancel: threading.Event, t: _Turn) -> None:
        """Send one queued session-open warm-up read (recorded in turn ``t``, the turn it ran in)."""
        self._warm_send("open", request["labels"], request["prompt"], cancel, t)
        with self._cond:
            self.open_stats["requests_sent"] += 1
            self.open_stats["chars"] += len(request["prompt"])

    def _drop_open_queue_locked(self) -> None:
        """Forget the session-open warm reads not yet sent (counted as dropped)."""
        if self._open_queue:
            self.open_stats["requests_dropped"] += len(self._open_queue)
            self._open_queue = []

    # =======================================================================
    # Draft job
    # =======================================================================

    def _job_draft(self, job, cancel: threading.Event, t: _Turn) -> None:
        """One draft cycle of turn ``t``: (a) ahead read, (b) speculator riding it, (c) cache and block,
        (d) a second ahead read when the block grew; then, possibly, one queued warm-up read.

        Every step that sends a request is preceded by _stop()/_cut() or
        _entered(), so once Enter has come (or, for every step but the
        speculator's decode, a newer draft is waiting) nothing more goes out.
        When a side request went out earlier in the turn (a warm-up read or a
        search), the ahead read goes out whatever its skip rules say: it is
        what brings the main conversation back into the slot.
        """
        _seq, history, draft, paste = job
        cfg = self.cfg
        s1 = cfg.ahead and not self._ahead_unavailable
        # The speculator and the rehearsal (never both on) are due by the same rule and take the same step.
        spec_due = (cfg.speculator or cfg.rehearse) and self._speculator_due(draft, t)
        block0 = self._current_block(t)[0] if cfg.context else ""
        # The slot holds this draft (and block) up to its end: the condition for the speculator to ride it.
        rideable = True
        # -- (a) S1: the ahead read of the draft, always first -------------------------
        if s1:
            if self._cut(cancel, t):
                return
            with self._cond:
                force = t.main_displaced
            # The speculator must find the whole draft in the slot, so a small growth is read too.
            status = self._ahead_step(history, draft, paste, cancel, t, force=force, read_small=spec_due)
            if cancel.is_set():
                return
            rideable = status in _AHEAD_RESTORED or status == "current"
        # -- (b) S2: the speculator riding the draft (GPU) --------------------------------
        pred = None
        if spec_due and rideable and not self._entered(cancel, t):
            # A newer draft already waiting: its own cycle rides it instead, so this one stops here.
            if self._cut(cancel, t):
                return
            pred = self._run_speculator(history, draft, block0, cancel, t)
            if cancel.is_set():
                return
        # -- (c) S3 and S4 work on the result even when a newer draft is waiting (no GPU) --
        if pred is not None and cfg.tool_cache:
            self._prefetch_tools(pred, cancel, t)
            if cancel.is_set():
                return
        if cfg.context:
            self._update_block(pred, t)
        # -- GPU steps below are skipped for a stale draft, and after Enter ---
        if self._cut(cancel, t):
            return
        if pred is not None and cfg.web:
            self._web_step(cancel, t)
            if self._cut(cancel, t):
                return
        # -- (d) S1: the block grew (or a search displaced the main conversation): read again ------
        if s1:
            block1 = self._current_block(t)[0] if cfg.context else ""
            with self._cond:
                displaced = t.main_displaced
            if block1 != block0 or displaced:
                self._ahead_step(history, draft, paste, cancel, t, force=True)
                if cancel.is_set() or self._cut(cancel, t):
                    return
        # -- S5: at most one low-confidence warm-up read per cycle, left for an idle worker ------
        if pred is not None and cfg.warmup:
            with self._cond:
                if self._pending is None and not self._in_turn and not self._closing and t is self._t \
                        and not t.entered:
                    self._turn_warm = (t, pred, list(history), draft, paste)

    # -- clients ---------------------------------------------------------------

    def _client(self, session_id: str | None):
        """The client for one session id, made once by the factory; None when the factory fails."""
        if session_id in self._clients:
            return self._clients[session_id]
        try:
            client = self._factory(session_id)
            if client is not None and self.project is not None:
                client.project = self.project                  # the expert index: every request names it
        except Exception as e:                                  # the factory is caller code
            with self._cond:
                self._note(f"client_factory({session_id!r}) failed: {type(e).__name__}: {e}")
            client = None
        self._clients[session_id] = client
        return client

    def _next_run_id(self) -> int:
        """A session-unique id for a speculator run."""
        self._run_ids += 1
        return self._run_ids

    # -- S2 ----------------------------------------------------------------------

    def _speculator_due(self, draft: str, t: _Turn) -> bool:
        """Debounce: run only for a draft of at least ``min_chars`` characters that changed enough.

        The turn's first run needs only the length.  Later runs need the draft
        to differ from the last run's by ``spec_min_new_chars`` characters or
        more, counted from where the two first differ (so an edit far back
        counts in full and a few more letters at the end do not).
        """
        if len(draft.strip()) < self.cfg.min_chars:
            return False
        last = t.last_spec_draft
        if last is None:
            return True
        if draft == last:
            return False
        changed = max(len(draft), len(last)) - common_prefix_len(draft, last)
        return changed >= self.cfg.spec_min_new_chars

    def speculator_suffix(self, history) -> str:
        """The text the speculator request appends to the draft: separator, instruction, workspace facts.

        Starts with a blank line and the separator line, so the draft's own
        text (all of which the ahead read put in the slot) is untouched.  The
        workspace summary is session-stable and capped (summary_max_chars); the
        recently mentioned files follow the conversation.
        """
        self._ensure_workspace()
        recent = recent_files(history, self._files, self.cfg.recent_files)
        return ("\n\n" + SPECULATOR_SEPARATOR + "\n" + SPECULATOR_INSTRUCTION + "\n\n" + (self._summary or "")
                + "\n\nRecently mentioned files: " + (", ".join(recent) if recent else "none"))

    def speculator_messages(self, history, draft: str, block: str = "") -> list:
        """The speculator's messages: the main conversation's own, with the suffix after the draft.

        ``agent.build_messages(history, draft + suffix, block)``: the system
        prompt, the history, and the final user message holding the context
        block (the one the ahead read sent) and the draft, then the suffix.
        Up to the end of the draft this is exactly the ahead read's prompt.
        """
        return self.agent.build_messages(history, draft + self.speculator_suffix(history), block)

    def _run_speculator(self, history, draft: str, block: str, cancel: threading.Event, t: _Turn) -> dict | None:
        """Send one speculator request riding the draft and parse its reply; records the run in turn ``t``.

        Sent in the main session with the agent's tools and request parameters
        (only max_tokens, response_format and fork differ, none of which changes
        the rendered prompt), so its prompt extends the ahead read's.  Not
        started once Enter has come or while a newer draft waits; a newer draft
        that arrives while it still reads the suffix drops it (status
        "superseded"), one that arrives while it decodes lets it finish.

        With ``rehearse`` on the request is a rehearsal instead: the real
        request for the draft, with no suffix and no response format, capped
        at ``rehearse_max_tokens``.  Every rule above holds for it.  Its reply
        is the opening reply the turn would get now, so it is never
        "malformed" or a "tool_call" failure: the prediction returned is its
        read-only tool calls (_rehearsal_prediction).
        """
        rehearse = self.cfg.rehearse
        client = self._client(self.main_session)
        if client is None:
            return None
        try:
            messages = (self.agent.build_messages(history, draft, block) if rehearse
                        else self.speculator_messages(history, draft, block))
        except Exception as e:
            with self._cond:
                self._note(f"speculator messages failed: {type(e).__name__}: {e}")
            return None
        tools, params = self._ahead_body_parts()
        own_cap = params.pop("max_tokens", None)
        if rehearse:
            # The real request's body but for the cap: the smaller of the request's own and the rehearsal's.
            own_ok = isinstance(own_cap, int) and not isinstance(own_cap, bool) and own_cap >= 1
            cap = self.cfg.rehearse_max_tokens
            if own_ok:
                max_tokens = min(own_cap, cap) if cap > 0 else own_cap
            else:
                max_tokens = cap if cap > 0 else self.cfg.speculator_max_tokens
        else:
            max_tokens = self.cfg.speculator_max_tokens
            params["response_format"] = SPECULATOR_RESPONSE_FORMAT
        # The run continues the draft and must leave the conversation where the ahead read left it: the engine
        # mounts the state the run started from when it ends, so the next draft and the real request read on from
        # the draft instead of falling back to the last turn (a server that does not know the field ignores it).
        params["fork"] = True
        # -- what the ahead read before this run left in the slot: the prefix the run should reuse ----
        with self._cond:
            last = t.ahead_calls[-1] if t.ahead_calls else None
            ahead_left = (last["reused_tokens"] + last["read_tokens"]
                          if last and last["status"] == "done" and last.get("draft") == draft
                          and last.get("block") == block else None)
        # -- the last look before the request: Enter or a newer draft may have come meanwhile ----
        if self._entered(cancel, t) or self._newer_draft():
            return None
        run_id = self._next_run_id()

        def stale() -> bool:
            # A newer draft (or the end of the turn) makes a run that has not started decoding worthless.
            with self._cond:
                return self._pending is not None or self._closing or t is not self._t

        t0 = time.perf_counter()
        self._set_step(STEP_SPECULATOR)
        try:
            res = _spec_chat(client, messages, tools, max_tokens, cancel, params, abort=stale, keep_calls=rehearse)
            err, content = getattr(res, "error", None), getattr(res, "content", "")
        except Exception as e:                                  # a client must not kill the worker
            res, err, content = None, f"{type(e).__name__}: {e}", ""
        finally:
            self._set_step(None)
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        # -- the server's token counts: reused shows whether the run rode the draft -----------------
        usage = getattr(res, "usage", None) if res is not None else None
        usage = usage if isinstance(usage, dict) else {}
        details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}

        def count(v) -> int | None:
            return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None

        prompt_tokens, reused = count(usage.get("prompt_tokens")), count(details.get("cached_tokens"))
        t_send, t_first = getattr(res, "t_send", None), getattr(res, "t_first", None)
        ttft_ms = (round((t_first - t_send) * 1000.0, 3)
                   if isinstance(t_send, (int, float)) and isinstance(t_first, (int, float)) else None)
        pred = None
        if cancel.is_set() or err == CANCELLED_ERROR:
            status = "cancelled"
        elif err == SUPERSEDED_ERROR:
            status = "superseded"
        elif err:
            status = "error"
        elif rehearse:
            pred = self._rehearsal_prediction(getattr(res, "tool_calls", None), draft)
            status = "ok"                                       # any finished reply is the turn's opening reply
        elif getattr(res, "tool_calls", None):
            status = "tool_call"                                # it called a tool instead: unusable
        else:
            pred = parse_prediction(content, self.root)
            status = "ok" if pred is not None else "malformed"
        with self._cond:
            t.spec_runs.append({
                "kind": "rehearsal" if rehearse else "speculator",
                # a rehearsal: how the reply ended, the tool calls it made and how many of them can run ahead
                "finish": getattr(res, "finish_reason", None) if rehearse and res is not None else None,
                "reply_calls": pred["reply_calls"] if rehearse and pred is not None else None,
                "calls": len(pred["calls"]) if rehearse and pred is not None else None,
                "id": run_id, "chars": len(draft), "ms": ms, "status": status,
                "error": err if status == "error" else None, "used": False,
                "prompt_tokens": prompt_tokens, "reused_tokens": reused,
                "read_tokens": (prompt_tokens - reused) if prompt_tokens is not None and reused is not None
                else None,
                "completion_tokens": count(usage.get("completion_tokens")), "ttft_ms": ttft_ms,
                "ahead_left": ahead_left})
            # A run that never finished leaves the draft due again; any answered one counts as the last run.
            if status not in ("cancelled", "superseded"):
                t.last_spec_draft = draft
            if pred is not None:
                pred["run"] = run_id
                t.updates.append(pred)
        return pred

    def _rehearsal_prediction(self, tool_calls, draft: str) -> dict:
        """A rehearsed reply as a prediction, in parse_prediction's shape plus the calls themselves.

        ``tool_calls``: the reply's calls as streamed ([{"function": {"name",
        "arguments"}}]).  A call is kept, as {"name", "args"} in ``calls``,
        when it is a read tool whose arguments parse to a JSON object: a write
        is never run ahead, and a call the token cap cut short has no
        arguments to run.  ``files`` are the workspace files the kept ``read``
        calls name, at confidence 1 (the reply did ask for them), so the
        turn's file score and the context block see a rehearsal as they see
        the speculator's guesses.  ``reply_calls`` counts every call of the
        reply, kept or not.
        """
        tool_calls = tool_calls if isinstance(tool_calls, list) else []
        # -- the read tool's path argument, by the agent toolbox's own schema ----------
        box = getattr(self.agent, "toolbox", None)
        argmap = self._resolve_tool_args(box) if callable(getattr(box, "schema", None)) else {}
        path_arg = argmap.get("read", {}).get("path")
        calls, files = [], []
        for call in tool_calls:
            fn = call.get("function") if isinstance(call, dict) and isinstance(call.get("function"), dict) else {}
            name, raw = fn.get("name"), fn.get("arguments")
            # -- arguments arrive as JSON text (an empty text is a call without arguments) ----
            if isinstance(raw, str):
                try:
                    args = json.loads(raw) if raw.strip() else {}
                except ValueError:
                    args = None
            else:
                args = raw
            if name not in READ_TOOLS or not isinstance(args, dict):
                continue
            calls.append({"name": name, "args": args})
            if name == "read" and path_arg:
                hit = workspace_file(self.root, args.get(path_arg))
                if hit is not None and hit[0] not in files:
                    files.append(hit[0])
        return {"likely_request": _short_text(draft), "intent": "", "complete": 0.0,
                "files": [{"path": rel, "confidence": 1.0} for rel in files], "greps": [], "searches": [],
                "dropped": len(tool_calls) - len(calls), "calls": calls, "reply_calls": len(tool_calls)}

    # -- stability rule ----------------------------------------------------------

    @staticmethod
    def _stable_files(threshold: float, t: _Turn) -> list:
        """Files at or above ``threshold`` in both of turn ``t``'s last two updates, in the latest update's order."""
        ups = t.updates
        if len(ups) < 2:
            return []
        prev = {f["path"]: f["confidence"] for f in ups[-2]["files"]}
        return [f["path"] for f in ups[-1]["files"]
                if f["confidence"] >= threshold and prev.get(f["path"], -1.0) >= threshold]

    @staticmethod
    def _stable_queries(threshold: float, t: _Turn) -> list:
        """Web queries at or above ``threshold`` in both of turn ``t``'s last two updates."""
        ups = t.updates
        if len(ups) < 2:
            return []
        prev = {s["query"]: s["confidence"] for s in ups[-2]["searches"]}
        return [s["query"] for s in ups[-1]["searches"]
                if s["confidence"] >= threshold and prev.get(s["query"], -1.0) >= threshold]

    # -- shared file reads -------------------------------------------------------

    def _file_text(self, rel: str) -> str | None:
        """A workspace file's text (UTF-8, bad bytes replaced) under the per-file cap, or None."""
        hit = workspace_file(self.root, rel)
        if hit is None:
            return None
        data = _read_capped(hit[1], self.cfg.file_cap_bytes)
        return None if data is None else data.decode("utf-8", errors="replace")

    def _take_bytes(self, n: int, t: _Turn) -> bool:
        """Charge ``n`` bytes to turn ``t``'s speculative-read cap; False when it would overflow."""
        with self._cond:
            if t.bytes_read + n > self.cfg.turn_cap_bytes:
                return False
            t.bytes_read += n
            return True

    # -- S3 ----------------------------------------------------------------------

    def _ro_toolbox(self, t: _Turn):
        """The read-only Toolbox for prefetching; None (noted once) when none can be made.

        Built with the agent toolbox's root, deny list and caps, so its keys
        (which fingerprint those rules) equal the keys the agent looks up, and
        in speculative mode, so a grep never scans an over-long line.  Its
        per-turn read budget is reset once per turn.
        """
        if self._toolbox is None and not self._cache_unavailable:
            src = getattr(self.agent, "toolbox", None)
            try:
                if isinstance(src, Toolbox):
                    self._toolbox = Toolbox(src.root, read_only=True, deny=src.deny, caps=src.caps, speculative=True)
                else:
                    self._toolbox = Toolbox(str(self.root), read_only=True, speculative=True)
            except Exception as e:
                self._cache_unavailable = True
                with self._cond:
                    self._note(f"tool cache unavailable: {type(e).__name__}: {e}")
        tb = self._toolbox
        if tb is not None and self._ro_turn != t.index:
            self._ro_turn = t.index
            begin = getattr(tb, "begin_turn", None)
            if callable(begin):
                begin()
        return tb

    def _resolve_tool_args(self, toolbox) -> dict:
        """Argument names of the read and grep tools, taken from the toolbox's own schema.

        {"read": {"path": <name>}, "grep": {"pattern": <name>, "glob": <name or None>}};
        a tool missing from the schema is missing here, so it is never called.
        """
        if self._tool_args is not None:
            return self._tool_args
        out: dict = {}
        try:
            schema = toolbox.schema()
        except Exception:
            schema = []
        props_by_name = {}
        for tool in schema if isinstance(schema, list) else []:
            fn = tool.get("function") if isinstance(tool, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
                props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
                props_by_name[fn["name"]] = props

        def first(props: dict, names: tuple):
            for n in names:
                if n in props:
                    return n
            return None

        if "read" in props_by_name:
            p = first(props_by_name["read"], ("path", "file_path", "file", "filename"))
            if p:
                out["read"] = {"path": p}
        if "grep" in props_by_name:
            p = first(props_by_name["grep"], ("pattern", "regex", "query"))
            g = first(props_by_name["grep"], ("glob", "include", "file_glob", "path_glob"))
            if p:
                out["grep"] = {"pattern": p, "glob": g}
        if "read" not in out or "grep" not in out:
            with self._cond:
                self._note("toolbox schema has no usable " + " or ".join(k for k in ("read", "grep") if k not in out))
        self._tool_args = out
        return out

    def _prefetch_tools(self, pred: dict, cancel: threading.Event, t: _Turn) -> None:
        """Run the confident read and grep predictions through the read-only toolbox into the cache.

        A result is stored only while ``t`` is still the current turn: the cache
        is emptied when a turn ends, and a late result must not land in the next one.

        A rehearsal's prediction carries the reply's own calls (``calls``):
        those run as they are, with their exact arguments, since the turn's
        opening reply will make the same calls if the draft does not change.
        """
        cache = self.tool_cache
        toolbox = self._ro_toolbox(t)
        if cache is None or toolbox is None:
            return
        argmap = self._resolve_tool_args(toolbox)
        thr = self.cfg.cache_threshold
        calls = []
        rehearsed = pred.get("calls")
        if isinstance(rehearsed, list):
            # -- a rehearsal: the reply's own read-only calls, as it made them ------------------
            calls = [(c["name"], c["args"]) for c in rehearsed
                     if isinstance(c, dict) and c.get("name") in READ_TOOLS and isinstance(c.get("args"), dict)]
        if not isinstance(rehearsed, list) and "read" in argmap:
            for f in pred["files"]:
                if f["confidence"] >= thr:
                    calls.append(("read", {argmap["read"]["path"]: f["path"]}))
        if not isinstance(rehearsed, list) and "grep" in argmap:
            for g in pred["greps"]:
                if g["confidence"] >= thr:
                    args = {argmap["grep"]["pattern"]: g["pattern"]}
                    if g["glob"] and argmap["grep"]["glob"]:
                        args[argmap["grep"]["glob"]] = g["glob"]
                    calls.append(("grep", args))
        for name, args in calls:
            if cancel.is_set():
                return
            try:
                key = toolbox.key(name, args)
            except Exception as e:
                with self._cond:
                    self._note(f"Toolbox.key failed: {type(e).__name__}: {e}")
                continue
            if not isinstance(key, str) or key in cache:
                continue
            t0 = time.perf_counter()
            try:
                result = toolbox.call(name, args)
            except Exception as e:                              # call() should never raise; be sure
                result = f"error: {type(e).__name__}: {e}"
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            if not isinstance(result, str):
                continue
            # A refusal is never cached: the agent's own call must see the real outcome.
            stored = not is_error(result) and self._take_bytes(len(result.encode("utf-8")), t)
            with self._cond:
                # The put happens under the lock that turn changes hold, so it cannot race a reset.
                stored = stored and t is self._t
                if stored:
                    cache.put(key, result, ms, source=pred.get("run"), name=name, args=args)
                t.tool_calls.append({"name": name, "args": dict(args), "ms": ms, "chars": len(result),
                                     "source": pred.get("run"), "stored": bool(stored)})

    # -- S4 ----------------------------------------------------------------------

    def _block_entry(self, rel: str, sources: set) -> dict | None:
        """A fresh block entry for ``rel`` read from disk now, or None when it cannot be used."""
        hit = workspace_file(self.root, rel)
        if hit is None:
            return None
        data = _read_capped(hit[1], self.cfg.file_cap_bytes)
        if data is None:
            return None
        return {"path": hit[0], "sha256": _sha256(data), "content": data.decode("utf-8", errors="replace"),
                "sources": set(sources), "bytes": len(data)}

    def _fits(self, block: list, entry: dict) -> bool:
        """True when the block with ``entry`` appended stays within the token budget."""
        text = render_context_block(block + [entry])
        return len(text) / self.cfg.chars_per_token <= self.cfg.context_budget_tokens

    def _update_block(self, pred: dict | None, t: _Turn) -> None:
        """Keep turn ``t``'s context block current: rebuild from a changed file onward, then append newly stable files.

        Accepted files are never reordered or dropped within a turn; a file
        whose content changed on disk is re-read together with every file after
        it, in the same order, so the block's unchanged prefix stays valid.
        Nothing is installed once Enter has frozen the block (or the turn ended).
        """
        with self._cond:
            block = list(t.block)
        # -- 1. a changed or vanished file: rebuild from it onward --------------
        for i, entry in enumerate(block):
            hit = workspace_file(self.root, entry["path"])
            data = _read_capped(hit[1], self.cfg.file_cap_bytes) if hit else None
            if data is not None and _sha256(data) == entry["sha256"]:
                continue
            kept = block[:i]
            for old in block[i:]:
                fresh = self._block_entry(old["path"], old["sources"])
                if fresh is not None and self._fits(kept, fresh):
                    kept.append(fresh)
            block = kept
            with self._cond:
                t.block_rebuilds += 1
            break
        # -- 2. append files stable across the last two updates -------------------
        if pred is not None:
            in_block = {e["path"] for e in block}
            ups = t.updates
            sources = {u["run"] for u in ups[-2:]}
            for rel in self._stable_files(self.cfg.context_threshold, t):
                if rel in in_block:
                    continue
                entry = self._block_entry(rel, sources)
                if entry is None:
                    continue
                if not self._fits(block, entry):
                    with self._cond:
                        if rel not in t.block_over_budget:
                            t.block_over_budget.append(rel)
                    continue
                if not self._take_bytes(entry["bytes"], t):
                    continue
                block.append(entry)
                in_block.add(rel)
        with self._cond:
            # Enter froze the block (or the turn is over): a late update must not change it.
            if t is self._t and not t.entered and not self._in_turn:
                t.block = block

    def _current_block(self, t: _Turn | None = None) -> tuple[str, list]:
        """The block text of turn ``t`` (default: the current turn) and its [{"path", "sha256"}] list."""
        with self._cond:
            block = list((t if t is not None else self._t).block)
        return render_context_block(block), [{"path": e["path"], "sha256": e["sha256"]} for e in block]

    def _enter_block_locked(self) -> tuple[str, list]:
        """The block for the real request (see on_enter); called with the lock held, worker idle."""
        if not self.cfg.context:
            return "", []
        t = self._t
        if self.cfg.ahead and not self._ahead_unavailable:
            # -- S1 on: exactly the block of the last ahead read ---------------------
            if t.last_ahead_block is None:
                return "", []
            files = t.last_ahead_files
            sent = {e["path"]: e for e in t.block}
            for i, f in enumerate(files):
                hit = workspace_file(self.root, f["path"])
                data = _read_capped(hit[1], self.cfg.file_cap_bytes) if hit else None
                if data is not None and _sha256(data) == f["sha256"]:
                    continue
                # A file in the sent block changed since: keep the files before it,
                # re-read it and the rest in order (their old text would be wrong).
                kept = [sent[x["path"]] for x in files[:i] if x["path"] in sent]
                for x in files[i:]:
                    old = sent.get(x["path"])
                    fresh = self._block_entry(x["path"], old["sources"] if old else set())
                    if fresh is not None and self._fits(kept, fresh):
                        kept.append(fresh)
                t.block_rebuilds += 1
                t.block = kept
                self._note("a file in the context block changed after the last ahead read; block rebuilt at enter")
                return render_context_block(kept), [{"path": e["path"], "sha256": e["sha256"]} for e in kept]
            return t.last_ahead_block, [dict(f) for f in files]
        # -- S1 off (or unavailable): the current block, checked against disk ------
        block = []
        for i, e in enumerate(t.block):
            hit = workspace_file(self.root, e["path"])
            data = _read_capped(hit[1], self.cfg.file_cap_bytes) if hit else None
            if data is not None and _sha256(data) == e["sha256"]:
                block.append(e)
                continue
            for old in t.block[i:]:
                fresh = self._block_entry(old["path"], old["sources"])
                if fresh is not None and self._fits(block, fresh):
                    block.append(fresh)
            t.block_rebuilds += 1
            t.block = block
            break
        return render_context_block(block), [{"path": e["path"], "sha256": e["sha256"]} for e in block]

    # -- S5 ----------------------------------------------------------------------

    def _warm_send(self, kind: str, labels: list, prompt: str, cancel: threading.Event, t: _Turn) -> None:
        """One throwaway raw completion under the warm session; records its wall time and outcome in turn ``t``."""
        client = self._client(self.warm_session)
        if client is None or not prompt:
            return
        # -- never started once Enter has come (a session-open read included) ------------------
        if self._entered(cancel, t):
            return
        self._mark_side_request(t)
        t0 = time.perf_counter()
        self._set_step(STEP_WARM)
        try:
            res = _warm_raw(client, prompt, self.cfg.warm_max_tokens, cancel)
            err = getattr(res, "error", None)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        finally:
            self._set_step(None)
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        status = "cancelled" if (cancel.is_set() or err == CANCELLED_ERROR) else ("error" if err else "ok")
        with self._cond:
            t.warm.append({"kind": kind, "labels": list(labels), "chars": len(prompt), "ms": ms,
                           "status": status, "error": err if status == "error" else None})

    def _job_turn_warm(self, job, cancel: threading.Event, t: _Turn) -> None:
        """The turn's low-confidence warm-up read, then the ahead read that brings the main conversation back.

        Queued by a draft cycle and taken only when nothing else waits.  It
        goes out only while its turn is current, Enter has not come and no
        newer draft waits.  After it, with S1 on, the cycle's draft is read
        again (forced: the warm read took the slot), unless a newer draft is
        waiting, whose own ahead read is then forced instead.
        """
        if not (isinstance(job, tuple) and len(job) == 5):
            with self._cond:
                self._note(f"warm job malformed: {job!r}"[:200])
            return
        turn, pred, history, draft, paste = job
        if turn is not t or self._stop(cancel, t):
            return
        before = len(t.warm)
        self._warm_predicted(pred, cancel, t)
        with self._cond:
            sent = len(t.warm) > before
        if not sent or cancel.is_set():
            return
        # -- the warm read used its own session: the main conversation goes back into the slot ----
        if self.cfg.ahead and not self._ahead_unavailable and not self._stop(cancel, t):
            self._ahead_step(history, draft, paste, cancel, t, force=True)

    def _warm_predicted(self, pred: dict, cancel: threading.Event, t: _Turn) -> None:
        """Read the low-confidence predicted files in one throwaway request (each file once per turn)."""
        lo, hi = self.cfg.warm_min_confidence, self.cfg.cache_threshold
        labels, parts = [], []
        size = 0
        for f in pred["files"]:
            if not lo <= f["confidence"] < hi or f["path"] in t.warmed:
                continue
            text = self._file_text(f["path"])
            if not text:
                continue
            piece = f"File: {f['path']}\n{text}"[:self.cfg.warm_text_chars]
            if size + len(piece) > self.cfg.warm_request_chars:
                break
            if not self._take_bytes(len(piece.encode("utf-8")), t):
                break
            labels.append(f["path"])
            parts.append(piece)
            size += len(piece) + 2
        if not parts:
            return
        with self._cond:
            t.warmed.update(labels)
        # The files were read from disk just now: look again before the request goes out.
        if self._stop(cancel, t):
            return
        self._warm_send("predicted", labels, "\n\n".join(parts), cancel, t)

    # -- web ---------------------------------------------------------------------

    def _web_step(self, cancel: threading.Event, t: _Turn) -> None:
        """Search the stable, confident queries not searched before (session-wide dedupe and cache)."""
        for query in self._stable_queries(self.cfg.web_threshold, t):
            if self._stop(cancel, t):
                return
            with self._cond:
                done_this_turn = sum(1 for w in t.web if w["status"] in ("ok", "error"))
                if query in self.web_results:
                    t.web.append({"query": query, "status": "cached", "ms": 0.0})
                    continue
                if done_this_turn >= self.cfg.web_max_per_turn:
                    return
            # A search is a side request too: the ahead read after it brings the main conversation back.
            self._mark_side_request(t)
            t0 = time.perf_counter()
            try:
                result, status = self._search_fn(query), "ok"
            except Exception as e:                               # caller code
                result, status = f"error: {type(e).__name__}: {e}", "error"
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            with self._cond:
                if status == "ok":
                    self.web_results[query] = result
                t.web.append({"query": query, "status": status, "ms": ms})

    # -- S1 ----------------------------------------------------------------------

    def _ahead_body_parts(self) -> tuple:
        """(tools, params) of the real request: ``agent.tools`` and ``agent.request_params()``.

        An agent without request_params() falls back to ``cfg.request_params``;
        an agent without a tool list sends none.
        """
        tools = getattr(self.agent, "tools", None)
        tools = tools if isinstance(tools, list) and tools else None
        rp = getattr(self.agent, "request_params", None)
        params = None
        if callable(rp):
            try:
                params = rp()
            except Exception as e:
                with self._cond:
                    self._note(f"agent.request_params failed: {type(e).__name__}: {e}")
        if not isinstance(params, dict):
            params = dict(self.cfg.request_params)
        return tools, dict(params)

    def _ahead_step(self, history, draft: str, paste: bool, cancel: threading.Event, t: _Turn,
                    force: bool = False, read_small: bool = False) -> str | None:
        """Read the draft (and turn ``t``'s block) into the main slot, unless it barely changed.

        ``force``: a side request went out since the last ahead read (or the
        block changed), so the read goes out even for an identical draft.  The
        server then has little or nothing new to read; the call exists to bring
        the main conversation back into the slot (it answers "skipped" when
        nothing is readable).  ``read_small``: the speculator is about to ride
        this draft, so a growth under ``min_new_chars`` is read as well.

        Returns the reply's status ("done", "skipped", "cancelled", "error"),
        "current" when the slot already holds exactly this draft and block,
        "small" when the growth was too small to read, or None when nothing
        went out for another reason (Enter, a newer draft, no client).
        """
        block, files = self._current_block(t) if self.cfg.context else ("", [])
        # -- skip rules: identical, or too little new text (pastes excepted) --------
        if not force and t.last_ahead_draft is not None and block == t.last_ahead_block:
            new_chars = len(draft) - common_prefix_len(draft, t.last_ahead_draft)
            if draft == t.last_ahead_draft:
                with self._cond:
                    t.ahead_skipped += 1
                # Only "current" when the last read of it was answered: a cancelled one left less behind.
                last = t.ahead_calls[-1]["status"] if t.ahead_calls else None
                return "current" if last in _AHEAD_RESTORED else "small"
            if not paste and not read_small and new_chars < self.cfg.min_new_chars:
                with self._cond:
                    t.ahead_skipped += 1
                return "small"
        client = self._client(self.main_session)
        if client is None:
            return None
        try:
            messages = self.agent.build_messages(history, draft, block)
        except Exception as e:
            with self._cond:
                self._note(f"agent.build_messages failed: {type(e).__name__}: {e}")
            return None
        tools, params = self._ahead_body_parts()
        # -- Enter may have come while the messages were built: then nothing goes out ----
        if self._stop(cancel, t):
            return None
        # -- this is now the block last sent -------------------------------------------
        with self._cond:
            t.last_ahead_draft = draft
            t.last_ahead_block = block
            t.last_ahead_files = files
        return self._send_ahead(client, messages, tools, params, cancel, t, kind=AHEAD_DRAFT, draft=draft,
                                block=block, paste=paste, forced=force)

    def _job_idle_ahead(self, job, cancel: threading.Event, t: _Turn) -> None:
        """An idle-time ahead read (session open or turn end) of ``agent.build_messages(history, "")``.

        The final user message is empty: the server renders the prompt as the
        real request will and cuts it where that (empty) text ends, so what is
        read is the system prompt, tools and history up to the user message's
        header.  The engine holds back the whitespace before the cut, and
        answers "skipped" when nothing is readable, which counts as success.
        A draft waiting, Enter, or the end of the turn means nothing goes out.
        """
        kind, history = job if isinstance(job, tuple) and len(job) == 2 else (None, None)
        if kind not in (AHEAD_OPEN, AHEAD_TURN_END) or not isinstance(history, list):
            with self._cond:
                self._note(f"idle ahead job malformed: {job!r}"[:200])
            return
        if self._ahead_unavailable or self._stop(cancel, t):
            return
        client = self._client(self.main_session)
        if client is None:
            return
        try:
            messages = self.agent.build_messages(history, "", "")
        except Exception as e:
            with self._cond:
                self._note(f"agent.build_messages failed: {type(e).__name__}: {e}")
            return
        tools, params = self._ahead_body_parts()
        # -- the last look before the request ------------------------------------------------
        if self._stop(cancel, t):
            return
        self._send_ahead(client, messages, tools, params, cancel, t, kind=kind, draft="", block="", paste=False,
                         forced=False)

    def _send_ahead(self, client, messages: list, tools, params: dict, cancel: threading.Event, t: _Turn, *,
                    kind: str, draft: str, block: str, paste: bool, forced: bool) -> str | None:
        """Send one ahead read and record it in turn ``t`` (the one place an ahead request goes out).

        Returns the reply's status ("done", "skipped", "cancelled", "error"),
        or None when the server has no ahead endpoint.
        """
        t0 = time.perf_counter()
        self._set_step(STEP_AHEAD)
        try:
            reply = client.ahead_prefill(messages, tools, cancel=cancel, **params)
        except Exception as e:
            reply = {"status": "error", "error": f"{type(e).__name__}: {e}"}
        finally:
            self._set_step(None)
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if not isinstance(reply, dict):
            reply = {"status": "error", "error": f"unexpected reply {reply!r}"[:300]}
        status = reply.get("status")
        with self._cond:
            if status == "unavailable":
                # The server has no ahead endpoint: S1 is off from here on, recorded once.
                self._ahead_unavailable = True
                t.last_ahead_draft = t.last_ahead_block = None
                t.last_ahead_files = []
                self._note("ahead prefill unavailable on this server (404): S1 is off")
                return None

            def as_int(v) -> int:
                return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else 0

            server_ms = reply.get("ms")
            t.ahead_calls.append({
                "kind": kind, "forced": bool(forced),
                "draft": draft, "block": block, "status": status if isinstance(status, str) else "error",
                "prompt_tokens": as_int(reply.get("prompt_tokens")),
                "reused_tokens": as_int(reply.get("reused_tokens")),
                "read_tokens": as_int(reply.get("read_tokens")),
                "server_ms": float(server_ms) if isinstance(server_ms, (int, float)) and not isinstance(server_ms, bool)
                else None,
                "ms": ms, "error": reply.get("error"), "paste": paste})
            # -- the expert index: the read's project differed from the engine's, so it placed experts ---
            if self.project is not None and isinstance(reply.get("placement"), dict):
                self._index_event_locked(t, "ahead", reply["placement"])
            # -- an answered read of the main conversation puts it back in the slot ------------------
            # A cancelled read (Enter came) or an error leaves the flag as it was: the slot may still
            # hold the side conversation, and the record says so at Enter.
            if status in _AHEAD_RESTORED:
                t.main_displaced = False
            return t.ahead_calls[-1]["status"]

    # =======================================================================
    # Accounting
    # =======================================================================

    def _note(self, text: str) -> None:
        """Record a one-line fact once (lock held by the caller or not needed)."""
        if text not in self.notes:
            self.notes.append(text)

    def _ahead_used(self, t: _Turn, call: dict) -> bool:
        """An ahead read counts as used when it finished, its draft is a prefix of what was sent and its
        block is the block the real request carried (its tokens then form part of the real prompt).
        An idle-time read (session open, turn end) read the turn's history up to the user message, which
        every request of the turn starts with, so it is used whenever it finished."""
        if not t.entered or call["status"] != "done":
            return False
        if call.get("kind") in (AHEAD_OPEN, AHEAD_TURN_END):
            return True
        return (t.enter_final or "").startswith(call["draft"]) and call["block"] == t.enter_block

    def _used_runs(self, t: _Turn) -> set:
        """Speculator runs whose output was used: a cache hit came from it, or it put a file in the sent block."""
        used = set()
        cache = self.tool_cache
        if cache is not None:
            for e in cache.entries():
                if e["hits"] > 0 and e["source"] is not None:
                    used.add(e["source"])
        if t.entered:
            sent = {f["path"] for f in t.enter_files}
            for e in t.block:
                if e["path"] in sent:
                    used.update(e["sources"])
        return used

    def _record_locked(self, t: _Turn) -> dict:
        """The contract's speculation block for turn ``t``."""
        ahead_ms = sum((c["server_ms"] if c["server_ms"] is not None else c["ms"]) for c in t.ahead_calls)
        used_runs = self._used_runs(t)
        wasted = 0.0
        prefix = 0
        for c in t.ahead_calls:
            if self._ahead_used(t, c):
                # What the slot holds after the read: the reused prefix plus what was read.  The server
                # holds back the draft's unfinished last word, so this is a little under prompt_tokens.
                prefix = c["reused_tokens"] + c["read_tokens"]
            else:
                wasted += c["server_ms"] if c["server_ms"] is not None else c["ms"]
        for r in t.spec_runs:
            if r["id"] not in used_runs:
                wasted += r["ms"]
        # A warm-up read's KV is thrown away by design (only expert placement survives it), so its
        # result is never used directly: all of its GPU time is speculative cost (S5's only cost).
        for w in t.warm:
            wasted += w["ms"]
        latest = t.updates[-1]["files"] if t.updates else []
        hits = t.cache_hits if t.score is not None else (self.tool_cache.hits if self.tool_cache else 0)
        misses = t.cache_misses if t.score is not None else (self.tool_cache.misses if self.tool_cache else 0)
        block_text = t.enter_block if t.entered else render_context_block(t.block)
        lookups = [e for e in t.index_events if e["status"] in _INDEX_LOOKUP]
        return {
            "ahead_calls": len(t.ahead_calls),
            "ahead_read_tokens": sum(c["read_tokens"] for c in t.ahead_calls),
            "ahead_ms": round(float(ahead_ms), 3),
            "prefix_tokens_at_enter": prefix,
            "speculator_runs": len(t.spec_runs),
            "speculator_ms": round(float(sum(r["ms"] for r in t.spec_runs)), 3),
            "predicted": [{"path": f["path"], "confidence": float(f["confidence"])} for f in latest],
            "cache_hits": hits,
            "cache_misses": misses,
            # An estimate (characters / chars_per_token), the same one the layer fits the block with.
            # abbench replaces it with the server tokenizer's count of the block it sent, after the turn.
            "context_block_tokens": int(round(len(block_text) / self.cfg.chars_per_token)),
            "warm_reads": len(t.warm),
            "wasted_ms": round(float(wasted), 3),
            "context_pointer_hits": int(t.context_pointer_hits),
            # Frozen at Enter; before Enter it is what the slot would hold if Enter came now.
            "main_parked_at_enter": bool(t.enter_parked if t.entered else t.main_displaced),
            # Frozen at Enter; before Enter it is whether an ahead read is on the wire right now.
            "ahead_in_flight_at_enter": bool(t.enter_ahead_in_flight if t.entered
                                             else (self._busy and self._step == STEP_AHEAD)),
            # The expert index: the server's lookups this turn, the level of the last, what they moved.
            "index_lookups": len(lookups),
            "index_level": lookups[-1]["level"] if lookups else "",
            "index_moved": sum(e["moved"] for e in t.index_events),
            "index_place_ms": round(float(sum(e["ms"] for e in t.index_events)), 3),
            "index_stopped": sum(1 for e in t.index_events if e["stopped"]),
        }

    def _stats_locked(self) -> dict:
        """The current turn's statistics: the contract's speculation keys at the top level, details beside them."""
        t = self._t
        cache = self.tool_cache
        entries = cache.entries() if cache is not None else []
        used_runs = self._used_runs(t)
        return {
            **self._record_locked(t),
            "turn": t.index,
            "drafts": t.drafts, "drafts_skipped": t.drafts_skipped, "jobs_cut": t.jobs_cut,
            "ahead": {"calls": [{k: v for k, v in c.items() if k not in ("draft", "block")} |
                                {"draft_chars": len(c["draft"]), "used": self._ahead_used(t, c)}
                                for c in t.ahead_calls],
                      "skipped": t.ahead_skipped, "unavailable": self._ahead_unavailable},
            "speculator": {"runs": [dict(r, used=r["id"] in used_runs) for r in t.spec_runs],
                           "updates": len(t.updates),
                           "latest": dict(t.updates[-1]) if t.updates else None},
            "tool_cache": {"entries": entries, "prefetch_calls": [dict(c) for c in t.tool_calls],
                           "unused": sum(1 for e in entries if e["hits"] == 0),
                           "hits": cache.hits if cache else 0, "misses": cache.misses if cache else 0,
                           "unavailable": self._cache_unavailable},
            "context": {"files": [{"path": e["path"], "sha256": e["sha256"]} for e in t.block],
                        "rebuilds": t.block_rebuilds, "over_budget": list(t.block_over_budget),
                        "enter_files": [dict(f) for f in t.enter_files]},
            "warm": {"reads": [dict(w) for w in t.warm],
                     "ms": round(sum(w["ms"] for w in t.warm), 3), "open": dict(self.open_stats)},
            "web": {"searches": [dict(w) for w in t.web], "cached_queries": len(self.web_results)},
            "expert_index": {"project": self.project, "events": [dict(e) for e in t.index_events],
                             "unavailable": self._index_unavailable},
            "bytes_read": t.bytes_read,
            "enter": {"entered": t.entered, "wait_ms": t.enter_wait_ms, "cancelled": t.enter_cancelled,
                      "main_displaced_now": t.main_displaced},
            "score": dict(t.score) if t.score else None,
            "notes": list(self.notes),
        }

    def _finish_turn_locked(self, actual) -> dict:
        """Score the current turn, keep its stats, clear the cache and start the next turn.

        ``actual``: the paths the real turn read (a list), a TurnResult (its
        read calls are taken), or None (unknown: the score has no recall).
        """
        t = self._t
        cache = self.tool_cache
        actual_turn = actual                     # the TurnResult itself, when one was given
        # -- the files the real turn read ---------------------------------------------
        if isinstance(actual, (list, tuple, set)):
            actual = [a for a in actual if isinstance(a, str)]
        elif actual is not None:
            actual = turn_read_files(actual)
        else:
            actual = []
        # -- score the prediction standing at enter -------------------------------------
        latest = t.updates[-1]["files"] if t.updates else []
        predicted = [f["path"] for f in latest if f["confidence"] >= self.cfg.cache_threshold]
        t.score = file_precision_recall(predicted, actual)
        t.score["actual_files"] = sorted({n for n in (normalize_rel(a) for a in actual) if n})
        # -- the agent's pointer answers (Toolbox.context_pointer), when it reported them ------------
        hits = getattr(actual_turn, "context_pointer_hits", 0)
        t.context_pointer_hits = hits if isinstance(hits, int) and not isinstance(hits, bool) and hits >= 0 else 0
        t.cache_hits = cache.hits if cache is not None else 0
        t.cache_misses = cache.misses if cache is not None else 0
        stats = self._stats_locked()
        self.turn_records.append(stats)
        # -- start the next turn ----------------------------------------------------------
        if cache is not None:
            cache.reset()
        self._t = _Turn(t.index + 1)
        self._in_turn = False
        return stats
