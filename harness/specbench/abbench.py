"""The A/B benchmark runner: every named feature config on the same sessions, cold, interleaved.

    python -m specbench.abbench --matrix configs/matrix/night-h1.json --engine L:/models/basalt-speculative
                                --out results/ [--mock --time-scale F --mock-script FILE ...]
                                [--budget-hours X] [--dry-run]

What one run does (docs/PLAN.md "Benchmark rules", docs/CONTRACT.md):

  * For each hardware profile, for each repetition, every named config runs
    once, in a balanced interleaved order: repetition 1 forward, repetition 2
    reversed, later repetitions a seeded shuffle.  Drift (temperature, file
    cache, background noise) then lands on every config alike.
  * One (hw, config, rep) "cell" = take the GPU lock, run the preflight, start a
    cold server and record its load time, run every selected session, stop the
    server.  PowerSampler and KeepAwake run for the whole run.
  * One session = a fresh sandbox copy of the workspace (at one folder per
    workspace in the cell, so a later session of the same workspace opens the
    same project), an Agent, and a Speculation built from the config's
    feature switches.  Each turn's typing
    trace is generated with a seed derived from (workspace, session, turn) only,
    so every config and every repetition replays the identical keystrokes.  The
    trace is replayed in real time; each debounce fire calls on_draft, Enter
    calls on_enter and then Agent.run_turn.  Checks are evaluated on the answer
    and the sandbox, and one turns.jsonl record is written per turn.
  * Budget: before starting, the run time is estimated from the typing
    durations plus per-turn, per-session and per-start estimates; if it does not
    fit, repetitions are dropped first (never below 2), then non-core sessions.
    After every cell the estimates are refined from measured times and the
    rest of the plan is re-fitted the same way.  Everything dropped goes to the
    manifest and the console.
  * The expert index (results.EXPERT_INDEX_CONFIGS): every cell of an index
    config starts from an empty index folder (<work>/expert-index/<run id>/
    engine, set aside to .../cells/<cell> when the cell ends).  An "indexed"
    cell first indexes each workspace its sessions use on a server of its
    own, then runs its sessions on a fresh server that loads that index; the
    pass is timed and recorded apart from the turns (index.jsonl).
  * Failures: a failed turn or a crashed server is recorded and the run goes on.
    A failed turn keeps its checks but has null ttft_ms, wall_ms and energy_j,
    so it never enters a latency or energy figure.  A sandbox that cannot be
    made or removed fails its session, not the run.
    A preflight failure before any work stops the run with a clear message; a
    preflight that keeps failing later stops it too (the run is resumable).
  * Resume: re-running with the same --out continues the newest unfinished run
    of the same matrix there (or --out may name the run folder itself) and
    skips the cells already complete.  It is refused when a config's server
    profile no longer matches the one the run recorded, or when the run has
    cells behind it but recorded no server profiles, so every cell of one run
    ran on the same servers.

Files in the run folder (results/<run_id>/):

    manifest.json   contract manifest (plan, executed order, budget, drops, preflight)
    turns.jsonl     one validated record per user turn (written when its cell completes)
    power.csv       GPU power samples (real runs; a resumed invocation writes power.resumeN.csv)
    plan.json       the current plan: matrix hash, remaining cells, estimates, drops
    state.jsonl     cell start/done events, the resume and budget bookkeeping
    speculation.jsonl  per turn: the speculation layer's full statistics (file prediction
                    score, ahead calls, cache entries, warm reads) and the agent's tool log
    events.jsonl    failures and notable events (failed turns, crashes, speculation errors)
    index.jsonl     per cell of an expert-index config: its indexing pass ("pass": files, tokens,
                    seconds, apart from every turn) and what it left in its index ("end")
    partial/        the records and speculation details of the cell in progress, one {"record", "detail"}
                    line per turn (crash safety), removed when it completes
    logs/           one server log per cold start

The modules tools.py, agent.py and speculate.py are imported when a cell runs,
through the interfaces in docs/CONTRACT.md.  Helpers shared with microbench.py
(hardware configs, manifest facts, scaled clocks, balanced orders) live here.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from specbench import REPO_ROOT, RESULTS_DIR, WORK_DIR
from specbench import hygiene, results, traces, workloads
from specbench.client import ChatClient, ChatResult, ClientError
from specbench.launcher import LauncherError, Server, config_gpus

# ===========================================================================
# Constants
# ===========================================================================

# Hardware profiles are complete server configs named after the profile.
HW_DIR = REPO_ROOT / "configs" / "hw"

# The named feature configs (docs/CONTRACT.md "Configs").  Which features
# each one switches on is defined once, by speculate.SpecConfig.named(name).
FEATURES = results.FEATURE_CONFIGS

# The budget planner never drops a hardware profile below this many repetitions.
MIN_REPS = 2

# Starting estimates for the budget planner, in seconds.  Real figures: a cold
# start is 37-41 s to loaded plus about 10 s to stop and release the cards
# (docs/LOG.md); an agent turn with a few tool round trips and a 400-700 token
# answer is about 10-20 s after Enter; a session costs a sandbox copy and the
# session-open work.  Mock figures are what the mock server takes.  Both are
# replaced by measured means as soon as the run has measured them.  An indexed
# cell (results.EXPERT_INDEX_CONFIGS) adds a second cold start, for its
# indexing pass's server, and index_ws_s per workspace the pass reads (a
# workspace is a few dozen small files, each one prefill of at most 4096
# tokens: a guess until the run measures it).
DEFAULT_ESTIMATES = {"start_s": 55.0, "turn_s": 15.0, "session_s": 3.0, "index_ws_s": 30.0}
MOCK_ESTIMATES = {"start_s": 3.0, "turn_s": 0.5, "session_s": 0.5, "index_ws_s": 1.0}

# A preflight that fails after work has started (a card still hot from the
# previous cell, a backup job waking up) is retried this often before the run stops.
PREFLIGHT_RETRIES = 6
PREFLIGHT_RETRY_WAIT_S = 30.0

# Default port of a mock run when --port is not given (real runs use the config's port).
MOCK_DEFAULT_PORT = 18104

# Debounce pause of the typing replay (docs/CONTRACT.md "Typing traces").
DEBOUNCE_MS = 400

# A replay callback later than this is worth a line in events.jsonl (on_draft must return at once).
LATE_CALLBACK_MS = 50.0

# The speculative-module names the runner needs, in import order.
SPEC_MODULES = ("tools", "agent", "speculate")

# A matrix's session orders (load_matrix): workspace by workspace (the default), or as listed.
SESSION_ORDERS = ("workspace", "listed")

# The expert index's indexing pass (results.EXPERT_INDEX_CONFIGS "indexed"): how often its progress is
# read, and how long one workspace may take before the pass is given up.
INDEX_POLL_S = 1.0
INDEX_WS_TIMEOUT_S = 1800.0
INDEX_FILE = "index.jsonl"     # per cell of an index config: its indexing pass, and what it left in the index


class BenchError(RuntimeError):
    """A usage or setup problem that stops the run before or between cells (message says why)."""


class MissingModules(BenchError):
    """One of tools.py, agent.py, speculate.py cannot be imported yet."""


# ===========================================================================
# Console
# ===========================================================================

def say(msg: str) -> None:
    """Print one line, ASCII only (anything else becomes '?'), flushed at once."""
    text = str(msg).encode("ascii", errors="replace").decode("ascii")
    print(text, flush=True)


def utc_now() -> str:
    """The current UTC time as an ISO 8601 string with seconds."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ===========================================================================
# Small shared helpers (also used by microbench.py)
# ===========================================================================

def stable_int(text: str) -> int:
    """A 63-bit integer from sha256(text): the same on every machine, Python build and run."""
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big") & ((1 << 63) - 1)


def trace_seed(workspace: str, session: str, turn: int) -> int:
    """The typing-trace seed of one turn, from (workspace, session, turn) only.

    No config, repetition or hardware name enters the seed, so every config
    of every repetition replays exactly the same keystrokes for that turn.
    """
    if not isinstance(workspace, str) or not isinstance(session, str) or not isinstance(turn, int):
        raise ValueError("trace_seed: workspace and session are strings, turn an integer")
    return stable_int(f"trace|{workspace}|{session}|{turn}")


def balanced_order(items, rep: int, salt: str = "") -> list:
    """The order ``items`` run in for repetition ``rep`` (counted from 1).

    Repetition 1 runs them as listed, repetition 2 in reverse, so a linear
    drift adds the same total to every item over the two.  Later repetitions
    use a shuffle seeded from (salt, rep), reproducible on any machine.
    """
    seq = list(items)
    if not isinstance(rep, int) or isinstance(rep, bool) or rep < 1:
        raise ValueError(f"rep must be an integer >= 1, not {rep!r}")
    if rep == 1:
        return seq
    if rep == 2:
        return seq[::-1]
    rng = random.Random(stable_int(f"order|{salt}|{rep}"))
    rng.shuffle(seq)
    return seq


def load_hw_config(name: str, hw_dir: Path | None = None) -> tuple[Path, dict]:
    """The path and JSON of hardware profile ``name`` (configs/hw/<name>.json)."""
    if not isinstance(name, str) or not name or any(c in name for c in "/\\:."):
        raise BenchError(f"hardware profile name {name!r}: a bare name such as H1")
    path = (hw_dir or HW_DIR) / f"{name}.json"
    if not path.is_file():
        raise BenchError(f"hardware profile {name}: {path} does not exist")
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError) as e:
        raise BenchError(f"hardware profile {name}: cannot read {path} ({e})") from None
    if not isinstance(cfg, dict) or not isinstance(cfg.get("models"), list) or not cfg["models"]:
        raise BenchError(f"hardware profile {name}: {path} has no models list")
    return path, cfg


def profile_config_name(hw: str, profile: str, variant: str = "") -> str:
    """The file name of an effective server config written for a run: <hw>-<profile>.json, or
    <hw>-<profile>-<variant>.json ("index": the profile with the expert index; "indexer": the server of an
    indexed cell's indexing pass)."""
    return f"{hw}-{profile}-{variant}.json" if variant else f"{hw}-{profile}.json"


# ---------------------------------------------------------------------------
# Config keys the engine's server resolves against the config file's own
# folder (serve/config.py CONFIG_PATHS in the engine tree), in any section that
# takes them: "server", "engine" and every model entry.  A copy of the config
# in another folder must therefore hold none of them as a relative path.
# ---------------------------------------------------------------------------
CONFIG_PATH_KEYS = ("model", "tokenizer", "image-dir")


def config_key_name(key) -> str:
    """A config key as the engine's server compares it: trimmed, lower case, "_" as "-", no leading "--".

    The same normalisation as serve/config.py config_name, so "Image_Dir"
    and "image-dir" are one key here as they are there.
    """
    name = str(key).strip().lower().replace("_", "-")
    return name[2:] if name.startswith("--") else name


def check_relocatable(hw: str, profile: str, effective: dict, overlay: dict | None = None) -> None:
    """Refuse (BenchError) a profile copy of a config whose meaning would change in another folder.

    ``overlay``: the engine keys laid over the copy (the profile's own,
    results.SERVER_PROFILES, when None).

    Two things change when the file moves or the overlay is laid on it:

      * a relative path under a CONFIG_PATH_KEYS key (server section, engine
        section or a model entry) would be resolved against the run's
        server-configs folder instead of configs/hw/, so the copy's configs
        would read different files than the base profile's;
      * a model entry that sets one of the profile's overlay keys wins over
        the engine section (model entry settings win), so the overlay would
        silently not apply to that model.
    """
    keys = results.SERVER_PROFILES.get(profile, {}) if overlay is None else overlay
    overlay = {config_key_name(k): k for k in keys}
    sections = [("server", effective.get("server")), ("engine", effective.get("engine"))]
    sections += [(f"models[{i}]", e) for i, e in enumerate(effective.get("models") or [])]
    for where, section in sections:
        if section is None:
            continue
        if not isinstance(section, dict):
            raise BenchError(f"hardware profile {hw}: {where} must be an object")
        for key, value in section.items():
            name = config_key_name(key)
            # -- a path the engine resolves next to the config file: must be absolute -------------
            if name in CONFIG_PATH_KEYS:
                for item in value if isinstance(value, list) else [value]:
                    path_ok = isinstance(item, str) and bool(item.strip()) \
                        and Path(os.path.expanduser(item)).is_absolute()
                    if not path_ok:
                        raise BenchError(f"hardware profile {hw}: {where}.{key} must be an absolute path for the "
                                         f"{profile} server profile's copy of the config (the server resolves a "
                                         f"relative one against the copy's folder), not {item!r}")
            # -- a model entry overriding the profile's own engine key ------------------------------
            if where.startswith("models[") and name in overlay:
                raise BenchError(f"hardware profile {hw}: {where}.{key} would override the {profile} server "
                                 f"profile's engine key {overlay[name]!r} (a model entry's settings win over the "
                                 f"engine section); remove it from the hardware profile")


def profile_server_config(hw: str, config: str, base_path: Path, base: dict,
                          out_dir: Path, index_dir=None) -> tuple[Path, dict, str]:
    """(config file to start the server with, its JSON, profile name) for feature ``config`` on ``hw``; writes nothing.

    A config on the "base" server profile without the expert index starts
    from configs/hw/<hw>.json itself.  Any other config's engine keys
    (results.engine_overlay: its profile's, plus the expert index naming
    ``index_dir``) are laid over a copy that lives in ``out_dir`` (the run's
    folder, never configs/), one file per (hw, profile, index or not) shared
    by every config on it; that copy is checked by check_relocatable() first.
    """
    try:
        profile = results.server_profile(config)
        overlay = results.engine_overlay(config, index_dir)
        effective = results.effective_server_config(base, config, index_dir)
    except results.ResultsError as e:
        raise BenchError(f"server config of {hw}/{config}: {e}") from None
    if not overlay:
        return Path(base_path), effective, profile
    # -- a copy moves the file and adds the overlay: both must leave the config's meaning alone ------
    check_relocatable(hw, profile, effective, overlay)
    # the per-file lookup is a server key of its own, so its configs get a config file of their own
    variant = ""
    if results.index_mode(config):
        more = results.server_overlay(config)
        variant = ("index-kinds" if results.INDEX_KINDS_KEY in more else
                   "index-files" if results.INDEX_FILES_KEY in more else "index")
    return Path(out_dir) / profile_config_name(hw, profile, variant), effective, profile


def indexer_server_config(hw: str, config: str, base: dict, out_dir: Path, index_dir) -> tuple[Path, dict] | None:
    """(config file, its JSON) of the indexing pass's server of an "indexed" config on ``hw`` (None for any other
    config): the hardware profile with results.indexer_overlay() laid over a copy in ``out_dir``; writes nothing."""
    try:
        overlay = results.indexer_overlay(config, index_dir)
        if overlay is None:
            return None
        effective = results.lay_overlay(base, overlay)
    except results.ResultsError as e:
        raise BenchError(f"indexer server config of {hw}/{config}: {e}") from None
    profile = results.server_profile(config)
    check_relocatable(hw, profile, effective, overlay)
    return Path(out_dir) / profile_config_name(hw, profile, "indexer"), effective


def profile_config_text(effective: dict) -> str:
    """The exact bytes (as text) a profile copy of a server config is written with."""
    return json.dumps(effective, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


def write_config_copy(path: Path, effective: dict, what: str) -> None:
    """Write a server config copy once per run, atomically.

    A file already there with the same bytes (a resumed run) is left alone;
    one with different bytes is never overwritten (BenchError naming the
    path and ``what`` it holds), since cells that already ran started from it.
    """
    text = profile_config_text(effective)
    # -- an existing copy: the same bytes, or a refusal -----------------------------------------
    if path.exists():
        try:
            current = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise BenchError(f"cannot read the existing server config {path} ({e}); it is left as it is") from None
        if current != text:
            raise BenchError(f"{path} already holds a different {what} (the hardware profile or "
                             f"results.SERVER_PROFILES changed since it was written); it is not overwritten: "
                             f"finish this run with the old config or start a new one with --new")
        return
    # -- a new copy, written atomically -----------------------------------------------------------
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def write_profile_config(hw: str, config: str, base_path: Path, base: dict, out_dir: Path,
                         index_dir=None) -> tuple[Path, dict, str]:
    """profile_server_config(), and the profile copy written to ``out_dir`` when the config needs one
    (write_config_copy)."""
    path, effective, profile = profile_server_config(hw, config, base_path, base, out_dir, index_dir)
    if Path(path) != Path(base_path):
        write_config_copy(path, effective, f"{profile} server config for {hw}")
    return path, effective, profile


def profile_text(config: str) -> str:
    """A config's server profile for the console: "base", "cache (conversation-cache-mib 8192)", and the
    expert index when the config runs with it ("base + expert-index (indexed)")."""
    profile = results.server_profile(config)
    overlay = results.SERVER_PROFILES[profile]
    keys = ", ".join(f"{k} {v}" for k, v in overlay.items())
    text = f"{profile} ({keys})" if keys else profile
    mode = results.index_mode(config)
    more = results.server_overlay(config) if mode else {}
    if results.INDEX_FILES_KEY in more:
        mode += ", per file"
    if results.INDEX_KINDS_KEY in more:
        mode += ", by kind of work"
    return f"{text} + {results.INDEX_KEY} ({mode})" if mode else text


def config_alias(cfg: dict) -> str:
    """The model name requests carry: the first model entry's alias (the server accepts it)."""
    models = cfg.get("models") if isinstance(cfg, dict) else None
    entry = models[0] if isinstance(models, list) and models and isinstance(models[0], dict) else {}
    alias = entry.get("alias")
    return alias if isinstance(alias, str) and alias.strip() else "basalt"


def config_port(cfg: dict) -> int | None:
    """The port a server config names (server.port), or None."""
    server = cfg.get("server") if isinstance(cfg, dict) else None
    port = server.get("port") if isinstance(server, dict) else None
    return port if isinstance(port, int) and not isinstance(port, bool) and 1 <= port <= 65535 else None


def git_state(path: Path) -> dict:
    """{"commit", "dirty"} of the git checkout at ``path`` using read-only git commands only.

    ``--no-optional-locks`` keeps ``git status`` from refreshing the index, so
    reading the state never writes to the repository.
    """
    out = {"path": str(path), "commit": None, "dirty": None}
    head = hygiene.run_command(["git", "-C", str(path), "rev-parse", "HEAD"])
    if head:
        out["commit"] = head.strip()
    status = hygiene.run_command(["git", "--no-optional-locks", "-C", str(path), "status", "--porcelain",
                                  "--untracked-files=no"])
    if status is not None:
        out["dirty"] = bool(status.strip())
    return out


def model_facts(cfg: dict) -> dict:
    """{"file", "size_bytes", "path"} of the model pack a config names (stat only, never opened)."""
    models = cfg.get("models") if isinstance(cfg, dict) else None
    entry = models[0] if isinstance(models, list) and models and isinstance(models[0], dict) else {}
    raw = entry.get("model")
    if not isinstance(raw, str) or not raw:
        return {"file": None, "size_bytes": None, "path": None}
    p = Path(raw)
    try:
        size = p.stat().st_size if p.is_file() else None
    except OSError:
        size = None
    return {"file": p.name, "size_bytes": size, "path": raw}


def gpu_facts_for(gpus: list[int], mock: bool) -> list[dict]:
    """The manifest's per-GPU facts; a mock run records the indices only (nvidia-smi is not asked)."""
    if mock:
        return hygiene.gpu_facts(gpus, runner=lambda _args: None)
    return hygiene.gpu_facts(gpus)


class ScaledClock:
    """A replay clock whose time runs ``1/scale`` times faster than real time (mock runs only).

    ``now()`` reports virtual seconds and ``sleep_until(t)`` sleeps until the
    real moment that virtual time ``t`` maps to, so traces.replay keeps its
    absolute schedule while the typing finishes ``scale`` times as long.
    """

    def __init__(self, scale: float, real=None):
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not 0.0 < scale <= 1.0:
            raise ValueError(f"time scale must be in (0, 1], not {scale!r}")
        self.scale = float(scale)
        self.real = real if real is not None else traces.RealClock()
        self.origin: float | None = None

    def _real_now(self) -> float:
        return self.real.now()

    def now(self) -> float:
        real = self._real_now()
        if self.origin is None:
            self.origin = real
        return self.origin + (real - self.origin) / self.scale

    def sleep_until(self, target: float) -> None:
        if self.origin is None:
            self.origin = self._real_now()
        self.real.sleep_until(self.origin + (target - self.origin) * self.scale)


def import_spec_modules(modules: dict | None = None, names: tuple = SPEC_MODULES) -> dict:
    """The ``names`` modules ({"tools", "agent", "speculate"} by default): ``modules`` when given, else imported.

    MissingModules names every module that cannot be imported yet, with the
    import error, so a run that cannot work stops before it starts a server.
    """
    if modules is not None:
        missing = [m for m in names if m not in modules]
        if missing:
            raise MissingModules(f"modules: missing {', '.join(missing)}")
        return dict(modules)
    out, problems = {}, []
    for name in names:
        try:
            out[name] = importlib.import_module(f"specbench.{name}")
        except ImportError as e:
            problems.append(f"specbench.{name} ({e})")
    if problems:
        raise MissingModules("cannot import " + "; ".join(problems))
    return out


def agent_system_prompt(agent_mod) -> str:
    """The agent's system prompt, from agent.load_system_prompt() (prompts/agent_system.md).

    One prompt for every workspace and config, so the prompt prefix every
    config reads is the same bytes.  BenchError when it cannot be loaded.
    """
    loader = getattr(agent_mod, "load_system_prompt", None)
    if not callable(loader):
        raise BenchError("specbench.agent has no load_system_prompt()")
    try:
        text = loader()
    except (OSError, ValueError) as e:
        raise BenchError(f"the agent system prompt cannot be loaded: {e}") from None
    if not isinstance(text, str) or not text.strip():
        raise BenchError("the agent system prompt is empty")
    return text


def _get(obj, *names, default=None):
    """The first present field of ``names`` on a dict or an object, else ``default``."""
    for n in names:
        if isinstance(obj, dict):
            if n in obj:
                return obj[n]
        elif obj is not None and hasattr(obj, n):
            return getattr(obj, n)
    return default


def is_num(v) -> bool:
    """A finite int or float that is not a bool."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def write_json_atomic(path: Path, obj) -> None:
    """Write JSON to ``path`` through a temp file and a rename, so a reader never sees half of it."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_jsonl(path: Path, obj) -> None:
    """Append one JSON line, flushed and fsynced."""
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=True, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict]:
    """Every JSON object line of ``path`` (missing file: empty list; a torn last line is skipped)."""
    out = []
    if not path.is_file():
        return out
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    for n, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            if n == len(lines) - 1:
                continue                                  # a line torn by a crash mid-write
            raise BenchError(f"{path}: line {n + 1} is not JSON") from None
        if isinstance(obj, dict):
            out.append(obj)
    return out


# ===========================================================================
# Matrix
# ===========================================================================

def load_matrix(path, hw_dir: Path | None = None) -> dict:
    """Read and validate a benchmark matrix (docs/CONTRACT.md "Configs").

    ``{"hw": [...], "configs": [...], "reps": N, "sessions": "core" | "all" |
    [session ids], "budget_hours": X}``, optionally ``"session_order":
    "workspace" | "listed"`` and ``"max_round_trips": N``.  A list of session
    ids narrows the run to those sessions (the smoke matrix uses one);
    "listed" runs them in the list's order (select_sessions), else workspace
    by workspace.  ``max_round_trips`` is the most requests one turn may send
    (the agent's default when absent).  Every problem is reported at once.
    """
    p = Path(path)
    try:
        with open(p, "r", encoding="utf-8") as f:
            m = json.load(f)
    except FileNotFoundError:
        raise BenchError(f"matrix file not found: {p}") from None
    except (OSError, ValueError) as e:
        raise BenchError(f"matrix {p}: cannot read JSON ({e})") from None
    problems = []
    if not isinstance(m, dict):
        raise BenchError(f"matrix {p}: expected a JSON object")
    extra = sorted(set(m) - {"hw", "configs", "reps", "sessions", "budget_hours", "session_order",
                             "max_round_trips"})
    if extra:
        problems.append(f"unexpected key(s) {', '.join(extra)}")
    # -- the most requests one turn may send; absent keeps the agent's own default ----------------
    cap = m.get("max_round_trips")
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or not 1 <= cap <= 64):
        problems.append(f"max_round_trips: an integer from 1 to 64, not {cap!r}")
    order = m.get("session_order", "workspace")
    if order not in SESSION_ORDERS:
        problems.append(f"session_order: one of {', '.join(map(repr, SESSION_ORDERS))}, not {order!r}")
    elif order == "listed" and not isinstance(m.get("sessions"), list):
        problems.append("session_order \"listed\" needs sessions as a list of session ids")
    # -- hardware profiles ---------------------------------------------------
    hw = m.get("hw")
    if not isinstance(hw, list) or not hw or not all(isinstance(h, str) and h for h in hw):
        problems.append("hw: a non-empty list of hardware profile names (configs/hw/<name>.json)")
    elif len(set(hw)) != len(hw):
        problems.append("hw: lists a profile twice")
    else:
        for h in hw:
            try:
                load_hw_config(h, hw_dir)
            except BenchError as e:
                problems.append(str(e))
    # -- feature configs -------------------------------------------------------
    cfgs = m.get("configs")
    if not isinstance(cfgs, list) or not cfgs:
        problems.append(f"configs: a non-empty list of {', '.join(FEATURES)}")
    else:
        bad = [c for c in cfgs if c not in FEATURES]
        if bad:
            problems.append(f"configs: unknown {bad!r} (one of {', '.join(FEATURES)})")
        if len(set(map(str, cfgs))) != len(cfgs):
            problems.append("configs: lists a config twice")
    # -- repetitions, sessions, budget ---------------------------------------------
    reps = m.get("reps")
    if isinstance(reps, bool) or not isinstance(reps, int) or not 1 <= reps <= 100:
        problems.append(f"reps: an integer 1..100, not {reps!r}")
    sess = m.get("sessions")
    if isinstance(sess, list):
        if not sess or not all(isinstance(s, str) and s for s in sess) or len(set(sess)) != len(sess):
            problems.append("sessions: a list of distinct session ids")
    elif sess not in ("core", "all"):
        problems.append(f"sessions: \"core\", \"all\" or a list of session ids, not {sess!r}")
    bh = m.get("budget_hours")
    if not is_num(bh) or bh <= 0:
        problems.append(f"budget_hours: a positive number, not {bh!r}")
    if problems:
        raise BenchError(f"matrix {p}: " + "; ".join(problems))
    return m


def select_sessions(spec, workspaces: dict, order: str = "workspace") -> list[dict]:
    """The sessions a matrix selects, as {"workspace", "session", "core"} in a fixed order.

    Order: workspaces in workloads.ALL_WORKSPACE_IDS order, sessions in file
    order.  "core" takes the core sessions and "all" every session of the seven
    benchmark workspaces, a list exactly those ids (each must exist once; the
    only way to an extra workspace's sessions).  ``order`` "listed" keeps a list's own
    order instead, so a matrix can come back to a workspace after others (the
    expert index).
    """
    out = []
    for ws_id in workloads.ALL_WORKSPACE_IDS:
        ws = workspaces.get(ws_id)
        if ws is None:
            continue
        # a workspace outside the benchmark's seven is reached by a listed id only: "core" and "all" stay the seven
        extra = ws_id in workloads.EXTRA_WORKSPACE_IDS
        for s in ws.sessions:
            named = isinstance(spec, list) and s["id"] in spec
            if named or (not extra and (spec == "all" or (spec == "core" and s["core"]))):
                out.append({"workspace": ws_id, "session": s["id"], "core": bool(s["core"])})
    if isinstance(spec, list):
        found = {s["session"] for s in out}
        missing = [s for s in spec if s not in found]
        if missing:
            raise BenchError(f"sessions not found in any workspace: {', '.join(missing)}")
        if order == "listed":
            listed = {sid: i for i, sid in enumerate(spec)}
            out.sort(key=lambda s: listed[s["session"]])
    if not out:
        raise BenchError("the matrix selects no sessions")
    return out


def turn_paste_text(ws, turn: dict) -> str | None:
    """The pasted file's text for a paste_then_instruct turn, else None."""
    if turn.get("typing") != "paste_then_instruct":
        return None
    return (ws.tree / turn["paste_file"]).read_text(encoding="utf-8")


def turn_trace(ws, session: dict, turn_index: int) -> list[dict]:
    """The seeded typing trace of one turn (identical for every config and repetition)."""
    turn = session["turns"][turn_index]
    seed = trace_seed(ws.id, session["id"], turn_index)
    return traces.generate(turn["user"], turn["typing"], turn["wpm"], seed, paste_text=turn_paste_text(ws, turn))


def typing_seconds(workspaces: dict, sessions: list[dict], time_scale: float = 1.0) -> dict:
    """{(workspace, session): [seconds of typing per turn]} at the given time scale."""
    out = {}
    for ref in sessions:
        ws = workspaces[ref["workspace"]]
        s = ws.session(ref["session"])
        out[(ref["workspace"], ref["session"])] = [turn_trace(ws, s, i)[-1]["t_ms"] / 1000.0 * time_scale
                                                   for i in range(len(s["turns"]))]
    return out


# ===========================================================================
# Plan and budget
# ===========================================================================

def cell_key(cell: dict) -> tuple:
    """(hw, config, rep): the identity of one cold-server cell."""
    return (cell["hw"], cell["config"], cell["rep"])


def cell_name(cell) -> str:
    """A file-safe name of a cell: H1-B0-r1."""
    hw, cfg, rep = cell_key(cell) if isinstance(cell, dict) else cell
    return f"{hw}-{cfg}-r{rep}"


def build_cells(hw_list: list, configs: list, reps: int, sessions: list[dict]) -> list[dict]:
    """Every (hw, rep, config) cell in run order: hardware outermost, then repetitions, then balanced configs."""
    cells = []
    for hw in hw_list:
        for rep in range(1, reps + 1):
            for cfg in balanced_order(configs, rep, salt=hw):
                cells.append({"hw": hw, "config": cfg, "rep": rep, "sessions": [dict(s) for s in sessions]})
    return cells


def cell_workspaces(cell: dict) -> list[str]:
    """The workspaces of a cell's sessions, each once, in the order the cell first meets them."""
    return list(dict.fromkeys(s["workspace"] for s in cell["sessions"]))


def estimate_cell_s(cell: dict, typing_s: dict, est: dict) -> float:
    """Seconds one cell is expected to take: start + per session (setup + per turn (typing + work)), and for an
    indexed cell its indexing pass (a second start + index_ws_s per workspace)."""
    total = float(est["start_s"])
    for s in cell["sessions"]:
        total += float(est["session_s"])
        for t in typing_s.get((s["workspace"], s["session"]), []):
            total += t + float(est["turn_s"])
    if results.index_mode(cell["config"]) == "indexed":
        per_ws = est.get("index_ws_s", DEFAULT_ESTIMATES["index_ws_s"])
        total += float(est["start_s"]) + float(per_ws) * len(cell_workspaces(cell))
    return total


def estimate_total_s(cells: list[dict], typing_s: dict, est: dict, skip: set = frozenset()) -> float:
    """Seconds the cells not in ``skip`` are expected to take."""
    return sum(estimate_cell_s(c, typing_s, est) for c in cells if cell_key(c) not in skip)


def fit_budget(cells: list[dict], budget_s: float, typing_s: dict, est: dict, started: set = frozenset(),
               min_reps: int = MIN_REPS) -> list[dict]:
    """Shrink ``cells`` in place until the not-yet-started part fits ``budget_s``; returns what was dropped.

    Order (docs/PLAN.md): whole repetitions first, highest first, never taking
    a hardware profile below ``min_reps`` (or below what it asked for when that
    is fewer), and never a repetition that has started; then non-core
    sessions, last first, from every cell of each repetition none of whose
    cells has started.  A session therefore goes from all configs of a
    repetition or from none, so within one repetition every config runs the
    same sessions.  When nothing is left to drop the plan stays over budget
    and the last entry says so.  Each entry records what went, which cells it
    touched and the estimate before and after.
    """
    drops: list[dict] = []

    def remaining() -> float:
        return estimate_total_s(cells, typing_s, est, started)

    def open_groups() -> set:
        # (hw, rep) groups none of whose cells has started: only these may lose a session.
        begun = {(c["hw"], c["rep"]) for c in cells if cell_key(c) in started}
        return {(c["hw"], c["rep"]) for c in cells} - begun

    # -- 1. repetitions -----------------------------------------------------------
    while remaining() > budget_s:
        cands = []
        for hw in dict.fromkeys(c["hw"] for c in cells):
            reps = sorted({c["rep"] for c in cells if c["hw"] == hw})
            if len(reps) <= min_reps:
                continue
            top = reps[-1]
            if any(cell_key(c) in started for c in cells if c["hw"] == hw and c["rep"] == top):
                continue
            cands.append((top, hw))
        if not cands:
            break
        top = max(r for r, _ in cands)
        for r, hw in cands:
            if r != top:
                continue
            before = remaining()
            gone = [c for c in cells if c["hw"] == hw and c["rep"] == r]
            cells[:] = [c for c in cells if not (c["hw"] == hw and c["rep"] == r)]
            drops.append({"what": "repetition", "hw": hw, "rep": r, "cells": [cell_name(c) for c in gone],
                          "estimate_before_s": round(before, 1), "estimate_after_s": round(remaining(), 1),
                          "budget_s": round(budget_s, 1)})
    # -- 2. non-core sessions -------------------------------------------------------
    while remaining() > budget_s:
        groups = open_groups()
        pending = [c for c in cells if (c["hw"], c["rep"]) in groups]
        order = []
        for c in pending:
            for s in c["sessions"]:
                k = (s["workspace"], s["session"])
                if not s["core"] and k not in order:
                    order.append(k)
        if not order:
            break
        ws_id, sid = order[-1]
        before = remaining()
        touched = []
        for c in pending:
            n = len(c["sessions"])
            c["sessions"] = [s for s in c["sessions"] if (s["workspace"], s["session"]) != (ws_id, sid)]
            if len(c["sessions"]) != n:
                touched.append(cell_name(c))
        drops.append({"what": "session", "workspace": ws_id, "session": sid, "cells": touched,
                      "estimate_before_s": round(before, 1), "estimate_after_s": round(remaining(), 1),
                      "budget_s": round(budget_s, 1)})
    # -- 3. still over: say so ----------------------------------------------------------
    if remaining() > budget_s:
        drops.append({"what": "over_budget", "cells": [], "estimate_before_s": round(remaining(), 1),
                      "estimate_after_s": round(remaining(), 1), "budget_s": round(budget_s, 1),
                      "note": "nothing more may be dropped; the run will take longer than the budget"})
    return drops


def describe_drop(d: dict) -> str:
    """One console line for a budget drop."""
    if d["what"] == "repetition":
        head = f"dropped repetition {d['rep']} of {d['hw']} ({len(d['cells'])} cells)"
    elif d["what"] == "session":
        head = f"dropped non-core session {d['workspace']}/{d['session']} from {len(d['cells'])} cells"
    else:
        head = "still over budget after every allowed drop"
    return (f"{head}: estimate {d['estimate_before_s'] / 3600:.2f} h -> {d['estimate_after_s'] / 3600:.2f} h, "
            f"budget {d['budget_s'] / 3600:.2f} h")


def refine_estimates(defaults: dict, done_events: list[dict]) -> dict:
    """The planner's estimates: measured means from completed cells where there are any, else the defaults."""
    est = dict(defaults)
    starts = [e["start_s"] for e in done_events if is_num(e.get("start_s"))]
    # an indexing pass's server is one more cold start
    starts += [e["index_start_s"] for e in done_events if is_num(e.get("index_start_s"))]
    turns = [x for e in done_events for x in e.get("turn_overheads_s") or [] if is_num(x)]
    sess = [x for e in done_events for x in e.get("session_overheads_s") or [] if is_num(x)]
    # the indexing passes' reading time over the workspaces they read
    read_s = sum(e["index_read_s"] for e in done_events if is_num(e.get("index_read_s"))
                 and is_num(e.get("index_workspaces")) and e["index_workspaces"] > 0)
    read_ws = sum(e["index_workspaces"] for e in done_events if is_num(e.get("index_read_s"))
                  and is_num(e.get("index_workspaces")) and e["index_workspaces"] > 0)
    if starts:
        est["start_s"] = sum(starts) / len(starts)
    if turns:
        est["turn_s"] = max(0.0, sum(turns) / len(turns))
    if sess:
        est["session_s"] = max(0.0, sum(sess) / len(sess))
    if read_ws:
        est["index_ws_s"] = max(0.0, read_s / read_ws)
    return est


# ===========================================================================
# Turn record helpers
# ===========================================================================

def speculation_block(stats) -> tuple[dict, list[str]]:
    """The contract's speculation block from Speculation.stats(); returns (block, problems).

    Keys the contract does not know are ignored; values of the wrong kind are
    left at their blank value and reported, so a bad counter never breaks the
    record and never goes unnoticed.
    """
    out = results.blank_speculation()
    problems = []
    if not isinstance(stats, dict):
        if stats is not None:
            problems.append(f"stats() returned {type(stats).__name__}, not a dict")
        return out, problems
    for key, (kind, _nullable) in results.SPECULATION_KEYS.items():
        if key not in stats:
            continue
        v = stats[key]
        if kind == "int":
            if is_num(v) and v >= 0 and float(v).is_integer():
                out[key] = int(v)
            else:
                problems.append(f"{key}={v!r} is not a count")
        elif kind == "num":
            if is_num(v) and v >= 0:
                out[key] = float(v)
            else:
                problems.append(f"{key}={v!r} is not a non-negative number")
        elif kind == "bool":
            if isinstance(v, bool):
                out[key] = v
            else:
                problems.append(f"{key}={v!r} is not true or false")
        elif key == "index_level":
            if v in results.INDEX_LEVELS:
                out[key] = v
            else:
                problems.append(f"{key}={v!r} is not one of {', '.join(map(repr, results.INDEX_LEVELS))}")
        elif key == "predicted":
            preds = []
            for item in v if isinstance(v, list) else []:
                path, conf = _get(item, "path"), _get(item, "confidence")
                if isinstance(path, str) and path and is_num(conf) and 0.0 <= conf <= 1.0:
                    preds.append({"path": path, "confidence": float(conf)})
                else:
                    problems.append(f"predicted entry {item!r} dropped (needs path and confidence 0..1)")
            if not isinstance(v, list):
                problems.append(f"predicted={v!r} is not a list")
            out[key] = preds
    return out, problems


def tool_call_entries(calls) -> list[dict]:
    """The contract's tool_calls[] from what the agent reported: {"tool", "args", "cached", "ms"}."""
    out = []
    for c in calls if isinstance(calls, list) else []:
        if not isinstance(c, dict) and hasattr(c, "__dict__"):
            c = vars(c)
        if not isinstance(c, dict):
            continue
        fn = c.get("function") if isinstance(c.get("function"), dict) else {}
        name = c.get("tool") or c.get("name") or fn.get("name") or ""
        args = c.get("args", fn.get("arguments", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                args = {"raw": args}
        if not isinstance(args, dict):
            args = {"raw": str(args)}
        ms = c.get("ms")
        out.append({"tool": str(name), "args": args, "cached": bool(c.get("cached", False)),
                    "ms": float(ms) if is_num(ms) and ms >= 0 else 0.0})
    return out


def request_entries(reqs, client: ChatClient | None) -> tuple[list[dict], list]:
    """The contract's requests[] and the ChatResults behind them.

    Each ChatResult first has its chunks counted with the server's tokenizer
    (that is what p5_roll32_tok_s needs); a counting failure leaves the p5 at
    null.  Entries that are already request records pass through.
    """
    entries, chat_results = [], []
    for r in reqs if isinstance(reqs, list) else []:
        if isinstance(r, ChatResult):
            if client is not None and r.chunks:
                try:
                    client.count_chunk_tokens(r)
                except ClientError:
                    pass
            entries.append(r.request_record())
            chat_results.append(r)
        elif isinstance(r, dict) and set(results.REQUEST_KEYS) <= set(r):
            entries.append({k: r[k] for k in results.REQUEST_KEYS})
    return entries, chat_results


def turn_identity(rec: dict) -> tuple:
    """(hw, config, rep, workspace, session, turn): what names one turn in turns.jsonl and speculation.jsonl."""
    return tuple(rec.get(k) for k in ("hw", "config", "rep", "workspace", "session", "turn"))


def strip_system(messages) -> list:
    """A message list without its leading system message(s): history is everything after the system prompt."""
    msgs = list(messages) if isinstance(messages, list) else []
    while msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
        msgs.pop(0)
    return msgs


def jsonable(obj):
    """``obj`` as plain JSON data: unknown types become their str(), NaN and infinities become null."""
    def clean(v):
        if isinstance(v, float) and not math.isfinite(v):
            return None
        if isinstance(v, dict):
            return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple, set)):
            return [clean(x) for x in v]
        if v is None or isinstance(v, (str, int, float, bool)):
            return v
        return str(v)
    return clean(obj)


# ===========================================================================
# The runner
# ===========================================================================

class Bench:
    """One abbench run: plan, resume, cells, sessions, turns, manifest.

    ``modules`` replaces the imported tools/agent/speculate modules,
    ``preflight_fn(gpus) -> report`` the preflight (mock runs default to a
    recorded no-op, since no GPU is used), ``fixtures`` the workspaces folder.
    """

    def __init__(self, matrix_path, engine_dir, out_dir, mock: bool = False, time_scale: float = 1.0,
                 budget_hours: float | None = None, dry_run: bool = False, port: int | None = None,
                 new_run: bool = False, fixtures=None, modules: dict | None = None, preflight_fn=None,
                 hw_dir: Path | None = None, sandbox_root: Path | None = None, mock_scripts: list | None = None,
                 index_root: Path | None = None):
        # -- arguments ------------------------------------------------------------
        self.mock = bool(mock)
        # Scripted replies of the mock engine (one per request, the last repeating); None keeps the
        # mock's own default reply.  They exist so a mock run can drive tool calls and parseable
        # speculator replies through every code path; a real run has no use for them.
        if mock_scripts is not None:
            if not self.mock:
                raise BenchError("--mock-script is for --mock runs only")
            if not isinstance(mock_scripts, list) or not mock_scripts                     or not all(isinstance(x, str) and x.strip() for x in mock_scripts):
                raise BenchError("mock scripts: a non-empty list of non-empty texts")
        self.mock_scripts = list(mock_scripts) if mock_scripts is not None else None
        if isinstance(time_scale, bool) or not is_num(time_scale) or not 0.0 < float(time_scale) <= 1.0:
            raise BenchError(f"--time-scale must be in (0, 1], not {time_scale!r}")
        self.time_scale = float(time_scale)
        if not self.mock and self.time_scale != 1.0:
            raise BenchError("--time-scale is for --mock runs only: real runs replay typing in real time")
        if budget_hours is not None and (not is_num(budget_hours) or budget_hours <= 0):
            raise BenchError(f"--budget-hours must be a positive number, not {budget_hours!r}")
        self.dry_run = bool(dry_run)
        self.new_run = bool(new_run)
        self.hw_dir = hw_dir or HW_DIR
        self.matrix_path = Path(matrix_path).resolve()
        self.matrix = load_matrix(self.matrix_path, self.hw_dir)
        with open(self.matrix_path, "rb") as f:
            self.matrix_sha = hashlib.sha256(f.read()).hexdigest()
        self.budget_hours = float(budget_hours) if budget_hours is not None else float(self.matrix["budget_hours"])
        self.engine_dir = Path(engine_dir).resolve() if engine_dir else None
        if self.engine_dir is None or not (self.engine_dir / "serve" / "server.py").is_file():
            raise BenchError(f"--engine {engine_dir!r} is not a Basalt engine tree (no serve/server.py)")
        self.out_dir = Path(out_dir).resolve()
        self.fixtures = Path(fixtures) if fixtures is not None else None
        self.modules_override = modules
        self.preflight_fn = preflight_fn
        self.sandbox_root = Path(sandbox_root) if sandbox_root is not None else WORK_DIR / "sandboxes"
        # -- the expert index: each run's index folders live under <index_root>/<run id> (index_dir()) ---
        self.index_root = (Path(index_root) if index_root is not None else WORK_DIR / "expert-index").resolve()
        self.index_configs = [c for c in self.matrix["configs"] if results.index_mode(c)]
        if self.mock and self.index_configs:
            raise BenchError(f"{', '.join(self.index_configs)} need(s) the expert index, which the mock server "
                             f"does not have; run them on a real server")
        # -- hardware profiles -------------------------------------------------------
        self.hw_configs: dict[str, tuple[Path, dict]] = {h: load_hw_config(h, self.hw_dir)
                                                          for h in self.matrix["hw"]}
        # (hw, config) -> (config file, effective server config, profile name); filled by run()
        self.server_cfgs: dict[tuple[str, str], tuple[Path, dict, str]] = {}
        # (hw, config) -> (config file, effective config) of an indexed config's indexing pass; filled by run()
        self.indexer_cfgs: dict[tuple[str, str], tuple[Path, dict]] = {}
        self.port_override = port
        if port is not None and (isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535):
            raise BenchError(f"--port must be 1..65535, not {port!r}")
        # -- workspaces and sessions ---------------------------------------------------
        self.workspaces = {}
        for ws_id in workloads.ALL_WORKSPACE_IDS:
            # an extra workspace is optional: a fixtures folder without it runs everything but that workspace's sessions
            if ws_id in workloads.EXTRA_WORKSPACE_IDS and not workloads.workspace_dir(ws_id, self.fixtures).is_dir():
                continue
            try:
                self.workspaces[ws_id] = workloads.load(ws_id, self.fixtures)
            except workloads.WorkloadError as e:
                raise BenchError(f"workspace {ws_id} does not validate: {e}") from None
        self.sessions = select_sessions(self.matrix["sessions"], self.workspaces,
                                        self.matrix.get("session_order", "workspace"))
        self.typing_s = typing_seconds(self.workspaces, self.sessions, self.time_scale)
        self.defaults = dict(MOCK_ESTIMATES if self.mock else DEFAULT_ESTIMATES)
        # -- run state (filled by prepare()) ----------------------------------------------
        self.run_dir: Path | None = None
        self.run_id: str | None = None
        self.plan: dict | None = None
        self.manifest: dict | None = None
        self.resumed = False
        self.done: dict[tuple, dict] = {}
        self.writer: results.TurnsWriter | None = None
        self.sampler: hygiene.PowerSampler | None = None
        self.modules: dict | None = None
        self.system_prompt: str | None = None
        self.cells_run_now = 0

    # =======================================================================
    # Paths and bookkeeping files
    # =======================================================================

    def _p(self, name: str) -> Path:
        return self.run_dir / name

    def index_dir(self) -> Path:
        """The expert-index folder every index config's server is given (results.INDEX_KEY), absolute: one per
        run, emptied before each cell that uses it (_reset_index_dir)."""
        return self.index_root / self.run_id / "engine"

    def kept_index_dir(self, cell: dict) -> Path:
        """Where a finished cell's index is kept, for a look afterwards (nothing reads it back)."""
        return self.index_root / self.run_id / "cells" / cell_name(cell)

    def workspace_box(self, cell: dict, workspace: str) -> Path:
        """A cell's sandbox of one workspace: the same folder for every session of that workspace in the cell, so
        the expert index sees one project per workspace (each session still gets a fresh copy)."""
        return self.sandbox_root / self.run_id / cell_name(cell) / workspace

    def _event(self, kind: str, **fields) -> None:
        """One line in events.jsonl (and the console for the important ones)."""
        rec = {"time": utc_now(), "event": kind, **fields}
        if self.run_dir is not None and not self.dry_run:
            append_jsonl(self._p("events.jsonl"), rec)

    def _state(self, kind: str, **fields) -> None:
        """One line in state.jsonl, the resume ledger."""
        append_jsonl(self._p("state.jsonl"), {"time": utc_now(), "event": kind, **fields})

    def all_gpus(self) -> list[int]:
        """Every GPU index any hardware profile of the matrix uses, main cards first."""
        out: list[int] = []
        for _hw, (_p, cfg) in self.hw_configs.items():
            for g in config_gpus(cfg):
                if g not in out:
                    out.append(g)
        return out

    def port_for(self, hw: str) -> int:
        """The server port of a cell: --port, else the profile's port (real) or 18104 (mock)."""
        if self.port_override is not None:
            return self.port_override
        if self.mock:
            return MOCK_DEFAULT_PORT
        port = config_port(self.hw_configs[hw][1])
        if port is None:
            raise BenchError(f"hardware profile {hw} names no server.port; pass --port")
        return port

    # =======================================================================
    # Plan: new run or resume
    # =======================================================================

    def _find_resumable(self) -> Path | None:
        """The run folder to continue: --out itself when it is a run, else the newest unfinished run of this matrix."""
        if (self.out_dir / "plan.json").is_file():
            return self.out_dir
        if self.new_run or not self.out_dir.is_dir():
            return None
        cands = []
        for d in self.out_dir.iterdir():
            if not d.is_dir() or not results.is_run_id(d.name) or not (d / "plan.json").is_file():
                continue
            try:
                with open(d / "plan.json", "r", encoding="utf-8") as f:
                    plan = json.load(f)
            except (OSError, ValueError):
                continue
            if plan.get("matrix_sha256") != self.matrix_sha or plan.get("mock") != self.mock:
                continue
            if any(e.get("event") == "run_done" for e in read_jsonl(d / "state.jsonl")):
                continue
            cands.append(d)
        return sorted(cands, key=lambda d: d.name)[-1] if cands else None

    def _new_plan(self) -> dict:
        """The initial plan: every cell, then fitted to the budget."""
        cells = build_cells(self.matrix["hw"], self.matrix["configs"], self.matrix["reps"], self.sessions)
        budget_s = self.budget_hours * 3600.0
        before = estimate_total_s(cells, self.typing_s, self.defaults)
        drops = fit_budget(cells, budget_s, self.typing_s, self.defaults)
        over = [d for d in drops if d["what"] == "over_budget"]
        drops = [d for d in drops if d["what"] != "over_budget"]
        return {"matrix_file": str(self.matrix_path), "matrix_sha256": self.matrix_sha, "matrix": self.matrix,
                "mock": self.mock, "time_scale": self.time_scale, "mock_scripts": self.mock_scripts,
                "budget_hours": self.budget_hours, "estimates": dict(self.defaults), "estimate_full_s": round(before, 1),
                "estimate_planned_s": round(estimate_total_s(cells, self.typing_s, self.defaults), 1),
                "sessions": self.sessions, "cells": cells, "dropped": drops,
                "over_budget": over[0] if over else None, "over_budget_noted": bool(over)}

    def prepare(self) -> None:
        """Pick or create the run folder, load or make the plan and the manifest, recover a torn cell."""
        found = self._find_resumable()
        if found is not None:
            # -- resume an existing run ---------------------------------------------------
            with open(found / "plan.json", "r", encoding="utf-8") as f:
                plan = json.load(f)
            if plan.get("matrix_sha256") != self.matrix_sha:
                raise BenchError(f"{found} holds a run of a different matrix (or the matrix file changed); "
                                 f"use another --out or --new")
            if plan.get("mock") != self.mock or plan.get("time_scale") != self.time_scale                     or plan.get("mock_scripts") != self.mock_scripts:
                raise BenchError(f"{found} was run with mock={plan.get('mock')} time_scale={plan.get('time_scale')} "
                                 f"and {len(plan.get('mock_scripts') or [])} mock script(s); "
                                 f"resume it with the same flags")
            self.run_dir, self.run_id, self.plan, self.resumed = found, found.name, plan, True
            # A run stopped before its first manifest write has none yet; run() then makes it.
            if not self.dry_run and (found / "manifest.json").is_file():
                self.manifest = results.load_manifest(found)
            for e in read_jsonl(found / "state.jsonl"):
                if e.get("event") == "cell_done":
                    self.done[(e["hw"], e["config"], e["rep"])] = e
            return
        # -- a new run ------------------------------------------------------------------
        self.plan = self._new_plan()
        label = "mock-" + self.matrix_path.stem if self.mock else self.matrix_path.stem
        label = "".join(c if c.isalnum() or c in "._-" else "-" for c in label)[:40].strip("-._") or "run"
        self.run_id = results.make_run_id(datetime.now(timezone.utc), label)
        if self.dry_run:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir = results.create_run_dir(self.run_id, self.out_dir)
        write_json_atomic(self._p("plan.json"), self.plan)

    def _recover_torn_cells(self) -> None:
        """Cells that started but never finished: complete them if their turns reached turns.jsonl, else set them aside.

        A cell's records go to turns.jsonl only after all its sessions ran, so a
        cell found there has a complete partial file; a crash in the middle of
        the append loop can still have left some of its records (and its
        speculation details) unwritten.  Each partial line is compared by
        identity with turns.jsonl and speculation.jsonl and every missing line
        is appended (records through a TurnsWriter, which validates them again).
        """
        partial = self._p("partial")
        if not partial.is_dir():
            return
        turns_path = self._p("turns.jsonl")
        in_turns, rec_ids = set(), set()
        if turns_path.is_file():
            for rec in results.load_turns(turns_path):
                in_turns.add((rec["hw"], rec["config"], rec["rep"]))
                rec_ids.add(turn_identity(rec))
        detail_ids = {turn_identity(d) for d in read_jsonl(self._p("speculation.jsonl"))}
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        for f in sorted(partial.glob("*.jsonl")):
            if ".aborted-" in f.name:
                continue
            match = [c for c in self.plan["cells"] if cell_name(c) == f.stem]
            key = cell_key(match[0]) if match else None
            if key is not None and key in in_turns and key not in self.done:
                # -- the turns started reaching turns.jsonl but the done line was not written -----
                added_turns, added_details = self._restore_partial(f, rec_ids, detail_ids)
                ev = {"hw": key[0], "config": key[1], "rep": key[2], "status": "recovered", "start_s": None,
                      "turn_overheads_s": [], "session_overheads_s": [], "duration_s": None}
                self._state("cell_done", **ev)
                self.done[key] = ev
                self._event("cell_recovered", cell=f.stem, turns_appended=added_turns,
                            details_appended=added_details)
                f.unlink()
                say(f"recovered cell {f.stem}: its turns were in turns.jsonl "
                    f"({added_turns} record(s) and {added_details} detail line(s) restored from the partial file)")
            else:
                aside = f.with_name(f"{f.stem}.aborted-{stamp}.jsonl")
                os.replace(f, aside)
                self._event("cell_aborted", cell=f.stem, kept_as=aside.name)
                say(f"cell {f.stem} was interrupted last time; it runs again (old records kept as {aside.name})")

    def _restore_partial(self, path: Path, rec_ids: set, detail_ids: set) -> tuple[int, int]:
        """Append the records and details of one partial file that turns.jsonl / speculation.jsonl lack.

        Returns (records appended, details appended).  A record that no longer
        validates stops the run (BenchError): the cell is half in turns.jsonl,
        so running it again would only duplicate turns, and that needs a person.
        """
        writer = results.TurnsWriter(self.run_dir, self.run_id)
        added_turns = added_details = 0
        for line in read_jsonl(path):
            if not isinstance(line, dict):
                continue
            # A partial file written before details were kept holds bare records: restore those alone.
            if "record" in line:
                rec, detail = line.get("record"), line.get("detail")
            else:
                rec, detail = line, None
            # -- the turn record -------------------------------------------------------------
            if isinstance(rec, dict) and turn_identity(rec) not in rec_ids:
                try:
                    writer.append(rec)
                except results.ResultsError as e:
                    raise BenchError(f"{path}: a record of the interrupted cell cannot be restored ({e}); "
                                     f"the cell is partly in turns.jsonl") from None
                rec_ids.add(turn_identity(rec))
                added_turns += 1
            # -- its speculation detail --------------------------------------------------------
            if isinstance(detail, dict) and turn_identity(detail) not in detail_ids:
                append_jsonl(self._p("speculation.jsonl"), detail)
                detail_ids.add(turn_identity(detail))
                added_details += 1
        return added_turns, added_details

    def _base_manifest(self) -> dict:
        """The manifest at the start of a new run (ended null until the run finishes)."""
        hw_first = self.matrix["hw"][0]
        return {
            "run_id": self.run_id, "started": utc_now(), "ended": None,
            "host": hygiene.host_facts(), "gpus": gpu_facts_for(self.all_gpus(), self.mock),
            "engine_commit": git_state(self.engine_dir), "harness_commit": git_state(REPO_ROOT),
            "model": model_facts(self.hw_configs[hw_first][1]),
            "server_configs": {h: cfg for h, (_p, cfg) in self.hw_configs.items()},
            "matrix": dict(self.matrix, file=str(self.matrix_path), sha256=self.matrix_sha),
            "executed_order": [],
            "budget": {"budget_hours": self.budget_hours, "estimates_initial": self.plan["estimates"],
                       "estimate_full_s": self.plan["estimate_full_s"],
                       "estimate_planned_s": self.plan["estimate_planned_s"],
                       "dropped": list(self.plan["dropped"]), "over_budget": self.plan.get("over_budget"),
                       "replans": []},
            "preflight": {"mock": self.mock, "first": None, "cells": []},
            "tool": "abbench", "mock": self.mock, "time_scale": self.time_scale,
            "mock_scripts": self.mock_scripts,
            "engine_dir": str(self.engine_dir), "sessions": self.sessions,
            "planned_order": [cell_name(c) for c in self.plan["cells"]],
            "invocations": [{"started": utc_now(), "resumed": False}], "power_files": [],
        }

    def _server_profiles_entry(self) -> dict:
        """The effective server config of every (hw, config) of the matrix, as the manifest records it; writes nothing.

        {hw: {config: {"profile", "engine_overlay", "config_file", "config"}}}.
        Configs on the "base" profile without the expert index start from
        configs/hw/<hw>.json itself; the others from
        <run>/server-configs/<hw>-<profile>[-index].json.  An indexed config's
        entry also has "indexer": {"engine_overlay", "config_file", "config"},
        the server of its indexing pass.
        """
        out: dict = {}
        index_dir = self.index_dir() if self.index_configs else None
        for hw in self.matrix["hw"]:
            base_path, base = self.hw_configs[hw]
            for cfg_name in self.matrix["configs"]:
                path, effective, profile = profile_server_config(hw, cfg_name, base_path, base,
                                                                 self._p("server-configs"), index_dir)
                entry = {"profile": profile, "engine_overlay": results.engine_overlay(cfg_name, index_dir),
                         "config_file": str(path), "config": effective}
                indexer = indexer_server_config(hw, cfg_name, base, self._p("server-configs"), index_dir)
                if indexer is not None:
                    entry["indexer"] = {"engine_overlay": results.indexer_overlay(cfg_name, index_dir),
                                        "config_file": str(indexer[0]), "config": indexer[1]}
                out.setdefault(hw, {})[cfg_name] = entry
        return out

    def _cells_already_run(self) -> bool:
        """True when any cell of this run has measured something: a done cell, an executed one, or a turn on disk."""
        if self.done:
            return True
        if self.manifest is not None and self.manifest.get("executed_order"):
            return True
        turns = self._p("turns.jsonl")
        try:
            return turns.is_file() and turns.stat().st_size > 0
        except OSError:
            return True                                    # unknown: assume the worst and protect the run

    def _check_resumed_profiles(self, entry: dict) -> None:
        """On a resumed run, refuse (BenchError) server profiles that differ from those the finished cells ran on.

        A run whose manifest records ``server_profiles`` resumes only when
        every newly computed entry equals the recorded one (paths compared as
        the OS does), so the remaining cells run on the same servers as the
        finished ones.  A run that recorded none but has cells behind it ran
        them before server profiles existed, on the unchanged hardware config;
        it is refused, since its remaining cells would run on other servers.
        """
        if not self.resumed or self.manifest is None:
            return
        recorded = self.manifest.get("server_profiles")
        if recorded is None:
            if self._cells_already_run():
                raise BenchError(f"{self.run_dir} ran cells before server profiles were recorded; its remaining "
                                 f"cells would run on different servers. Report it as it is and start a new run "
                                 f"with --new")
            return

        def norm(e) -> object:
            # One entry with its config file path in the OS's own form, so "L:\\x" equals "l:/x" on Windows.
            if not isinstance(e, dict):
                return e
            out = dict(e)
            if isinstance(out.get("config_file"), str):
                out["config_file"] = os.path.normcase(os.path.abspath(out["config_file"]))
            if isinstance(out.get("indexer"), dict):
                out["indexer"] = norm(out["indexer"])
            return out

        # -- every (hw, config) of the matrix, compared with what the manifest recorded -------------
        diffs = []
        for hw, per_cfg in entry.items():
            for cfg_name, e in per_cfg.items():
                old = (recorded.get(hw) or {}).get(cfg_name) if isinstance(recorded, dict) else None
                if norm(old) != norm(e):
                    diffs.append(f"{hw}/{cfg_name}")
        if diffs:
            raise BenchError(f"{self.run_dir}: the server profile of {', '.join(diffs)} differs from the one its "
                             f"run recorded (configs/hw or results.SERVER_PROFILES changed); finish the run with the "
                             f"old config or start a new one with --new")

    def _prepare_server_profiles(self) -> dict:
        """Compute, check and write the effective server config of every (hw, config); returns the manifest entry.

        A resumed run is checked against its recorded profiles before any file
        is touched (_check_resumed_profiles); the profile copies are then
        written, or found with the same bytes (write_profile_config).
        """
        entry = self._server_profiles_entry()
        self._check_resumed_profiles(entry)
        index_dir = self.index_dir() if self.index_configs else None
        for hw in self.matrix["hw"]:
            base_path, base = self.hw_configs[hw]
            for cfg_name in self.matrix["configs"]:
                self.server_cfgs[(hw, cfg_name)] = write_profile_config(hw, cfg_name, base_path, base,
                                                                        self._p("server-configs"), index_dir)
                # -- an indexed config's indexing pass runs on a server of its own ----------------
                indexer = indexer_server_config(hw, cfg_name, base, self._p("server-configs"), index_dir)
                if indexer is not None:
                    write_config_copy(indexer[0], indexer[1], f"indexer server config for {hw}")
                    self.indexer_cfgs[(hw, cfg_name)] = indexer
        return entry

    def server_config_for(self, hw: str, cfg_name: str) -> tuple[Path, dict, str]:
        """(config file, effective config, profile) a cell's server starts with (see _prepare_server_profiles)."""
        if (hw, cfg_name) not in self.server_cfgs:
            raise BenchError(f"no server config prepared for {hw}/{cfg_name}")
        return self.server_cfgs[(hw, cfg_name)]

    def indexer_config_for(self, hw: str, cfg_name: str) -> tuple[Path, dict]:
        """(config file, effective config) an indexed cell's indexing pass runs its server with."""
        if (hw, cfg_name) not in self.indexer_cfgs:
            raise BenchError(f"no indexer server config prepared for {hw}/{cfg_name}")
        return self.indexer_cfgs[(hw, cfg_name)]

    def _save_manifest(self) -> None:
        results.write_manifest(self.run_dir, self.manifest)

    def _save_plan(self) -> None:
        write_json_atomic(self._p("plan.json"), self.plan)

    # =======================================================================
    # Console summary of the plan
    # =======================================================================

    def describe_plan(self) -> None:
        """Print the plan: cells in order with their estimates, what is already done, and the drops."""
        est = refine_estimates(self.defaults, list(self.done.values()))
        say(f"matrix {self.matrix_path.name}: hw {', '.join(self.matrix['hw'])}, configs "
            f"{', '.join(self.matrix['configs'])}, reps {self.matrix['reps']}, sessions "
            f"{len(self.sessions)}, budget {self.budget_hours:.2f} h"
            + (f", mock at time scale {self.time_scale:g}" if self.mock else ""))
        say(f"run {self.run_id}" + (" (resumed)" if self.resumed else " (new)") +
            (f" in {self.run_dir}" if self.run_dir else " (dry run: nothing written)"))
        # -- which server each config runs on (results.CONFIG_SERVER_PROFILE) -------------------
        say("server profiles: " + ", ".join(f"{c} {profile_text(c)}" for c in self.matrix["configs"]))
        for d in self.plan["dropped"]:
            say("  budget: " + describe_drop(d))
        if self.plan.get("over_budget"):
            say("  budget: " + describe_drop(self.plan["over_budget"]))
        total = 0.0
        for c in self.plan["cells"]:
            key = cell_key(c)
            if key in self.done:
                say(f"  {cell_name(c):<14} done ({self.done[key].get('status')})")
                continue
            s = estimate_cell_s(c, self.typing_s, est)
            total += s
            say(f"  {cell_name(c):<14} {len(c['sessions'])} sessions, about {s / 60:.1f} min")
        say(f"estimated time left {total / 3600:.2f} h (estimates: start {est['start_s']:.1f} s, "
            f"turn {est['turn_s']:.1f} s + typing, session {est['session_s']:.1f} s"
            + (f", indexing {est['index_ws_s']:.1f} s per workspace" if self.index_configs else "") + ")")
        if self.index_configs:
            say(f"expert index: {', '.join(f'{c} {results.index_mode(c)}' for c in self.index_configs)}; every "
                f"cell starts from an empty index folder"
                + (f" ({self.index_dir()})" if self.run_id else ""))

    # =======================================================================
    # Run
    # =======================================================================

    def run(self) -> int:
        """Run the whole plan; exit code 0 done, 2 refused by the first preflight, 3 stopped mid-run."""
        self.prepare()
        if self.dry_run:
            self.describe_plan()
            return 0
        # -- manifest: new, or continued -----------------------------------------------
        if self.manifest is None:
            self.manifest = self._base_manifest()
        else:
            self.manifest.setdefault("invocations", []).append({"started": utc_now(), "resumed": True})
            self.manifest["ended"] = None
        # -- the server each (hw, config) runs on: checked against a resumed run's record, written once,
        # recorded beside the hw configs.  A refusal leaves the manifest on disk as it was ---------------
        try:
            self.manifest["server_profiles"] = self._prepare_server_profiles()
        except (BenchError, OSError) as e:
            say(f"cannot run: {e}")
            return 1
        self._save_manifest()
        self._recover_torn_cells()
        self.describe_plan()
        pending = [c for c in self.plan["cells"] if cell_key(c) not in self.done]
        if not pending:
            say("every cell of this run is complete")
            self._finish()
            return 0
        # -- the speculative modules must import before any server starts ----------------
        try:
            self.modules = import_spec_modules(self.modules_override)
            self.system_prompt = agent_system_prompt(self.modules["agent"])
        except BenchError as e:
            say(f"cannot run: {e}")
            return 1
        self.writer = results.TurnsWriter(self.run_dir, self.run_id)
        code = 0
        with hygiene.KeepAwake():
            self._start_sampler()
            try:
                code = self._run_cells()
            finally:
                if self.sampler is not None:
                    self.sampler.stop()
                # Sandboxes are removed per session; drop the run's (now empty) sandbox
                # folder, and the partial folder once no cell is in progress.
                self._remove_tree(self.sandbox_root / self.run_id, "sandbox_remove_failed")
                partial = self._p("partial")
                if partial.is_dir() and not any(partial.iterdir()):
                    partial.rmdir()
        if code == 0:
            self._finish()
        else:
            self._save_manifest()
        return code

    def _start_sampler(self) -> None:
        """PowerSampler for the whole invocation (real runs); a resumed run writes power.resumeN.csv."""
        if self.mock:
            return
        n = len(self.manifest.get("power_files") or [])
        name = "power.csv" if n == 0 else f"power.resume{n}.csv"
        self.sampler = hygiene.PowerSampler(self._p(name), self.all_gpus())
        try:
            self.sampler.start()
            self.manifest.setdefault("power_files", []).append(name)
            self._save_manifest()
        except RuntimeError as e:
            say(f"power sampling unavailable: {e}")
            self._event("power_unavailable", error=str(e))
            self.sampler = None

    def _finish(self) -> None:
        """Mark the run done in the ledger and close the manifest."""
        self._state("run_done")
        self.manifest["ended"] = utc_now()
        self._save_manifest()
        say(f"run {self.run_id} complete: {self.run_dir}")

    def _replan(self) -> None:
        """Refine the estimates from what was measured and re-fit the cells not yet started."""
        est = refine_estimates(self.defaults, list(self.done.values()))
        spent = sum(e.get("duration_s") or 0.0 for e in self.done.values())
        left = self.budget_hours * 3600.0 - spent
        drops = fit_budget(self.plan["cells"], left, self.typing_s, est, started=set(self.done))
        real_drops = [d for d in drops if d["what"] != "over_budget"]
        over = [d for d in drops if d["what"] == "over_budget"]
        if real_drops:
            for d in real_drops:
                say("budget: " + describe_drop(d))
            self.plan["dropped"].extend(real_drops)
            self.manifest["budget"]["dropped"].extend(real_drops)
        if real_drops or (over and not self.plan.get("over_budget_noted")):
            if over and not self.plan.get("over_budget_noted"):
                say("budget: " + describe_drop(over[0]))
                self.plan["over_budget_noted"] = True
                self.plan["over_budget"] = over[0]
                self.manifest["budget"]["over_budget"] = over[0]
            self.manifest["budget"]["replans"].append({"time": utc_now(), "estimates": est,
                                                       "spent_s": round(spent, 1), "left_s": round(left, 1),
                                                       "drops": drops})
            self.plan["estimates"] = est
            self._save_plan()
            self._save_manifest()

    def _run_cells(self) -> int:
        """Every pending cell in plan order, re-fitting the budget after each."""
        while True:
            pending = [c for c in self.plan["cells"] if cell_key(c) not in self.done]
            if not pending:
                return 0
            cell = pending[0]
            outcome = self._run_cell(cell)
            if outcome == "preflight_first":
                return 2
            if outcome == "preflight_later":
                return 3
            self._replan()

    # =======================================================================
    # One cell
    # =======================================================================

    def _preflight(self, gpus: list[int]) -> dict:
        """The preflight of one cell: the injected function, a no-op record in mock runs, else hygiene.preflight."""
        if self.preflight_fn is not None:
            return self.preflight_fn(gpus)
        if self.mock:
            return {"mock": True, "ok": True, "time": utc_now(), "note": "mock run: no GPU is used"}
        return hygiene.preflight(gpus)

    def _cell_preflight(self, cell: dict, gpus: list[int], retry: bool = False) -> tuple[dict | None, str | None]:
        """(report, None) when the box is quiet; (None, outcome) when the run must stop.  The run's first cell
        gets one attempt unless ``retry`` (a preflight after the cell's own indexing pass, whose card may still
        be warm); every other gets PREFLIGHT_RETRIES."""
        attempts = 1 if self.cells_run_now == 0 and not retry else PREFLIGHT_RETRIES
        last = None
        for attempt in range(attempts):
            try:
                report = self._preflight(gpus)
                if self.manifest["preflight"].get("first") is None:
                    self.manifest["preflight"]["first"] = report
                self.manifest["preflight"]["cells"].append({"cell": cell_name(cell), "time": utc_now(),
                                                            "ok": True, "attempt": attempt + 1})
                return report, None
            except hygiene.PreflightError as e:
                last = e
                self.manifest["preflight"]["cells"].append({"cell": cell_name(cell), "time": utc_now(), "ok": False,
                                                            "attempt": attempt + 1, "reasons": e.reasons})
                self._save_manifest()
                if attempt + 1 < attempts:
                    say(f"preflight refused before {cell_name(cell)} ({'; '.join(e.reasons)}); "
                        f"retrying in {PREFLIGHT_RETRY_WAIT_S:.0f} s")
                    time.sleep(PREFLIGHT_RETRY_WAIT_S)
        reasons = "; ".join(last.reasons) if last else "unknown"
        self._event("preflight_refused", cell=cell_name(cell), reasons=last.reasons if last else [])
        if self.cells_run_now == 0:
            say(f"STOP: the preflight refused to start the run: {reasons}")
            say("Fix the box (or wait for it to cool) and run the same command again; nothing was measured.")
            return None, "preflight_first"
        say(f"STOP: the preflight kept refusing before {cell_name(cell)}: {reasons}")
        say("The run is resumable: run the same command again to continue from this cell.")
        return None, "preflight_later"

    def _run_cell(self, cell: dict) -> str:
        """Lock, preflight, cold server, every session, stop; record the cell.  Returns an outcome tag."""
        hw, cfg_name, rep = cell_key(cell)
        # The cell's server: the hardware profile with its config's server-profile keys laid over it.
        cfg_path, cfg, profile = self.server_config_for(hw, cfg_name)
        gpus = config_gpus(cfg)
        name = cell_name(cell)
        lock_path = self._p("mock-gpu.lock") if self.mock else None
        t_cell = time.perf_counter()
        started = utc_now()
        say(f"--- cell {name} ({len(cell['sessions'])} sessions, server profile {profile}) ---")
        try:
            lock = hygiene.GpuLock(lock_path, label=f"abbench {self.run_id} {name}").acquire()
        except hygiene.GpuLockError as e:
            # Another run owns the GPUs: treat it like a refused preflight.
            self._event("gpu_lock_busy", cell=name, error=str(e))
            say(f"STOP: {e}")
            return "preflight_first" if self.cells_run_now == 0 else "preflight_later"
        partial_dir = self._p("partial")
        partial_dir.mkdir(exist_ok=True)
        partial = partial_dir / f"{name}.jsonl"
        records: list[dict] = []
        details: list[dict] = []
        info = {"status": "ok", "start_s": None, "load_s": None, "stop_s": None, "errors": [],
                "turn_overheads_s": [], "session_overheads_s": [], "turns": 0, "failed_turns": 0}
        mode = results.index_mode(cfg_name)
        index_pass = None                                  # the indexing pass's summary (an indexed cell)
        index_status = None                                # the cell server's expert_index counters at its end
        try:
            report, outcome = self._cell_preflight(cell, gpus)
            if outcome is not None:
                return outcome
            self._state("cell_start", hw=hw, config=cfg_name, rep=rep)
            server = None
            # -- the expert index: an empty folder, then (indexed) the indexing pass on its own server ------
            if mode is not None and not self._reset_index_dir(cell, info):
                info["status"] = "index_failed"
            if mode == "indexed" and info["status"] == "ok":
                index_pass = self._index_pass(cell, info)
                if index_pass["status"] != "ok":
                    info["status"] = "index_failed"
                else:
                    # the indexing server just let the card go: the cell's own start waits for a quiet box again
                    report, outcome = self._cell_preflight(cell, gpus, retry=True)
                    if outcome is not None:
                        return outcome
            # -- cold start ------------------------------------------------------------
            if info["status"] == "ok":
                try:
                    server = Server(self.engine_dir, cfg_path, self.port_for(hw), self._p("logs"), mock=self.mock,
                                    mock_scripts=self.mock_scripts)
                    info["load_s"] = server.start()
                    say(f"server loaded in {info['load_s']:.1f} s")
                except LauncherError as e:
                    info["status"] = "start_failed"
                    info["errors"].append(f"server start: {e}")
                    self._event("server_start_failed", cell=name, error=str(e))
                    say(f"server did not start: {str(e).splitlines()[0]}")
            # -- sessions -----------------------------------------------------------------
            if info["status"] == "ok":
                try:
                    for ref in cell["sessions"]:
                        alive = self._run_session(cell, ref, server, cfg, partial, records, details, info)
                        if not alive:
                            info["status"] = "server_crashed"
                            say(f"the server died during {ref['session']}; the rest of {name} is skipped")
                            self._event("server_crashed", cell=name, session=ref["session"],
                                        log_tail=server.log_tail(20))
                            break
                finally:
                    # the expert index's counters, while the server still runs
                    if mode is not None:
                        index_status = self._index_status(server)
                    t_stop = time.perf_counter()
                    try:
                        server.stop()
                    except LauncherError as e:
                        info["errors"].append(f"server stop: {e}")
                        self._event("server_stop_problem", cell=name, error=str(e))
                        say(f"server stop problem: {e}")
                    info["stop_s"] = time.perf_counter() - t_stop
                    info["start_s"] = (info["load_s"] or 0.0) + info["stop_s"]
            # -- the expert index: what the cell left in it, then the folder set aside ------------------
            if mode is not None:
                self._index_end(cell, info, index_pass, index_status)
        finally:
            lock.release()
        # -- the cell is complete: its turns go to turns.jsonl, then the done line ----------
        for rec in records:
            self.writer.append(rec)
        for d in details:
            append_jsonl(self._p("speculation.jsonl"), d)
        duration = time.perf_counter() - t_cell
        done = {"hw": hw, "config": cfg_name, "rep": rep, "status": info["status"], "start_s": info["start_s"],
                "load_s": info["load_s"], "stop_s": info["stop_s"], "duration_s": round(duration, 3),
                "turns": info["turns"], "failed_turns": info["failed_turns"],
                "turn_overheads_s": info["turn_overheads_s"], "session_overheads_s": info["session_overheads_s"],
                "started": started, "ended": utc_now()}
        if index_pass is not None:
            # the indexing pass, apart from the turns: its server's start and stop, and its reading time
            done.update({"index_start_s": index_pass["start_s"], "index_read_s": index_pass["read_s"],
                         "index_workspaces": len(index_pass["workspaces"]), "index_s": index_pass["pass_s"]})
        self._state("cell_done", **done)
        self.done[(hw, cfg_name, rep)] = done
        if partial.exists():
            partial.unlink()
        self.cells_run_now += 1
        self.manifest["executed_order"].append({"cell": name, "hw": hw, "config": cfg_name, "rep": rep,
                                                "server_profile": profile, "server_config_file": str(cfg_path),
                                                "status": info["status"], "load_s": info["load_s"],
                                                "stop_s": info["stop_s"], "duration_s": round(duration, 3),
                                                "sessions": [s["session"] for s in cell["sessions"]],
                                                "turns": info["turns"], "failed_turns": info["failed_turns"],
                                                "errors": info["errors"], "started": started, "ended": utc_now(),
                                                **({"expert_index": mode,
                                                    "index_s": index_pass["pass_s"] if index_pass else None}
                                                   if mode is not None else {})})
        self._save_manifest()
        say(f"cell {name}: {info['status']}, {info['turns']} turns ({info['failed_turns']} failed), "
            f"{duration:.1f} s" + (f" (+ {index_pass['pass_s']:.1f} s indexing, not in the turns)"
                                   if index_pass and is_num(index_pass.get("pass_s")) else ""))
        return info["status"]

    # =======================================================================
    # The expert index of one cell
    # =======================================================================

    def _index_record(self, cell: dict, kind: str, **fields) -> None:
        """One line in index.jsonl: the indexing pass ("pass") or what a cell left in its index ("end")."""
        append_jsonl(self._p(INDEX_FILE), {"time": utc_now(), "kind": kind, "hw": cell["hw"],
                                            "config": cell["config"], "rep": cell["rep"], "cell": cell_name(cell),
                                            "mode": results.index_mode(cell["config"]), **fields})

    def _reset_index_dir(self, cell: dict, info: dict) -> bool:
        """Give the cell an empty expert-index folder (whatever an earlier, interrupted cell left there goes);
        False, with the reason recorded, when it cannot be made empty."""
        path = self.index_dir()
        if not self._remove_tree(path, "index_dir_remove_failed", cell=cell_name(cell)):
            info["errors"].append(f"expert index: {path} could not be emptied")
            return False
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            info["errors"].append(f"expert index: cannot make {path} ({e})")
            self._event("index_dir_failed", cell=cell_name(cell), error=str(e))
            return False
        return True

    def _index_pass(self, cell: dict, info: dict) -> dict:
        """The indexing pass of an indexed cell, before its first session: a server of its own
        (indexer_config_for) indexes a fresh sandbox of every workspace the cell's sessions use, at the path
        those sessions will use, then stops.  The cell's server then finds the index in the folder.

        Returns {"status": "ok" | "failed", "start_s", "read_s", "pass_s", "workspaces": [...]} and writes the
        same to index.jsonl ("pass").  Its time is never part of a turn.
        """
        name = cell_name(cell)
        cfg_path, cfg = self.indexer_config_for(cell["hw"], cell["config"])
        t0 = time.perf_counter()
        out = {"status": "ok", "error": None, "load_s": None, "stop_s": None, "start_s": None, "read_s": 0.0,
               "pass_s": None, "workspaces": []}
        say(f"indexing {', '.join(cell_workspaces(cell))} before {name}")
        server = None
        boxes = []
        try:
            server = Server(self.engine_dir, cfg_path, self.port_for(cell["hw"]), self._p("logs"), mock=self.mock,
                            mock_scripts=self.mock_scripts)
            out["load_s"] = server.start()
            client = ChatClient(server.base_url, config_alias(cfg), None)
            for ws_id in cell_workspaces(cell):
                box = self.workspace_box(cell, ws_id)
                if not self._remove_tree(box, "sandbox_remove_failed", workspace=ws_id):
                    raise OSError(f"the old sandbox {box} could not be removed")
                box.parent.mkdir(parents=True, exist_ok=True)
                workloads.sandbox(self.workspaces[ws_id], box)
                boxes.append(box)
                got = self._index_workspace(client, str(box.resolve()))
                out["workspaces"].append({"workspace": ws_id, **got})
                if got["state"] != "done":
                    raise BenchError(f"indexing {ws_id} ended {got['state']}: {got.get('error')}")
                out["read_s"] += got["client_s"]
        except (LauncherError, ClientError, BenchError, OSError) as e:
            out["status"], out["error"] = "failed", f"{type(e).__name__}: {e}"
            info["errors"].append(f"indexing pass: {e}")
            self._event("index_pass_failed", cell=name, error=str(e))
            say(f"indexing pass failed: {str(e).splitlines()[0]}")
        finally:
            if server is not None:
                t_stop = time.perf_counter()
                try:
                    server.stop()
                except LauncherError as e:
                    out["status"], out["error"] = "failed", f"server stop: {e}"
                    info["errors"].append(f"indexing server stop: {e}")
                    self._event("server_stop_problem", cell=name, error=str(e), server="indexer")
                out["stop_s"] = round(time.perf_counter() - t_stop, 3)
                out["start_s"] = round((out["load_s"] or 0.0) + out["stop_s"], 3)
            for box in boxes:
                self._remove_tree(box, "sandbox_remove_failed", workspace=box.name)
        out["read_s"] = round(out["read_s"], 3)
        out["pass_s"] = round(time.perf_counter() - t0, 3)
        self._index_record(cell, "pass", **out)
        if out["status"] == "ok":
            files = sum(w["done"] - w["skipped"] for w in out["workspaces"])
            tokens = sum(w["tokens"] for w in out["workspaces"])
            say(f"indexed {files} files ({tokens} tokens) in {out['read_s']:.1f} s of reading, "
                f"{out['pass_s']:.1f} s with the server's start and stop")
        return out

    @staticmethod
    def _index_workspace(client: ChatClient, root: str) -> dict:
        """Start the indexer on ``root`` and follow it to its end (INDEX_POLL_S steps, INDEX_WS_TIMEOUT_S at
        most); the run's last status plus the seconds seen here.  ClientError when the server refuses."""
        t0 = time.perf_counter()
        status = client.project_index(root)
        while status.get("state") == "reading":
            if time.perf_counter() - t0 > INDEX_WS_TIMEOUT_S:
                status = dict(status, state="timed_out", error=f"still reading after {INDEX_WS_TIMEOUT_S:.0f} s")
                break
            time.sleep(INDEX_POLL_S)
            status = client.project_index_status(root)

        def count(k) -> int:
            v = status.get(k)
            return int(v) if is_num(v) and v >= 0 else 0

        return {"root": status.get("root") if isinstance(status.get("root"), str) else root,
                "state": str(status.get("state")), "done": count("done"), "total": count("total"),
                "skipped": count("skipped"), "unchanged": count("unchanged"), "tokens": count("tokens"),
                "index_files": count("files"), "bytes": count("bytes"),
                "server_s": float(status["elapsed_s"]) if is_num(status.get("elapsed_s")) else None,
                "client_s": round(time.perf_counter() - t0, 3), "error": status.get("error")}

    @staticmethod
    def _index_status(server: Server) -> dict | None:
        """The server's expert_index counters (GET /v1/status), or None when they cannot be read."""
        try:
            st = ChatClient(server.base_url, "status-probe", None, connect_timeout=2.0, read_timeout=10.0).status()
        except ClientError:
            return None
        return st.get("expert_index") if isinstance(st.get("expert_index"), dict) else None

    def _index_end(self, cell: dict, info: dict, index_pass: dict | None, status: dict | None) -> None:
        """What the cell left in its index (each project's meta.json, the server's counters), to index.jsonl
        ("end"); the folder is then moved aside to kept_index_dir(), so the next cell starts from nothing."""
        path = self.index_dir()
        projects = []
        for meta in sorted(path.glob("projects/*/meta.json")) if path.is_dir() else []:
            try:
                m = json.loads(meta.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                projects.append({"folder": meta.parent.name, "error": f"{type(e).__name__}: {e}"})
                continue
            projects.append({"folder": meta.parent.name,
                             **{k: m.get(k) for k in ("root", "files", "read", "learned", "entries", "bytes",
                                                      "updated")}})
        kept = self.kept_index_dir(cell)
        moved = False
        if path.is_dir():
            try:
                self._remove_tree(kept, "index_dir_remove_failed", cell=cell_name(cell))
                kept.parent.mkdir(parents=True, exist_ok=True)
                os.replace(path, kept)
                moved = True
            except OSError as e:
                self._event("index_dir_keep_failed", cell=cell_name(cell), error=str(e))
        self._index_record(cell, "end", status=info["status"], server=status, projects=projects,
                           kept_as=str(kept) if moved else None,
                           pass_status=index_pass["status"] if index_pass else None)

    # =======================================================================
    # One session
    # =======================================================================

    def _run_session(self, cell: dict, ref: dict, server: Server, cfg: dict, partial: Path,
                     records: list, details: list, info: dict) -> bool:
        """Run one session in a fresh sandbox; returns False when the server died."""
        cfg_name = cell["config"]
        ws = self.workspaces[ref["workspace"]]
        session = ws.session(ref["session"])
        mods = self.modules
        t0 = time.perf_counter()
        box = self.workspace_box(cell, ref["workspace"])
        # -- clients, agent and speculation ------------------------------------------------------
        model = config_alias(cfg)
        base_url = server.base_url
        session_tag = f"{self.run_id}-{cell_name(cell)}-{ref['session']}"
        client = ChatClient(base_url, model, session_tag)

        def client_factory(session_id=None):
            # The speculation layer asks for one client per session id: the
            # conversation's own (ahead reads into its slot) and its side
            # conversations (speculator, warm-up reads).
            return ChatClient(base_url, model, session_id)

        spec = None
        agent = None
        alive = True
        open_wait = None                                  # the session-open wait, for turn 0's detail
        # Where the next turn's energy window opens: just before the session-open speculation for turn 0,
        # then the end of the previous turn's last request.  None (setup failed) opens it at the turn start.
        t_window = None
        try:
            # -- a fresh sandbox: a failure here (a file held open, a bad fixture) fails this
            # session's turns and the run goes on, like any other setup failure ------------------
            if not self._remove_tree(box, "sandbox_remove_failed", session=ref["session"]):
                raise OSError(f"the old sandbox {box} could not be removed")
            box.parent.mkdir(parents=True, exist_ok=True)
            workloads.sandbox(ws, box)
            toolbox = mods["tools"].Toolbox(str(box))
            # The matrix may set the turn's request cap; every config of the run gets the same one.
            cap = self.matrix.get("max_round_trips")
            agent_args = {} if cap is None else {"max_round_trips": cap}
            agent = mods["agent"].Agent(client, toolbox, self.system_prompt, **agent_args)
            spec_cfg = mods["speculate"].SpecConfig.named(cfg_name)
            spec = mods["speculate"].Speculation(spec_cfg, client_factory, agent, str(box))
            # Turn 0's energy window opens here, so the session-open ahead read (S1) is paid for in the
            # turn its counters are recorded in; configs without it open the same window and spend nothing.
            t_window = time.perf_counter()
            spec.on_session_open()
            # A session is opened up to SESSION_OPEN_WAIT_S before the first keystroke: the session-open
            # work (scan, warm-up reads, the open ahead read) gets that idle time, the same in every config
            # (a config with nothing queued returns at once).  The wait is recorded in turn 0's detail.
            t_open = time.perf_counter()
            idle = spec.wait_idle(mods["speculate"].SESSION_OPEN_WAIT_S)
            open_wait = {"ms": round((time.perf_counter() - t_open) * 1000.0, 3), "idle": bool(idle),
                         "limit_s": mods["speculate"].SESSION_OPEN_WAIT_S}
        except Exception as e:                            # a module bug: every turn of the session fails
            self._event("session_setup_failed", cell=cell_name(cell), session=ref["session"],
                        error=f"{type(e).__name__}: {e}")
            say(f"session {ref['session']} could not be set up: {type(e).__name__}: {e}")
            agent = None
        live_spec = spec if agent is not None else None
        info["session_overheads_s"].append(round(time.perf_counter() - t0, 3))
        # -- turns ------------------------------------------------------------------------------
        history: list = []
        try:
            for ti in range(len(session["turns"])):
                rec, detail, history, ok, t_window = self._run_turn(cell, ref, ws, session, ti, agent, live_spec,
                                                                    client, history, box, info, t_window=t_window,
                                                                    open_wait=open_wait if ti == 0 else None)
                results.validate_turn(rec)
                # The partial line carries the speculation detail too, so a crash after the cell's
                # turns reached turns.jsonl can still restore every line of both files.
                append_jsonl(partial, {"record": rec, "detail": detail})
                records.append(rec)
                details.append(detail)
                info["turns"] += 1
                if not ok:
                    info["failed_turns"] += 1
                    if not self._server_alive(server):
                        alive = False
                        break
        finally:
            if spec is not None:
                try:
                    spec.close()
                except Exception as e:
                    self._event("speculation_close_failed", session=ref["session"], error=f"{type(e).__name__}: {e}")
            self._remove_tree(box, "sandbox_remove_failed", session=ref["session"])
        return alive

    def _remove_tree(self, path: Path, event: str, attempts: int = 3, wait_s: float = 1.0, **fields) -> bool:
        """Delete a folder tree, retrying a short while; a final failure is an ``event`` line, never an exception.

        On Windows a file in a sandbox can stay open for a moment after its user
        is done (an indexer or virus scanner, a git child of a speculation
        worker that outlived close()), and a run must not die on that.
        """
        last = None
        for attempt in range(max(1, attempts)):
            try:
                workloads.remove_tree(path)
                return True
            except OSError as e:
                last = e
                if attempt + 1 < attempts:
                    time.sleep(wait_s)
        self._event(event, path=str(path), error=f"{type(last).__name__}: {last}", **fields)
        say(f"could not remove {path}: {last}")
        return False

    @staticmethod
    def _server_alive(server: Server) -> bool:
        """True when the server process is running and answers /health."""
        if server.proc is None or server.proc.poll() is not None:
            return False
        try:
            ChatClient(server.base_url, "health-probe", None, connect_timeout=2.0, read_timeout=5.0).health()
            return True
        except ClientError:
            return False

    # =======================================================================
    # One turn
    # =======================================================================

    def _run_turn(self, cell: dict, ref: dict, ws, session: dict, ti: int, agent, spec, client: ChatClient,
                  history: list, box: Path, info: dict, t_window: float | None = None,
                  open_wait: dict | None = None) -> tuple[dict, dict, list, bool, float]:
        """Replay one turn's typing, run it, evaluate it; returns (record, detail, new history, ok, t_end).

        ``detail`` is the speculation layer's full per-turn statistics (file
        prediction score, ahead calls, cache entries, warm reads) and the
        agent's full tool-call log, for speculation.jsonl; the record holds
        only the contract's keys.

        A failed turn (any error, including speculative work still running at
        Enter or an S1 config whose server has no ahead endpoint) is recorded
        with its checks but with ttft_ms, wall_ms and energy_j null, so it
        drops out of every latency and energy figure.

        energy_j covers the turn's whole window: from ``t_window`` (the end of
        the previous turn's last request, or just before the session-open
        speculation for turn 0; the turn's first keystroke when None) to the
        end of this turn's last request.  The windows of one session therefore
        tile it without gaps, and idle-time speculative work (the session-open
        and turn-end ahead reads) is paid for in the turn whose ahead_calls and
        ahead_ms count it, the same window for every config.  ``t_end`` is
        returned so the session can open the next turn's window there.

        ``open_wait`` (turn 0 only): how long the session-open wait before the
        first keystroke took, {"ms", "idle", "limit_s"}; it goes into the detail.
        """
        hw, cfg_name, rep = cell_key(cell)
        turn = session["turns"][ti]
        events = turn_trace(ws, session, ti)
        final_text = traces.apply_events(events)
        typing_ms = events[-1]["t_ms"]
        errors: list[str] = []
        last_draft = [None]
        enter_at: dict = {}
        # The turn's generation cap is set before typing starts: the ahead read
        # carries agent.request_params(), which must equal the real request's.
        if agent is not None:
            agent.max_tokens = turn["max_tokens"]

        # -- replay callbacks -------------------------------------------------------------
        def on_fire(fire: dict, _t: float) -> None:
            # A paste followed by a pause fires twice with the same draft: one draft.
            if spec is None or fire["draft"] == last_draft[0]:
                return
            last_draft[0] = fire["draft"]
            try:
                spec.on_draft(list(history), fire["draft"], paste=fire.get("reason") == "paste")
            except Exception as e:
                errors.append(f"on_draft: {type(e).__name__}: {e}")

        def on_enter(_text: str, _t: float) -> None:
            enter_at["t"] = time.perf_counter()

        t_turn0 = time.perf_counter()
        # The 1 ms timer resolution (RealClock) holds from the first key to the end of the turn, not only
        # while typing: on Windows it is per process, and without it the cancel polls that on_enter waits
        # for sleep a whole 15.6 ms scheduler tick, which would land on the critical path of every config.
        tr = None
        context_block = ""
        enter_state = None
        with traces.RealClock() as real:
            clock = real if self.time_scale == 1.0 else ScaledClock(self.time_scale, real)
            summary = traces.replay(events, on_fire, on_enter, clock=clock, pause_ms=DEBOUNCE_MS)
            t_enter = enter_at.get("t", time.perf_counter())

            # -- enter: speculation hands over, the agent runs the turn -----------------------------
            if agent is None:
                errors.append("session setup failed")
            else:
                try:
                    if spec is not None:
                        enter_state = spec.on_enter(list(history), final_text)
                        cb = getattr(enter_state, "context_block", "")
                        context_block = cb if isinstance(cb, str) else ""
                    tr = agent.run_turn(list(history), final_text, context_block, t_enter=t_enter)
                except Exception as e:
                    errors.append(f"turn: {type(e).__name__}: {e}")
            t_done = time.perf_counter()
        # -- the history the next turn builds on (the agent's: the user message as sent, replies, tools) --
        new_history = getattr(tr, "history", None)
        if not isinstance(new_history, list):
            new_history = list(history)

        # -- speculation: score the turn right after its last request; when another turn follows,
        # this also queues the turn-end ahead read (S1), which then runs while the turn is counted,
        # checked and the next one is typed --------------------------------------------------------
        stats = None
        if spec is not None:
            more = ti + 1 < len(session["turns"])
            try:
                stats = (spec.on_turn_end(tr, history=list(new_history) if more else None) if tr is not None
                         else spec.stats())
            except Exception as e:
                errors.append(f"speculation stats: {type(e).__name__}: {e}")
        if summary["max_late_ms"] > LATE_CALLBACK_MS:
            self._event("late_callback", cell=cell_name(cell), session=ref["session"], turn=ti,
                        max_late_ms=round(summary["max_late_ms"], 1))

        # -- what the turn produced -----------------------------------------------------------------
        reqs, chats = request_entries(getattr(tr, "chat_results", None) or [], client)
        answer = getattr(tr, "answer", None)
        if not isinstance(answer, str):
            answer = chats[-1].content if chats else ""
        turn_err = getattr(tr, "error", None)
        if turn_err:
            errors.append(f"agent: {turn_err}")
        ttft_ms = None
        if chats and chats[0].t_first is not None:
            ttft_ms = max(0.0, (chats[0].t_first - t_enter) * 1000.0)
        t_end = chats[-1].t_end if chats and chats[-1].t_end is not None else t_done
        wall_ms = max(0.0, (t_end - t_enter) * 1000.0) if tr is not None else None
        tool_calls = tool_call_entries(tr.tool_call_records() if tr is not None else [])
        round_trips = len(reqs)
        # -- speculative work still running at Enter competed with the real request ----------------
        if getattr(enter_state, "wait_timed_out", False):
            errors.append("speculation still running at enter (the worker did not go idle in time)")

        # -- speculation: the turn's counters (scored above) ---------------------------------------------
        spec_block, spec_problems = speculation_block(stats)
        if spec_problems:
            self._event("speculation_stats_problem", cell=cell_name(cell), session=ref["session"], turn=ti,
                        problems=spec_problems)
        # -- S1 on but the server has no ahead endpoint: the config did not run what it names ------------
        ahead_stats = stats.get("ahead") if isinstance(stats, dict) else None
        if isinstance(ahead_stats, dict) and ahead_stats.get("unavailable") is True:
            errors.append("S1 unavailable: the server answered 404 on /v1/ahead/prefill")
            self._event("s1_unavailable", cell=cell_name(cell), session=ref["session"], turn=ti)
        # -- the expert index on but the server refused it: the config did not run what it names ---------
        index_stats = stats.get("expert_index") if isinstance(stats, dict) else None
        if isinstance(index_stats, dict) and index_stats.get("unavailable") is True:
            errors.append("expert index unavailable: the server refused /v1/project/open")
            self._event("index_unavailable", cell=cell_name(cell), session=ref["session"], turn=ti,
                        notes=[n for n in stats.get("notes") or [] if "expert index" in str(n)])
        # -- the context block's size in real tokens, counted now (outside the timed window) -------------
        context_tokens = {"estimate": spec_block["context_block_tokens"], "counted": None}
        if context_block:
            try:
                context_tokens["counted"] = len(client.tokenize(context_block))
                spec_block["context_block_tokens"] = context_tokens["counted"]
            except (ClientError, AttributeError) as e:
                # The estimate stays in the record; the detail and this event say it is one.
                self._event("context_tokens_uncounted", cell=cell_name(cell), session=ref["session"], turn=ti,
                            error=f"{type(e).__name__}: {e}")

        # -- checks, energy --------------------------------------------------------------------------
        try:
            checks = workloads.evaluate_checks(turn, answer, box)
        except workloads.WorkloadError as e:
            errors.append(f"checks: {e}")
            n = len(turn.get("checks") or [])
            checks = {"passed": 0, "total": n, "failed": [f"check {i}: not evaluated" for i in range(n)]}
        # Energy is integrated over the turn's whole window, not from Enter: speculative configs spend GPU
        # energy while the user types and between turns (the idle-time ahead reads) and B0 does not, and
        # both arms must pay for the same window.  It opens where the previous turn's window closed (or
        # before the session-open speculation), so nothing between two turns falls outside every turn.
        # The Enter-to-end figure goes to speculation.jsonl beside it.
        t_from = t_window if is_num(t_window) and t_window <= t_turn0 else t_turn0
        energy = energy_enter = None
        if self.sampler is not None:
            energy = self.sampler.energy_between(t_from, t_end)
            energy_enter = self.sampler.energy_between(t_enter, t_end)

        # -- a failed turn keeps its checks (they count as failures) but measures no latency or energy:
        # a turn cut short by an error would otherwise look fast and enter every median and pair.
        ok = not errors and tr is not None
        if not ok:
            ttft_ms = wall_ms = energy = None

        rec = {"run_id": self.run_id, "hw": hw, "config": cfg_name, "rep": rep, "workspace": ref["workspace"],
               "session": ref["session"], "turn": ti, "typing": turn["typing"], "typing_ms": typing_ms,
               "ttft_ms": ttft_ms, "wall_ms": wall_ms, "round_trips": round_trips, "requests": reqs,
               "tool_calls": tool_calls, "speculation": spec_block, "checks": checks,
               "energy_j": energy, "answer_sha256": results.answer_digest(answer), "answer": answer}
        detail = jsonable({
            "run_id": self.run_id, "hw": hw, "config": cfg_name, "rep": rep, "workspace": ref["workspace"],
            "session": ref["session"], "turn": ti, "stop": getattr(tr, "stop", None), "errors": list(errors),
            "replay": {"fires": summary["fires"], "max_late_ms": round(summary["max_late_ms"], 3),
                       "time_scale": self.time_scale},
            "enter": None if enter_state is None else {
                "waited_ms": getattr(enter_state, "waited_ms", None),
                "cancelled": getattr(enter_state, "cancelled", None),
                "wait_timed_out": getattr(enter_state, "wait_timed_out", None),
                "context_files": getattr(enter_state, "context_files", None)},
            "session_open_wait": open_wait,
            "speculation": stats, "tool_calls": getattr(tr, "tool_calls", None),
            "untimed_tokens": [c.untimed_tokens for c in chats],
            # the expert index: the placement the server made before each request (its /metrics row), or null
            "request_placements": [(c.server_row or {}).get("placement") if isinstance(c.server_row, dict)
                                   else None for c in chats],
            "energy_enter_j": energy_enter if ok else None, "context_tokens": context_tokens})
        if not ok:
            why = errors[0] if errors else "the agent returned no turn"
            self._event("turn_failed", cell=cell_name(cell), session=ref["session"], turn=ti,
                        errors=errors or [why])
            say(f"  {ref['session']} turn {ti}: FAILED ({why[:160]})")
        else:
            say(f"  {ref['session']} turn {ti}: ttft {ttft_ms if ttft_ms is None else round(ttft_ms, 1)} ms, "
                f"wall {wall_ms:.0f} ms, {round_trips} requests, checks {checks['passed']}/{checks['total']}"
                + (f", index {spec_block['index_lookups']} lookup(s) level {spec_block['index_level'] or '-'} "
                   f"moved {spec_block['index_moved']} in {spec_block['index_place_ms']:.0f} ms"
                   if results.index_mode(cfg_name) else ""))
        # The turn's own work time: everything after typing (Enter handling, the agent, counting, checks).
        info["turn_overheads_s"].append(round(time.perf_counter() - t_turn0 - typing_ms * self.time_scale / 1000.0, 3))
        return rec, detail, new_history, ok, t_end


# ===========================================================================
# CLI
# ===========================================================================

def build_parser() -> argparse.ArgumentParser:
    """The abbench command line."""
    ap = argparse.ArgumentParser(prog="python -m specbench.abbench",
                                 description="A/B benchmark: every named feature config on the same sessions, "
                                             "cold and interleaved.")
    ap.add_argument("--matrix", required=True, help="benchmark matrix JSON (configs/matrix/*.json)")
    ap.add_argument("--engine", required=True, help="engine tree (holds serve/ and bin/)")
    ap.add_argument("--out", default=str(RESULTS_DIR),
                    help="results folder (a run folder is made inside, or an unfinished run there is resumed)")
    ap.add_argument("--mock", action="store_true", help="run against the mock server (no GPU)")
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="typing time factor for --mock runs, in (0, 1]; real runs always use 1.0")
    ap.add_argument("--budget-hours", type=float, default=None, help="wall-clock budget (default: the matrix's)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the budget drops, write nothing")
    ap.add_argument("--port", type=int, default=None,
                    help=f"server port (default: the profile's port; {MOCK_DEFAULT_PORT} with --mock)")
    ap.add_argument("--new", action="store_true", help="start a new run even if an unfinished one is in --out")
    ap.add_argument("--mock-script", action="append", default=None, metavar="FILE",
                    help="--mock only: a UTF-8 text file holding one scripted reply of the mock engine; repeat "
                         "for one reply per request in order (the last repeats)")
    return ap


def read_mock_scripts(paths) -> list | None:
    """The texts of the --mock-script files, in order (None when none were given)."""
    if not paths:
        return None
    out = []
    for p in paths:
        try:
            with open(p, "r", encoding="utf-8") as f:
                text = f.read()
        except OSError as e:
            raise BenchError(f"--mock-script {p}: cannot read ({e.strerror or e})") from None
        except UnicodeDecodeError:
            raise BenchError(f"--mock-script {p}: not UTF-8 text") from None
        if not text.strip():
            raise BenchError(f"--mock-script {p}: empty")
        out.append(text)
    return out


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run; returns the exit code."""
    a = build_parser().parse_args(argv)
    try:
        bench = Bench(a.matrix, a.engine, a.out, mock=a.mock, time_scale=a.time_scale, budget_hours=a.budget_hours,
                      dry_run=a.dry_run, port=a.port, new_run=a.new, mock_scripts=read_mock_scripts(a.mock_script))
        return bench.run()
    except (BenchError, results.ResultsError) as e:
        say(f"error: {e}")
        return 1
    except KeyboardInterrupt:
        say("interrupted: the run is resumable with the same command")
        return 130


if __name__ == "__main__":
    sys.exit(main())
