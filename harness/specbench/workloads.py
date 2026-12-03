"""Workload fixtures: strict loading, git materialisation, per-session sandboxes and answer checks.

A workspace (docs/CONTRACT.md, "Workspaces") is a folder

    fixtures/workspaces/<id>/
      workspace.json    {"id", "category", "title", "summary", "languages"}
      tree/             the final file tree
      pre/              earlier versions of some files
      history.json      the commits that build tree/ from nothing
      sessions.json     the scripted user sessions and their checks

load() validates all of it against the contract and reports every problem at
once with its location.  materialise() replays history.json into a real git
repository with fixed author and dates (so commit hashes are reproducible) and
proves the result equals tree/ byte for byte.  sandbox() hands each session a
fresh copy of a materialised repository.  evaluate_checks() decides a turn's
checks from the final answer text and the sandbox tree, with no build step.

CLI (from harness/, or with harness/ on PYTHONPATH):

    python -m specbench.workloads validate [--all | ID] [--materialise]

--all also checks that the core sessions of the seven workspaces together use
every typing variant (the report's S1 verdict needs each one, the instant case
included).  --materialise replays every validated workspace into git twice and
checks that both copies end on the same commit hash.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from specbench import FIXTURES_DIR, WORK_DIR
from specbench import traces

WORKSPACE_IDS = ("cpp", "pyml", "rust", "book", "prose", "planning", "general")
# Workspaces outside the benchmark's seven: built for one question each, loaded and validated like the others,
# but never part of "core", "all", --all or the microbench's material, so none of those change when one is added.
# A matrix reaches their sessions by id.  They may hold more than two non-core sessions.
#   mixed   the cpp workspace's library with a prose handbook beside the code: does a project that mixes kinds
#           of files need more than one entry in the expert index?
EXTRA_WORKSPACE_IDS = ("mixed",)
ALL_WORKSPACE_IDS = WORKSPACE_IDS + EXTRA_WORKSPACE_IDS
SESSION_KINDS = ("qa", "edit", "write")
CHECK_TYPES = ("answer_contains_all", "answer_contains_any", "answer_regex", "file_contains",
               "file_not_contains", "file_exists")

MIN_COMMITS = 8
RECENT_COMMITS = 3                         # the last three commits ...
RECENT_WINDOW = timedelta(hours=24)        # ... are dated within this long before "now"
MAX_TYPED_CHARS = 160
MAX_TOKENS_CAP = 32768

# Default home of materialised repositories (one per workspace, reused by sandbox()).
MATERIALISED_DIR = WORK_DIR / "materialised"

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class WorkloadError(ValueError):
    """A fixture does not match the contract, or a git step failed.  ``problems`` lists every issue."""

    def __init__(self, problems):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("; ".join(self.problems))


@dataclass
class Workspace:
    """One validated workspace."""

    id: str
    root: Path
    meta: dict
    history: dict
    sessions: list

    @property
    def tree(self) -> Path:
        return self.root / "tree"

    @property
    def pre(self) -> Path:
        return self.root / "pre"

    def session(self, session_id: str) -> dict:
        """The session with this id; KeyError when there is none."""
        for s in self.sessions:
            if s["id"] == session_id:
                return s
        raise KeyError(f"{self.id}: no session {session_id!r}")

    def core_sessions(self) -> list:
        """The sessions every config runs."""
        return [s for s in self.sessions if s["core"]]


# ===========================================================================
# Small helpers
# ===========================================================================

def _read_json(path: Path, problems: list):
    """Parse a JSON file as UTF-8; on failure record why and return None."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        problems.append(f"{path.name}: missing")
    except UnicodeDecodeError:
        problems.append(f"{path.name}: not UTF-8")
    except json.JSONDecodeError as e:
        problems.append(f"{path.name}: invalid JSON at line {e.lineno} column {e.colno}: {e.msg}")
    except OSError as e:
        problems.append(f"{path.name}: cannot read ({e.strerror or e})")
    return None


def _parse_time(text, where: str, problems: list) -> datetime | None:
    """An ISO 8601 timestamp with a time zone; records a problem and returns None otherwise."""
    if not isinstance(text, str) or not text:
        problems.append(f"{where}: expected an ISO 8601 timestamp string, not {text!r}")
        return None
    try:
        t = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
    except ValueError:
        problems.append(f"{where}: {text!r} is not an ISO 8601 timestamp")
        return None
    if t.tzinfo is None:
        problems.append(f"{where}: {text!r} has no time zone (write +00:00)")
        return None
    return t


def _path_problem(p) -> str | None:
    """Why ``p`` is not a safe relative POSIX fixture path, or None when it is."""
    if not isinstance(p, str) or not p:
        return f"{p!r} is not a non-empty string"
    if "\\" in p:
        return f"{p!r} uses backslashes (write POSIX paths with /)"
    if p.startswith("/") or re.match(r"^[A-Za-z]:", p):
        return f"{p!r} is absolute"
    parts = p.split("/")
    if any(x in ("", ".", "..") for x in parts):
        return f"{p!r} has empty, '.' or '..' components"
    if parts[0] == ".git":
        return f"{p!r} points into .git"
    return None


def _list_files(root: Path) -> list[str]:
    """Every regular file under ``root`` as a sorted relative POSIX path (``.git`` excluded)."""
    out = []
    if not root.is_dir():
        return out
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        for name in filenames:
            full = Path(dirpath) / name
            out.append(full.relative_to(root).as_posix())
    return sorted(out)


def _exact_keys(obj, keys: set, where: str, problems: list, optional: set = frozenset()) -> bool:
    """``obj`` must be an object with exactly ``keys`` (plus any of ``optional``)."""
    if not isinstance(obj, dict):
        problems.append(f"{where}: expected an object, not {type(obj).__name__}")
        return False
    missing = sorted(keys - set(obj))
    extra = sorted(set(obj) - keys - set(optional))
    if missing:
        problems.append(f"{where}: missing key(s) {', '.join(missing)}")
    if extra:
        problems.append(f"{where}: unexpected key(s) {', '.join(map(str, extra))}")
    return True


# ===========================================================================
# Validation
# ===========================================================================

def _validate_meta(meta, ws_id: str, problems: list) -> None:
    """workspace.json: {"id", "category", "title", "summary", "languages": [...]}."""
    if not _exact_keys(meta, {"id", "category", "title", "summary", "languages"}, "workspace.json", problems):
        return
    if meta.get("id") != ws_id:
        problems.append(f"workspace.json: id {meta.get('id')!r} does not match the folder name {ws_id!r}")
    for k in ("category", "title", "summary"):
        if k in meta and (not isinstance(meta[k], str) or not meta[k].strip()):
            problems.append(f"workspace.json: {k} must be a non-empty string")
    langs = meta.get("languages")
    if "languages" in meta and (not isinstance(langs, list) or not all(isinstance(x, str) and x for x in langs)):
        problems.append("workspace.json: languages must be a list of non-empty strings")


def _validate_history(history, tree_files: set, pre_files: set, root: Path, problems: list) -> None:
    """history.json: the commit list must rebuild tree/ exactly, with the contract's date rules."""
    if not _exact_keys(history, {"now", "author", "commits"}, "history.json", problems):
        return
    now = _parse_time(history.get("now"), "history.json now", problems)
    author = history.get("author")
    if _exact_keys(author, {"name", "email"}, "history.json author", problems):
        for k in ("name", "email"):
            if not isinstance(author.get(k), str) or not author.get(k, "").strip():
                problems.append(f"history.json author.{k}: a non-empty string")
    commits = history.get("commits")
    if not isinstance(commits, list):
        problems.append("history.json commits: expected a list")
        return
    if len(commits) < MIN_COMMITS:
        problems.append(f"history.json commits: {len(commits)} commits, the contract asks for at least {MIN_COMMITS}")

    state: dict[str, tuple[str, bytes]] = {}               # path -> (source folder, content)
    prev_date = None
    used_pre: set[str] = set()
    for i, c in enumerate(commits):
        where = f"history.json commits[{i}]"
        if not _exact_keys(c, {"message", "date"}, where, problems, optional={"files", "from_pre"}):
            continue
        if not isinstance(c.get("message"), str) or not c["message"].strip():
            problems.append(f"{where}.message: a non-empty string")
        date = _parse_time(c.get("date"), f"{where}.date", problems)
        files, from_pre = c.get("files", []), c.get("from_pre", [])
        if not isinstance(files, list) or not isinstance(from_pre, list):
            problems.append(f"{where}: files and from_pre must be lists")
            continue
        if not files and not from_pre:
            problems.append(f"{where}: commits nothing (files and from_pre both empty)")
        both = sorted(set(files) & set(from_pre))
        if both:
            problems.append(f"{where}: {', '.join(both)} in both files and from_pre")
        for name, lst in (("files", files), ("from_pre", from_pre)):
            if len(set(lst)) != len(lst):
                problems.append(f"{where}.{name}: lists a path twice")
        # -- dates: in order, not after now, the last three within a day of now --
        if date is not None:
            if prev_date is not None and date < prev_date:
                problems.append(f"{where}.date: earlier than the commit before it")
            if now is not None and date > now:
                problems.append(f"{where}.date: after history.json now")
            if now is not None and i >= len(commits) - RECENT_COMMITS and not now - RECENT_WINDOW <= date <= now:
                problems.append(f"{where}.date: one of the last {RECENT_COMMITS} commits, must be within "
                                f"24 hours before now")
            prev_date = date
        # -- content: apply the commit to the simulated work tree --------------
        changed = 0
        modified_existing = 0                              # paths that existed before and get new content
        recent = i >= len(commits) - RECENT_COMMITS
        for folder, lst, avail in (("tree", files, tree_files), ("pre", from_pre, pre_files)):
            for p in lst:
                bad = _path_problem(p)
                if bad:
                    problems.append(f"{where}: {bad}")
                    continue
                if p not in avail:
                    problems.append(f"{where}: {p} is not a file under {folder}/")
                    continue
                if folder == "pre":
                    used_pre.add(p)
                data = (root / folder / p).read_bytes()
                if p not in state or state[p][1] != data:
                    changed += 1
                    if p in state:
                        modified_existing += 1
                state[p] = (folder, data)
        if (files or from_pre) and changed == 0:
            problems.append(f"{where}: changes no file content (git would refuse an empty commit)")
        elif recent and modified_existing == 0:
            # A recent commit may add a file next to its edits, but it must edit something that was there.
            problems.append(f"{where}: one of the last {RECENT_COMMITS} commits, must change existing files "
                            f"(it only adds new ones)")

    # -- after the last commit the work tree must be tree/ exactly --------------
    missing = sorted(tree_files - set(state))
    if missing:
        problems.append(f"history.json: tree/ files never committed: {', '.join(missing[:10])}")
    stale = sorted(p for p, (folder, _) in state.items() if folder == "pre")
    if stale:
        problems.append(f"history.json: files whose last commit is a pre/ version: {', '.join(stale[:10])}")
    unused = sorted(pre_files - used_pre)
    if unused:
        problems.append(f"pre/: files no commit uses: {', '.join(unused[:10])}")


def _regex_patterns(chk: dict):
    """The patterns of an answer_regex check: ``values`` when given, else ``[pattern]``."""
    if "values" in chk:
        return chk["values"]
    if "pattern" in chk:
        return [chk["pattern"]]
    return None


def _validate_check(chk, where: str, problems: list) -> None:
    """One check object: a known type with exactly its fields."""
    if not isinstance(chk, dict) or not isinstance(chk.get("type"), str):
        problems.append(f"{where}: expected an object with a type")
        return
    t = chk["type"]
    if t not in CHECK_TYPES:
        problems.append(f"{where}: unknown check type {t!r} (one of {', '.join(CHECK_TYPES)})")
        return

    def values_ok(key: str = "values") -> None:
        v = chk.get(key)
        if not isinstance(v, list) or not v or not all(isinstance(x, str) and x for x in v):
            problems.append(f"{where}.{key}: a non-empty list of non-empty strings")

    if t in ("answer_contains_all", "answer_contains_any"):
        _exact_keys(chk, {"type", "values"}, where, problems)
        values_ok()
    elif t == "answer_regex":
        # Patterns that must all match: "values" (the form every other check uses) or a single
        # "pattern"; both may be given only when they say the same thing.
        _exact_keys(chk, {"type"}, where, problems, optional={"pattern", "values"})
        pats = _regex_patterns(chk)
        if "pattern" not in chk and "values" not in chk:
            problems.append(f"{where}: answer_regex needs values (a list of patterns) or pattern")
        elif "pattern" in chk and "values" in chk and chk.get("values") != [chk.get("pattern")]:
            problems.append(f"{where}: answer_regex pattern and values disagree (give one, or values == [pattern])")
        elif not isinstance(pats, list) or not pats or not all(isinstance(p, str) and p for p in pats):
            problems.append(f"{where}: answer_regex patterns must be non-empty strings")
        else:
            for p in pats:
                try:
                    re.compile(p)
                except re.error as e:
                    problems.append(f"{where}: pattern {p!r} does not compile ({e})")
    else:
        keys = {"type", "path"} if t == "file_exists" else {"type", "path", "values"}
        _exact_keys(chk, keys, where, problems)
        bad = _path_problem(chk.get("path"))
        if bad:
            problems.append(f"{where}.path: {bad}")
        if t != "file_exists":
            values_ok()


def _validate_sessions(doc, tree_files: set, root: Path, problems: list, extra: bool = False) -> list:
    """sessions.json: two core sessions of two turns, two non-core sessions, every turn well formed.

    ``extra``: a workspace outside the benchmark's seven (EXTRA_WORKSPACE_IDS) may hold more than two
    non-core sessions; everything else is held to the same rules."""
    if not _exact_keys(doc, {"sessions"}, "sessions.json", problems):
        return []
    sessions = doc.get("sessions")
    if not isinstance(sessions, list):
        problems.append("sessions.json sessions: expected a list")
        return []
    seen_ids = set()
    for si, s in enumerate(sessions):
        sw = f"sessions.json sessions[{si}]"
        if not _exact_keys(s, {"id", "core", "kind", "turns"}, sw, problems):
            continue
        sid = s.get("id")
        if not isinstance(sid, str) or not _SESSION_ID_RE.match(sid):
            problems.append(f"{sw}.id: 1-64 letters, digits, '.', '_' or '-', not {sid!r}")
        elif sid in seen_ids:
            problems.append(f"{sw}.id: {sid!r} is used twice")
        else:
            seen_ids.add(sid)
            sw = f"sessions.json {sid}"
        if not isinstance(s.get("core"), bool):
            problems.append(f"{sw}.core: true or false")
        if s.get("kind") not in SESSION_KINDS:
            problems.append(f"{sw}.kind: one of {', '.join(SESSION_KINDS)}, not {s.get('kind')!r}")
        turns = s.get("turns")
        if not isinstance(turns, list) or not turns:
            problems.append(f"{sw}.turns: a non-empty list")
            continue
        for ti, turn in enumerate(turns):
            _validate_turn(turn, f"{sw} turns[{ti}]", tree_files, root, problems)
    # -- the contract's session counts ---------------------------------------
    good = [s for s in sessions if isinstance(s, dict)]
    core = [s for s in good if s.get("core") is True]
    other = [s for s in good if s.get("core") is False]
    if len(core) != 2:
        problems.append(f"sessions.json: {len(core)} core sessions, the contract asks for exactly 2")
    for s in core:
        if isinstance(s.get("turns"), list) and len(s["turns"]) != 2:
            problems.append(f"sessions.json {s.get('id')}: a core session has exactly 2 turns, not {len(s['turns'])}")
    if extra and len(other) < 2:
        problems.append(f"sessions.json: {len(other)} non-core sessions, the contract asks for at least 2")
    elif not extra and len(other) != 2:
        problems.append(f"sessions.json: {len(other)} non-core sessions, the contract asks for exactly 2")
    return sessions


def _validate_turn(turn, where: str, tree_files: set, root: Path, problems: list) -> None:
    """One turn: text, typing variant, speed, paste file, token cap, expected files, checks, and a trace."""
    keys = {"user", "typing", "wpm", "paste_file", "max_tokens", "expect_files", "checks"}
    if not _exact_keys(turn, keys, where, problems):
        return
    user, typing, wpm = turn.get("user"), turn.get("typing"), turn.get("wpm")
    if not isinstance(user, str) or not user.strip():
        problems.append(f"{where}.user: a non-empty string")
        user = None
    if typing not in traces.VARIANTS:
        problems.append(f"{where}.typing: one of {', '.join(traces.VARIANTS)}, not {typing!r}")
        typing = None
    if user is not None and typing not in (None, "instant") and len(user) > MAX_TYPED_CHARS:
        problems.append(f"{where}.user: {len(user)} characters, a typed text is at most {MAX_TYPED_CHARS}")
    if isinstance(wpm, bool) or not isinstance(wpm, (int, float)) or not 5 <= wpm <= 300:
        problems.append(f"{where}.wpm: a number from 5 to 300, not {wpm!r}")
        wpm = None
    # -- paste file iff paste_then_instruct ----------------------------------
    paste = turn.get("paste_file")
    paste_text = None
    if typing == "paste_then_instruct":
        bad = _path_problem(paste)
        if bad:
            problems.append(f"{where}.paste_file: {bad}")
        elif paste not in tree_files:
            problems.append(f"{where}.paste_file: {paste} is not a file under tree/")
        else:
            try:
                paste_text = (root / "tree" / paste).read_text(encoding="utf-8")
            except UnicodeDecodeError:
                problems.append(f"{where}.paste_file: {paste} is not UTF-8 text")
            if paste_text == "":
                problems.append(f"{where}.paste_file: {paste} is empty")
    elif paste is not None:
        problems.append(f"{where}.paste_file: must be null unless typing is paste_then_instruct")
    # -- token cap, expected files, checks -------------------------------------
    mt = turn.get("max_tokens")
    if isinstance(mt, bool) or not isinstance(mt, int) or not 1 <= mt <= MAX_TOKENS_CAP:
        problems.append(f"{where}.max_tokens: an integer 1..{MAX_TOKENS_CAP}, not {mt!r}")
    ef = turn.get("expect_files")
    if not isinstance(ef, list):
        problems.append(f"{where}.expect_files: a list of paths")
    else:
        for p in ef:
            bad = _path_problem(p)
            if bad:
                problems.append(f"{where}.expect_files: {bad}")
            elif p not in tree_files:
                problems.append(f"{where}.expect_files: {p} is not a file under tree/")
    checks = turn.get("checks")
    if not isinstance(checks, list):
        problems.append(f"{where}.checks: a list")
    else:
        for ci, chk in enumerate(checks):
            _validate_check(chk, f"{where}.checks[{ci}]", problems)
    # -- the turn must produce a valid typing trace ----------------------------
    if user is not None and typing is not None and wpm is not None \
            and (typing != "paste_then_instruct" or paste_text):
        try:
            traces.generate(user, typing, wpm, 0, paste_text=paste_text)
        except (ValueError, AssertionError) as e:
            problems.append(f"{where}: no typing trace can be made ({e})")


def workspace_dir(ws: str | os.PathLike, fixtures: str | os.PathLike | None = None) -> Path:
    """The folder of workspace ``ws``: a known id under ``fixtures``, or a path to a workspace folder."""
    base = Path(fixtures) if fixtures is not None else FIXTURES_DIR
    if isinstance(ws, str) and ws in ALL_WORKSPACE_IDS:
        return base / ws
    p = Path(ws)
    if p.is_dir():
        return p
    raise WorkloadError(f"unknown workspace {str(ws)!r} (one of {', '.join(ALL_WORKSPACE_IDS)}, or a folder)")


def load(ws: str | os.PathLike, fixtures: str | os.PathLike | None = None) -> Workspace:
    """Load and strictly validate one workspace; WorkloadError lists every problem found."""
    root = workspace_dir(ws, fixtures).resolve()
    ws_id = root.name
    problems: list[str] = []
    if ws_id not in ALL_WORKSPACE_IDS:
        problems.append(f"folder name {ws_id!r} is not a workspace id ({', '.join(ALL_WORKSPACE_IDS)})")
    if not root.is_dir():
        raise WorkloadError(f"{root}: workspace folder missing")
    for sub in ("tree", "pre"):
        if not (root / sub).is_dir():
            problems.append(f"{sub}/: folder missing")
    if (root / "tree" / ".git").exists():
        problems.append("tree/: must not contain a .git folder")
    tree_files = set(_list_files(root / "tree"))
    pre_files = set(_list_files(root / "pre"))
    if not tree_files:
        problems.append("tree/: holds no files")
    meta = _read_json(root / "workspace.json", problems)
    history = _read_json(root / "history.json", problems)
    sessions_doc = _read_json(root / "sessions.json", problems)
    if meta is not None:
        _validate_meta(meta, ws_id, problems)
    if history is not None:
        _validate_history(history, tree_files, pre_files, root, problems)
    sessions = []
    if sessions_doc is not None:
        sessions = _validate_sessions(sessions_doc, tree_files, root, problems,
                                      extra=ws_id in EXTRA_WORKSPACE_IDS)
    if problems:
        raise WorkloadError([f"{ws_id}: {p}" for p in problems])
    return Workspace(id=ws_id, root=root, meta=meta, history=history, sessions=sessions)


# ===========================================================================
# Git materialisation
# ===========================================================================

def _git(args: list, cwd: Path, env: dict) -> str:
    """Run git and return stdout; WorkloadError with git's stderr on failure."""
    try:
        cp = subprocess.run(["git", *args], cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            stdin=subprocess.DEVNULL, timeout=120, check=False)
    except FileNotFoundError:
        raise WorkloadError("git is not installed or not on PATH") from None
    except subprocess.TimeoutExpired:
        raise WorkloadError(f"git {' '.join(args[:2])} timed out") from None
    if cp.returncode != 0:
        err = cp.stderr.decode("utf-8", errors="replace").strip()
        raise WorkloadError(f"git {' '.join(args[:3])} failed: {err[:500]}")
    return cp.stdout.decode("utf-8", errors="replace")


def _git_env(empty_config: Path) -> dict:
    """An environment that isolates git from the user's and the system's configuration."""
    env = dict(os.environ)
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = str(empty_config)
    env["GIT_TERMINAL_PROMPT"] = "0"
    for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY"):
        env.pop(k, None)
    return env


def _compare_tree(repo: Path, tree: Path) -> list[str]:
    """Differences between a work tree (``.git`` excluded) and tree/, byte for byte."""
    a, b = set(_list_files(repo)), set(_list_files(tree))
    diffs = [f"only in the repo: {p}" for p in sorted(a - b)] + [f"missing from the repo: {p}" for p in sorted(b - a)]
    for p in sorted(a & b):
        if (repo / p).read_bytes() != (tree / p).read_bytes():
            diffs.append(f"content differs: {p}")
    return diffs


def remove_tree(path: str | os.PathLike) -> None:
    """Delete a folder tree, read-only files included (git marks its objects read-only on Windows)."""
    p = Path(path)
    if not p.exists():
        return

    def on_error(func, target, _exc):
        os.chmod(target, stat.S_IWRITE)
        func(target)

    shutil.rmtree(p, onerror=on_error)


def materialise(workspace: Workspace, dest: str | os.PathLike) -> dict:
    """Replay history.json into a git repository at ``dest`` and prove it equals tree/.

    Author, committer and dates come from history.json, the configuration is
    isolated from the user's (no global or system git config, no autocrlf, no
    hooks, no signing), so the same fixture always gives the same commit
    hashes.  ``dest`` must not exist or be empty.  Returns {"path", "head",
    "commits"}.
    """
    if not isinstance(workspace, Workspace):
        raise WorkloadError("materialise: expected a Workspace from load()")
    dest = Path(dest)
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise WorkloadError(f"materialise: {dest} exists and is not an empty folder")
    dest.mkdir(parents=True, exist_ok=True)
    author = workspace.history["author"]
    cfg_dir = Path(tempfile.mkdtemp(prefix="specbench-git-"))
    try:
        empty = cfg_dir / "gitconfig"
        empty.write_text("", encoding="utf-8")
        env = _git_env(empty)
        _git(["init", "-q", "-b", "main"], dest, env)
        for key, value in (("core.autocrlf", "false"), ("core.safecrlf", "false"), ("core.filemode", "false"),
                           ("commit.gpgsign", "false"), ("gc.auto", "0"),
                           ("user.name", author["name"]), ("user.email", author["email"])):
            _git(["config", key, value], dest, env)
        # -- one git commit per history entry, with its own fixed date ----------
        for i, c in enumerate(workspace.history["commits"]):
            paths = []
            for folder, lst in (("tree", c.get("files", [])), ("pre", c.get("from_pre", []))):
                for p in lst:
                    target = dest / p
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(workspace.root / folder / p, target)
                    paths.append(p)
            _git(["add", "--", *paths], dest, env)
            cenv = dict(env, GIT_AUTHOR_NAME=author["name"], GIT_AUTHOR_EMAIL=author["email"],
                        GIT_AUTHOR_DATE=c["date"], GIT_COMMITTER_NAME=author["name"],
                        GIT_COMMITTER_EMAIL=author["email"], GIT_COMMITTER_DATE=c["date"])
            _git(["commit", "-q", "--no-verify", "-m", c["message"]], dest, cenv)
        # -- proof: clean status and a byte-identical work tree -----------------------
        status = _git(["status", "--porcelain"], dest, env).strip()
        if status:
            raise WorkloadError(f"materialise {workspace.id}: work tree not clean after the last commit: {status[:300]}")
        diffs = _compare_tree(dest, workspace.tree)
        if diffs:
            raise WorkloadError([f"materialise {workspace.id}: {d}" for d in diffs[:20]])
        head = _git(["rev-parse", "HEAD"], dest, env).strip()
        count = int(_git(["rev-list", "--count", "HEAD"], dest, env).strip())
    finally:
        remove_tree(cfg_dir)
    return {"path": str(dest), "head": head, "commits": count}


def fingerprint(workspace: Workspace) -> str:
    """sha256 over history.json and every tree/ and pre/ file, to tell when a materialised copy is stale."""
    h = hashlib.sha256()
    h.update((workspace.root / "history.json").read_bytes())
    for folder in ("tree", "pre"):
        for p in _list_files(workspace.root / folder):
            h.update(f"\0{folder}/{p}\0".encode("utf-8"))
            h.update((workspace.root / folder / p).read_bytes())
    return h.hexdigest()


def sandbox(workspace: Workspace, dest: str | os.PathLike, materialised: str | os.PathLike | None = None) -> Path:
    """Give one session a fresh copy of the workspace's materialised repository at ``dest``.

    The materialised repository lives in ``materialised`` (default
    work/materialised/<id>) and is rebuilt when it is missing or older than
    the fixture (by fingerprint).  The copy is checked against tree/ before it
    is handed out, so an edited cache can never leak into a session.
    """
    if not isinstance(workspace, Workspace):
        raise WorkloadError("sandbox: expected a Workspace from load()")
    dest = Path(dest)
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise WorkloadError(f"sandbox: {dest} exists and is not an empty folder")
    src = Path(materialised) if materialised is not None else MATERIALISED_DIR / workspace.id
    marker = src.with_name(src.name + ".json")
    want = fingerprint(workspace)
    fresh = False
    try:
        with open(marker, "r", encoding="utf-8") as f:
            fresh = json.load(f).get("fingerprint") == want and (src / ".git").is_dir()
    except (OSError, ValueError, AttributeError):
        fresh = False
    if not fresh:
        remove_tree(src)
        info = materialise(workspace, src)
        with open(marker, "w", encoding="utf-8") as f:
            json.dump({"fingerprint": want, "head": info["head"], "commits": info["commits"]}, f)
    if dest.exists():
        dest.rmdir()                                       # empty, checked above; copytree creates it
    shutil.copytree(src, dest)
    diffs = _compare_tree(dest, workspace.tree)
    if diffs:
        remove_tree(dest)
        raise WorkloadError([f"sandbox {workspace.id}: {d} (the materialised copy was changed)" for d in diffs[:20]])
    return dest


# ===========================================================================
# Checks
# ===========================================================================

def _sandbox_file(root: Path, rel: str) -> Path | None:
    """The file ``rel`` inside the sandbox, or None when the path escapes it (symlinks resolved)."""
    if _path_problem(rel):
        return None
    base = root.resolve()
    p = (base / rel).resolve()
    try:
        p.relative_to(base)
    except ValueError:
        return None
    return p


def _read_text(p: Path) -> str | None:
    """A file's text as UTF-8 (undecodable bytes replaced), or None when it is not a readable file."""
    try:
        return p.read_text(encoding="utf-8", errors="replace") if p.is_file() else None
    except OSError:
        return None


def evaluate_checks(turn: dict, answer_text: str, sandbox_root: str | os.PathLike) -> dict:
    """Decide every check of ``turn`` from the answer text and the sandbox tree.

    Matching is case-insensitive (casefold for substrings, re.IGNORECASE for
    patterns, which also use re.MULTILINE).  Returns {"passed", "total",
    "failed"}, where ``failed`` holds one readable line per failed check.
    ``file_not_contains`` passes for a file that does not exist (it contains
    nothing); a path that escapes the sandbox always fails.
    """
    if not isinstance(turn, dict) or not isinstance(turn.get("checks"), list):
        raise WorkloadError("evaluate_checks: turn must be an object with a checks list")
    answer = answer_text if isinstance(answer_text, str) else ""
    ans = answer.casefold()
    root = Path(sandbox_root)
    failed: list[str] = []
    for i, chk in enumerate(turn["checks"]):
        t = chk.get("type") if isinstance(chk, dict) else None
        tag = f"check {i} {t}"
        if t == "answer_contains_all":
            miss = [v for v in chk.get("values") or [] if str(v).casefold() not in ans]
            if miss:
                failed.append(f"{tag}: answer lacks {miss!r}")
        elif t == "answer_contains_any":
            vals = chk.get("values") or []
            if not any(str(v).casefold() in ans for v in vals):
                failed.append(f"{tag}: answer has none of {vals!r}")
        elif t == "answer_regex":
            pats = _regex_patterns(chk) or []
            miss = []
            for p in pats:
                try:
                    if not re.search(p, answer, re.IGNORECASE | re.MULTILINE):
                        miss.append(p)
                except (re.error, TypeError):
                    miss.append(p)
            if miss or not pats:
                failed.append(f"{tag}: answer does not match {miss or pats!r}")
        elif t in ("file_contains", "file_not_contains", "file_exists"):
            rel = chk.get("path")
            p = _sandbox_file(root, rel) if isinstance(rel, str) else None
            if p is None:
                failed.append(f"{tag}: path {rel!r} is not inside the sandbox")
                continue
            text = _read_text(p)
            if t == "file_exists":
                if text is None:
                    failed.append(f"{tag}: {rel} does not exist")
            elif t == "file_contains":
                if text is None:
                    failed.append(f"{tag}: {rel} does not exist")
                else:
                    miss = [v for v in chk.get("values") or [] if str(v).casefold() not in text.casefold()]
                    if miss:
                        failed.append(f"{tag}: {rel} lacks {miss!r}")
            else:
                if text is not None:
                    hit = [v for v in chk.get("values") or [] if str(v).casefold() in text.casefold()]
                    if hit:
                        failed.append(f"{tag}: {rel} still contains {hit!r}")
        else:
            failed.append(f"{tag}: unknown check type")
    total = len(turn["checks"])
    return {"passed": total - len(failed), "total": total, "failed": failed}


# ===========================================================================
# CLI
# ===========================================================================

def core_variant_gaps(workspaces: list) -> list[str]:
    """Typing variants no core turn of ``workspaces`` uses (empty when every variant is covered).

    The benchmark matrices run the core sessions only, and the S1 kill
    criterion is judged per typing variant with the instant case required, so
    the core set as a whole must contain every variant.
    """
    used = {t.get("typing") for ws in workspaces for s in ws.core_sessions() for t in s.get("turns") or []}
    return [v for v in traces.VARIANTS if v not in used]


def check_reproducible(workspace: Workspace, scratch: str | os.PathLike) -> dict:
    """Materialise ``workspace`` twice under ``scratch`` and compare the head commits.

    Returns {"head", "commits"}; WorkloadError when the two heads differ.  The
    two copies are removed again whatever happens.
    """
    base = Path(scratch)
    copies = [base / f"{workspace.id}-a", base / f"{workspace.id}-b"]
    try:
        infos = []
        for d in copies:
            remove_tree(d)
            infos.append(materialise(workspace, d))
    finally:
        for d in copies:
            remove_tree(d)
    if infos[0]["head"] != infos[1]["head"]:
        raise WorkloadError(f"materialise {workspace.id}: two replays end on different commits "
                            f"({infos[0]['head'][:12]} and {infos[1]['head'][:12]})")
    return {"head": infos[0]["head"], "commits": infos[0]["commits"]}


def _ascii(text: str) -> str:
    """Console-safe text: anything outside ASCII becomes '?'."""
    return text.encode("ascii", errors="replace").decode("ascii")


def main(argv: list[str] | None = None) -> int:
    """``validate [--all | ID] [--materialise]``: print one verdict per workspace; exit 1 when any fails."""
    ap = argparse.ArgumentParser(prog="python -m specbench.workloads", description="Workload fixture tools.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="validate workspaces against docs/CONTRACT.md")
    group = v.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="the benchmark's seven workspaces")
    group.add_argument("id", nargs="?", choices=ALL_WORKSPACE_IDS, help="one workspace id")
    v.add_argument("--fixtures", default=str(FIXTURES_DIR), help="the fixtures/workspaces folder")
    v.add_argument("--materialise", action="store_true",
                   help="also replay each workspace into git twice and check the commit hashes match")
    a = ap.parse_args(argv)
    ids = list(WORKSPACE_IDS) if a.all else [a.id]
    bad = 0
    loaded: list[Workspace] = []
    # Scratch for --materialise: one temp folder under work/, removed at the end.
    scratch = None
    if a.materialise:
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        scratch = Path(tempfile.mkdtemp(prefix="validate-", dir=WORK_DIR))
    for ws_id in ids:
        folder = Path(a.fixtures) / ws_id
        if not folder.is_dir():
            print(f"FAIL {ws_id}: folder missing ({_ascii(str(folder))})")
            bad += 1
            continue
        try:
            ws = load(folder)
        except WorkloadError as e:
            bad += 1
            print(f"FAIL {ws_id}: {len(e.problems)} problem(s)")
            for p in e.problems:
                print("  - " + _ascii(p))
            continue
        loaded.append(ws)
        line = (f"ok   {ws_id}: {len(ws.sessions)} sessions, {len(ws.history['commits'])} commits, "
                f"{len(_list_files(ws.tree))} files")
        # -- optional: two git replays must give the same head ---------------------
        if scratch is not None:
            try:
                rep = check_reproducible(ws, scratch)
                line += f", head {rep['head'][:12]} twice"
            except WorkloadError as e:
                bad += 1
                line = f"FAIL {ws_id}: " + _ascii("; ".join(e.problems))
        print(line)
    if scratch is not None:
        remove_tree(scratch)
    # -- across workspaces: the core sessions must use every typing variant ---------
    if a.all and len(loaded) == len(WORKSPACE_IDS):
        gaps = core_variant_gaps(loaded)
        if gaps:
            bad += 1
            print(f"FAIL core sessions: no core turn uses typing {', '.join(gaps)}")
        else:
            print(f"ok   core sessions: every typing variant is used ({', '.join(traces.VARIANTS)})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
