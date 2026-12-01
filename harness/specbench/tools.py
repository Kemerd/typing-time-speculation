"""The agent's tool sandbox: read, grep, glob, ls, edit and write over one workspace root.

Every tool the agent (and the speculative read-ahead) can call runs through a
Toolbox.  The Toolbox is pure Python and deterministic: listings are sorted,
output formats never depend on the platform, and the tool definitions it
hands the model serialise to the same bytes on every call, so the prompt
prefix the server caches never changes because of the tool list.

Rules applied to every call (docs/CONTRACT.md, "Rules for speculative reads"):

    paths     resolved with symlinks (and Windows junctions) followed; a path
              whose lexical form or real location leaves the root is refused
    deny      .env*, *.pem, *.key, id_*, .ssh/, .aws/, .gnupg/, *secret*,
              *credential*, .git/ (case-insensitive, any path component);
              denied entries are also hidden from ls, glob and grep
    caps      64 KiB of file text per read call (larger files are paged
              with offset and limit), 256 KiB of read-tool output per turn,
              64 KiB per write, result caps for grep, glob and ls
    read_only edit and write are refused (and left out of schema())

call() never raises: every failure comes back as text starting with
"Error: ", which is what the model sees as the tool result.

key() is the cache key the speculative tool cache (feature S3) and the agent
share.  It is the tool name, the normalised arguments (defaults filled in,
paths in one canonical form), a fingerprint of this Toolbox's rules, and a
hash of what the result depends on: the file's content for read, and the
sorted path + mtime + size listing of the searched scope for grep, glob and
ls.  A cached result therefore matches a key only while the workspace it was
computed from is unchanged.
"""
from __future__ import annotations

import copy
import fnmatch
import hashlib
import json
import os
import posixpath
import re
import threading

# ---------------------------------------------------------------------------
# Policy defaults.  The deny list is the contract's; patterns ending in "/"
# name a directory anywhere in the path, the others are fnmatch patterns
# tested against every path component, case-insensitively.
# ---------------------------------------------------------------------------
DEFAULT_DENY = (".env*", "*.pem", "*.key", "id_*", ".ssh/", ".aws/", ".gnupg/",
                "*secret*", "*credential*", ".git/")

# Size and result caps.  file_bytes and turn_bytes are the contract's figures;
# the others bound the work and output of a single call.
DEFAULT_CAPS = {
    "file_bytes": 64 * 1024,         # file text one read returns, and the most one write may store
    "turn_bytes": 256 * 1024,        # read-tool output (read, grep, glob, ls) handed out per turn
    "scan_bytes": 8 * 1024 * 1024,   # files above this are refused by read/edit and skipped by grep
    "grep_matches": 200,             # matching lines one grep returns
    "glob_results": 500,             # paths one glob returns
    "ls_entries": 500,               # entries one ls returns
    "line_chars": 2000,              # characters of one line read shows before cutting it
    "grep_line_chars": 400,          # characters of one matching line grep shows
}

# Lines a read returns when the caller gives no limit.
READ_LIMIT_DEFAULT = 2000

# Tool names in the fixed order schema() lists them.
TOOL_NAMES = ("read", "grep", "glob", "ls", "edit", "write")
READ_TOOLS = frozenset({"read", "grep", "glob", "ls"})
WRITE_TOOLS = frozenset({"edit", "write"})

# Every refused or failed call's text starts with this.
ERROR_PREFIX = "Error: "

# Bytes of a file inspected for a NUL byte when deciding it is binary.
_BINARY_SNIFF = 8192

# A speculative grep (Toolbox(speculative=True)) refuses to scan a line longer than this many
# times grep_line_chars: Python's re holds the GIL for a whole match, and a predicted pattern on
# a megabyte line could stall every thread of the harness, the typing replay included.
SPEC_GREP_LINE_FACTOR = 4

# Arguments each tool accepts, and which of them are required.
_ARGS = {
    "read": ({"path", "offset", "limit"}, {"path"}),
    "grep": ({"pattern", "path", "glob"}, {"pattern"}),
    "glob": ({"pattern"}, {"pattern"}),
    "ls": ({"path"}, set()),
    "edit": ({"path", "old_string", "new_string"}, {"path", "old_string", "new_string"}),
    "write": ({"path", "content"}, {"path", "content"}),
}


class _Refusal(Exception):
    """A call that cannot proceed; its message becomes the tool result after ERROR_PREFIX."""


def is_error(text) -> bool:
    """True when ``text`` is a tool result that reports a refusal or failure."""
    return isinstance(text, str) and text.startswith(ERROR_PREFIX)


def _canonical(obj) -> str:
    """Compact JSON with sorted keys and ASCII escapes: one byte string per value."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def _sha256(data: bytes) -> str:
    """Hex SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


# ===========================================================================
# Glob patterns
# ===========================================================================

def _glob_fragment(pattern: str) -> str:
    """Translate one glob pattern into a regular-expression fragment (no anchors).

    Supported syntax:
        **/     zero or more whole directories
        **      anything, slashes included (at the end, or not followed by /)
        *       any run of characters inside one path component
        ?       one character other than /
        [abc]   a character class ([!abc] negates)
        {a,b}   alternatives (not nested); each alternative is itself a glob
    Everything else matches literally.
    """
    out = []
    i, n = 0, len(pattern)
    while i < n:
        c = pattern[i]
        # -- double star: directories or everything ------------------------
        if pattern.startswith("**", i):
            j = i + 2
            if j < n and pattern[j] == "/":
                out.append("(?:.*/)?")
                i = j + 1
            else:
                out.append(".*")
                i = j
            continue
        # -- single-component wildcards ------------------------------------
        if c == "*":
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[":
            # a class runs to the next "]" (a "]" right after the opener is literal)
            j = pattern.find("]", i + 2)
            if j == -1:
                out.append(re.escape(c))
            else:
                body = pattern[i + 1:j]
                if body.startswith("!"):
                    body = "^" + body[1:]
                body = body.replace("\\", "\\\\")
                out.append("[" + body + "]")
                i = j + 1
                continue
        elif c == "{":
            # alternatives: translate each one, so "*.{cpp,h}" works
            j = pattern.find("}", i + 1)
            inner = pattern[i + 1:j] if j != -1 else ""
            if j == -1 or "{" in inner:
                out.append(re.escape(c))
            else:
                alts = [_glob_fragment(a) for a in inner.split(",")]
                out.append("(?:" + "|".join(alts) + ")")
                i = j + 1
                continue
        else:
            out.append(re.escape(c))
        i += 1
    return "".join(out)


def glob_regex(pattern: str) -> "re.Pattern":
    """A compiled regex that full-matches the relative POSIX paths ``pattern`` selects (case-sensitive)."""
    return re.compile(_glob_fragment(pattern) + r"\Z", re.DOTALL)


# ===========================================================================
# Tool cache
# ===========================================================================

class ToolCache:
    """Thread-safe store of read-tool results by Toolbox.key().

    The speculative read-ahead puts results here; the agent looks a call up
    by its key and, on a hit, uses the stored result instead of running the
    tool.  Each entry keeps the result text and the milliseconds the original
    execution took, so the agent can report the time a hit saved.  Because a
    key embeds the content hash of what the result depends on, an entry for
    a since-changed workspace is simply never matched.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._entries: dict[str, dict] = {}

    def put(self, key: str, result: str, ms: float) -> None:
        """Store ``result`` (the tool's text) under ``key`` with its execution time in ms."""
        if not isinstance(key, str) or not key:
            raise ValueError("key: a non-empty string from Toolbox.key()")
        if not isinstance(result, str):
            raise ValueError("result: the tool's result text")
        if not isinstance(ms, (int, float)) or isinstance(ms, bool) or ms < 0:
            raise ValueError(f"ms: a non-negative number of milliseconds, not {ms!r}")
        with self._lock:
            self._entries[key] = {"result": result, "ms": float(ms)}

    def get(self, key) -> dict | None:
        """A copy of the entry for ``key`` ({"result", "ms"}), or None."""
        if not isinstance(key, str):
            return None
        with self._lock:
            entry = self._entries.get(key)
            return dict(entry) if entry is not None else None

    def keys(self) -> list:
        """Every stored key, sorted."""
        with self._lock:
            return sorted(self._entries)

    def clear(self) -> None:
        """Drop every entry."""
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


# ===========================================================================
# Toolbox
# ===========================================================================

class Toolbox:
    """The six workspace tools over one root directory, with the sandbox rules applied to every call.

    ``root``       the workspace directory (it must exist); its real path
                   (links resolved) is the boundary every path is held to
    ``read_only``  refuse edit and write, and leave them out of schema()
    ``deny``       deny patterns (see DEFAULT_DENY for the syntax)
    ``caps``       overrides for DEFAULT_CAPS; unknown keys are an error
    ``speculative`` the toolbox runs model-predicted calls ahead of the turn
                   (feature S3): grep refuses a file with a line longer than
                   SPEC_GREP_LINE_FACTOR x grep_line_chars instead of running
                   the regex over it.  A refusal is never cached, so the
                   agent's own grep still searches it; every result that is
                   cached is exactly the result a normal Toolbox gives.

    The constructor raises ValueError on bad arguments; call() and key()
    never raise.
    """

    def __init__(self, root, read_only: bool = False, deny=DEFAULT_DENY, caps: dict | None = None, *,
                 speculative: bool = False):
        # -- the root must be an existing directory --------------------------
        if not isinstance(root, (str, os.PathLike)) or not os.fspath(root):
            raise ValueError("root: the workspace directory, as a path")
        real = os.path.realpath(os.fspath(root))
        if not os.path.isdir(real):
            raise ValueError(f"root: {os.fspath(root)!r} is not an existing directory")
        self.root = real
        self._root_cmp = os.path.normcase(real)
        # -- mode -------------------------------------------------------------
        if not isinstance(read_only, bool):
            raise ValueError(f"read_only: true or false, not {read_only!r}")
        self.read_only = read_only
        if not isinstance(speculative, bool):
            raise ValueError(f"speculative: true or false, not {speculative!r}")
        self.speculative = speculative
        # -- deny patterns, kept lower-case for case-insensitive matching ---------
        if isinstance(deny, str) or deny is None:
            raise ValueError("deny: a list of patterns (an empty list denies nothing)")
        pats = []
        for p in deny:
            if not isinstance(p, str) or not p.strip() or p.strip() == "/":
                raise ValueError(f"deny: each pattern must be a non-empty string, not {p!r}")
            pats.append(p.strip().lower())
        self.deny = tuple(pats)
        # -- caps: defaults overlaid with the caller's -----------------------------
        merged = dict(DEFAULT_CAPS)
        if caps is not None:
            if not isinstance(caps, dict):
                raise ValueError("caps: a dict of cap overrides")
            unknown = sorted(set(caps) - set(DEFAULT_CAPS))
            if unknown:
                raise ValueError(f"caps: unknown key(s) {', '.join(map(str, unknown))}; "
                                 f"known: {', '.join(sorted(DEFAULT_CAPS))}")
            for k, v in caps.items():
                if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                    raise ValueError(f"caps.{k}: a positive integer, not {v!r}")
                merged[k] = v
        self.caps = merged
        # -- the per-turn output budget, shared by threads using this Toolbox ------
        self._lock = threading.Lock()
        self._turn_used = 0
        # -- a fingerprint of everything besides the workspace a result depends on --
        self._fingerprint = _sha256(_canonical({"root": self._root_cmp, "deny": list(self.deny),
                                                "caps": self.caps}).encode("ascii"))
        # -- the tool definitions, built once so every schema() is byte-identical --
        self._schema = self._build_schema()

    # =======================================================================
    # Public interface
    # =======================================================================

    def schema(self) -> list:
        """OpenAI tool definitions in a fixed order (read, grep, glob, ls[, edit, write]).

        A deep copy of one list built at construction, so callers may not
        change what later calls return and json.dumps of the result is the
        same bytes every time.
        """
        return copy.deepcopy(self._schema)

    def names(self) -> list:
        """The tool names this Toolbox offers, in schema order."""
        return [t["function"]["name"] for t in self._schema]

    def call(self, name, args) -> str:
        """Run tool ``name`` with ``args`` (a dict or a JSON object string); never raises.

        The result is the text the model sees.  Refusals and failures start
        with "Error: ".  Successful read-tool results are charged against the
        per-turn output budget (begin_turn() resets it).
        """
        try:
            # -- which tool ------------------------------------------------------
            if not isinstance(name, str) or name not in TOOL_NAMES:
                return f"{ERROR_PREFIX}unknown tool {name!r}; available: {', '.join(self.names())}"
            if name in WRITE_TOOLS and self.read_only:
                return f"{ERROR_PREFIX}{name} is not available: this workspace is read-only here"
            # -- arguments, then the tool itself ---------------------------------
            a = self._parse_args(name, args)
            text = getattr(self, "_t_" + name)(a)
            # -- read output counts against the turn's budget --------------------
            if name in READ_TOOLS:
                text = self.charge(text)
            return text
        except _Refusal as e:
            return ERROR_PREFIX + str(e)
        except Exception as e:  # a tool must never take the agent down
            return f"{ERROR_PREFIX}{name} failed unexpectedly: {type(e).__name__}: {e}"

    def key(self, name, args) -> str:
        """The cache key of a call: tool, normalised arguments, rules and workspace state; never raises.

        Two calls get the same key exactly when they ask the same thing of
        the same workspace state, so a cached result for the key is the
        result the call would produce now.  The format is
        ``"<tool>:<sha256 hex>"``.
        """
        tool = name if isinstance(name, str) else repr(name)
        try:
            a = self._parse_args(tool, args)
            payload = {"tool": tool, "args": a, "dep": self._dependency(tool, a), "box": self._fingerprint}
        except _Refusal as e:
            # an invalid call still gets a stable key: its error text depends only on the arguments
            payload = {"tool": tool, "invalid": str(e), "raw": self._raw_form(args), "box": self._fingerprint}
        except Exception as e:
            payload = {"tool": tool, "failure": f"{type(e).__name__}: {e}", "raw": self._raw_form(args),
                       "box": self._fingerprint}
        return f"{tool}:{_sha256(_canonical(payload).encode('ascii'))}"

    def begin_turn(self) -> None:
        """Start a new turn: the per-turn output budget is full again."""
        with self._lock:
            self._turn_used = 0

    @property
    def turn_bytes(self) -> int:
        """Bytes of read-tool output charged in the current turn."""
        with self._lock:
            return self._turn_used

    def charge(self, text: str) -> str:
        """Charge ``text`` (a read-tool result) to the turn budget; returns it, or the refusal when over.

        Error results cost nothing.  The agent also charges results it takes
        from the tool cache, so a turn sees the same budget either way.
        """
        if not isinstance(text, str):
            return f"{ERROR_PREFIX}internal: a tool result must be text"
        if is_error(text):
            return text
        n = len(text.encode("utf-8"))
        cap = self.caps["turn_bytes"]
        with self._lock:
            if self._turn_used + n > cap:
                used = self._turn_used
            else:
                self._turn_used += n
                return text
        return (f"{ERROR_PREFIX}the per-turn read budget of {cap // 1024} KiB is used up ({used} bytes "
                f"returned so far, this result is {n} bytes); answer with what you have or ask for less")

    def context_pointer(self, args, loaded) -> str | None:
        """The one-line answer to a full ``read`` of a file already loaded in a context block; else None.

        ``args``: the read call's arguments (a dict or JSON object text, as
        the model sent them).  ``loaded``: {block path: sha256 hex} of the
        files whose full content sits in a ``<workspace_context>`` block of
        this turn or an earlier turn of the session (see
        agent.context_block_files()).

        The pointer is returned only when all of these hold; otherwise None,
        and the caller runs the real read:

          * the call is a whole-file read: neither ``offset`` nor ``limit`` is
            given (a partial read still returns the lines asked for)
          * the path passes the sandbox rules (resolution, deny list) and is a
            regular file under the scan cap
          * it resolves to the same file as one of the block paths
          * the file's sha256 on disk now equals the one in the block, so the
            copy in the block is the current content

        Never raises; the result is not charged to the turn budget (the
        caller charges it like any read result).
        """
        try:
            # -- only a whole-file read of a known file can be answered from the block ------
            if not isinstance(loaded, dict) or not loaded:
                return None
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except ValueError:
                    return None
            if not isinstance(args, dict):
                return None
            if args.get("offset") is not None or args.get("limit") is not None:
                return None
            a = self._parse_args("read", args)
            real = self._resolve(a["path"])
            if not os.path.isfile(real) or os.path.getsize(real) > self.caps["scan_bytes"]:
                return None
            # -- the block entry for the same file (compared by real path, case as the OS does) --
            target = os.path.normcase(real)
            block_path, block_sha = None, None
            for p, sha in loaded.items():
                if not isinstance(p, str) or not isinstance(sha, str):
                    continue
                try:
                    other = self._resolve(self._norm_path(p, "path"))
                except _Refusal:
                    continue
                if os.path.normcase(other) == target:
                    block_path, block_sha = p, sha.lower()
                    break
            if block_path is None:
                return None
            # -- the content on disk now must be the content in the block -----------------------
            with open(real, "rb") as f:
                now = _sha256(f.read())
            if now != block_sha:
                return None
            return (f"{block_path} is already loaded in <workspace_context> above (sha256 {now[:12]}, unchanged). "
                    f"Use that copy.")
        except _Refusal:
            return None
        except Exception:                               # never take the agent down; the real read runs instead
            return None

    # =======================================================================
    # Tool definitions
    # =======================================================================

    def _build_schema(self) -> list:
        """The OpenAI tool list, in TOOL_NAMES order, with stable key order inside every definition."""
        kib = self.caps["file_bytes"] // 1024

        def tool(name: str, description: str, properties: list, required: list) -> dict:
            # properties is a list of (name, type, description) so the order is fixed
            props = {}
            for pname, ptype, pdesc in properties:
                props[pname] = {"type": ptype, "description": pdesc}
            return {"type": "function",
                    "function": {"name": name, "description": description,
                                 "parameters": {"type": "object", "properties": props, "required": required}}}

        defs = [
            tool("read",
                 f"Read a text file of the workspace. Lines come back numbered from 1 as '<n><TAB><text>'. "
                 f"One call returns at most {kib} KiB of text; page through longer files with offset and limit.",
                 [("path", "string", "File path relative to the workspace root."),
                  ("offset", "integer", "First line to return, counting from 1. Default 1."),
                  ("limit", "integer", f"Most lines to return. Default {READ_LIMIT_DEFAULT}.")],
                 ["path"]),
            tool("grep",
                 f"Search file contents with a Python regular expression, line by line. Results are "
                 f"'path:line:text', sorted by path and line, at most {self.caps['grep_matches']} matches. "
                 f"Case-sensitive unless the pattern starts with (?i).",
                 [("pattern", "string", "Regular expression (Python re syntax)."),
                  ("path", "string", "File or directory to search, relative to the root. Default: the whole "
                                     "workspace."),
                  ("glob", "string", "Only search files matching this glob, e.g. '*.cpp' (matches the file name "
                                     "at any depth) or 'src/**/*.h' (matches the path).")],
                 ["pattern"]),
            tool("glob",
                 f"List workspace files whose path matches a glob, sorted, at most "
                 f"{self.caps['glob_results']}. '*' stays inside one directory, '**/' spans directories, "
                 f"'{{a,b}}' gives alternatives: '**/*.py' finds Python files at any depth.",
                 [("pattern", "string", "Glob pattern over paths relative to the workspace root.")],
                 ["pattern"]),
            tool("ls",
                 "List one directory, sorted by name: subdirectories end with '/', files show their size.",
                 [("path", "string", "Directory relative to the workspace root. Default: the root.")],
                 []),
            tool("edit",
                 "Replace one exact piece of text in an existing file. old_string must occur exactly once in "
                 "the file; copy it from a read, without the line numbers, and include enough surrounding lines "
                 "to make it unique.",
                 [("path", "string", "File path relative to the workspace root."),
                  ("old_string", "string", "The exact text to replace."),
                  ("new_string", "string", "The text to put in its place.")],
                 ["path", "old_string", "new_string"]),
            tool("write",
                 f"Create a file, or replace a file's whole content. Parent directories are created. At most "
                 f"{kib} KiB. Prefer edit for changes to an existing file.",
                 [("path", "string", "File path relative to the workspace root."),
                  ("content", "string", "The complete new content of the file.")],
                 ["path", "content"]),
        ]
        if self.read_only:
            defs = [d for d in defs if d["function"]["name"] in READ_TOOLS]
        return defs

    # =======================================================================
    # Arguments
    # =======================================================================

    @staticmethod
    def _raw_form(args) -> str:
        """A stable text form of arguments that failed to parse, for the cache key."""
        if isinstance(args, str):
            return args
        try:
            return _canonical(args)
        except (TypeError, ValueError):
            return repr(args)

    def _parse_args(self, name: str, args) -> dict:
        """Validate ``args`` for ``name`` and return them normalised, defaults filled in; _Refusal when bad."""
        if name not in _ARGS:
            raise _Refusal(f"unknown tool {name!r}")
        # -- a JSON string (as a model sends it) or a dict -----------------------
        if args is None:
            args = {}
        elif isinstance(args, str):
            text = args.strip()
            if not text:
                args = {}
            else:
                try:
                    args = json.loads(text)
                except ValueError as e:
                    raise _Refusal(f"{name}: arguments are not valid JSON ({e})") from None
        if not isinstance(args, dict):
            raise _Refusal(f"{name}: arguments must be a JSON object")
        allowed, required = _ARGS[name]
        unknown = sorted(str(k) for k in args if k not in allowed)
        if unknown:
            raise _Refusal(f"{name}: unknown argument(s) {', '.join(unknown)}; "
                           f"accepted: {', '.join(sorted(allowed))}")
        missing = sorted(k for k in required if args.get(k) is None)
        if missing:
            raise _Refusal(f"{name}: missing required argument(s) {', '.join(missing)}")

        # -- per tool -------------------------------------------------------------
        if name == "read":
            return {"path": self._norm_path(args["path"], "path"),
                    "offset": self._as_count(args.get("offset"), "offset", 1),
                    "limit": self._as_count(args.get("limit"), "limit", READ_LIMIT_DEFAULT)}
        if name == "grep":
            pattern = self._as_text(args["pattern"], "pattern", allow_empty=False)
            g = args.get("glob")
            g = "" if g is None else self._as_glob(g, "glob", allow_empty=True)
            p = args.get("path")
            return {"pattern": pattern, "path": "." if p is None or p == "" else self._norm_path(p, "path"),
                    "glob": g}
        if name == "glob":
            return {"pattern": self._as_glob(args["pattern"], "pattern", allow_empty=False)}
        if name == "ls":
            p = args.get("path")
            return {"path": "." if p is None or p == "" else self._norm_path(p, "path")}
        if name == "edit":
            old = self._as_text(args["old_string"], "old_string", allow_empty=False)
            new = self._as_text(args["new_string"], "new_string", allow_empty=True)
            if old == new:
                raise _Refusal("edit: old_string and new_string are identical; nothing to change")
            return {"path": self._norm_path(args["path"], "path"), "old_string": old, "new_string": new}
        # write
        return {"path": self._norm_path(args["path"], "path"),
                "content": self._as_text(args["content"], "content", allow_empty=True)}

    @staticmethod
    def _as_text(v, what: str, allow_empty: bool) -> str:
        """A string argument; NUL characters are refused."""
        if not isinstance(v, str):
            raise _Refusal(f"{what} must be a string")
        if not allow_empty and not v:
            raise _Refusal(f"{what} must not be empty")
        if "\x00" in v:
            raise _Refusal(f"{what} must not contain NUL characters")
        return v

    @staticmethod
    def _as_count(v, what: str, default: int) -> int:
        """A positive whole number argument (ints, integral floats and digit strings are accepted)."""
        if v is None:
            return default
        if isinstance(v, bool):
            raise _Refusal(f"{what} must be a positive integer, not {v!r}")
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        elif isinstance(v, str) and v.strip().isdigit():
            v = int(v.strip())
        if not isinstance(v, int) or v < 1:
            raise _Refusal(f"{what} must be a positive integer, not {v!r}")
        return v

    def _as_glob(self, v, what: str, allow_empty: bool) -> str:
        """A glob argument: relative, forward slashes, no '..' component, compiles to a regex."""
        g = self._as_text(v, what, allow_empty)
        g = g.strip().replace("\\", "/")
        if not g:
            return ""
        if g.startswith("/") or re.match(r"^[A-Za-z]:", g):
            raise _Refusal(f"{what}: patterns are relative to the workspace root, not {v!r}")
        while g.startswith("./"):
            g = g[2:]
        if ".." in g.split("/"):
            raise _Refusal(f"{what}: '..' is not allowed in a pattern")
        try:
            glob_regex(g)
        except re.error as e:
            raise _Refusal(f"{what}: not a usable glob ({e})") from None
        return g

    def _norm_path(self, v, what: str) -> str:
        """The lexical, root-relative POSIX form of a path argument ('.' for the root); _Refusal on escape."""
        p = self._as_text(v, what, allow_empty=False).strip()
        if not p:
            raise _Refusal(f"{what} must not be empty")
        q = p.replace("\\", "/")
        drive = re.match(r"^[A-Za-z]:", q) is not None
        # -- an absolute path is accepted only when it is under the root -------------
        if q.startswith("/") or drive or os.path.isabs(q):
            joined = os.path.normpath(q)
            usable = (os.name == "nt" or not drive) and self._same_drive(joined)
            rel = os.path.relpath(joined, self.root) if usable else None
            if rel is None or rel == os.pardir or rel.startswith(os.pardir + os.sep) or os.path.isabs(rel):
                raise _Refusal(f"{p}: outside the workspace (paths are relative to the workspace root)")
            p = rel
        # -- normalise lexically and refuse anything climbing above the root ---------
        norm = posixpath.normpath(p.replace("\\", "/"))
        if norm == ".." or norm.startswith("../"):
            raise _Refusal(f"{p}: outside the workspace (paths may not climb above the root)")
        return norm

    def _same_drive(self, path: str) -> bool:
        """True when ``path`` and the root share a drive (relpath fails across drives on Windows)."""
        return os.path.splitdrive(os.path.normcase(path))[0] == os.path.splitdrive(self._root_cmp)[0]

    # =======================================================================
    # Path policy
    # =======================================================================

    def _denied(self, rel: str) -> str | None:
        """The deny pattern ``rel`` (root-relative POSIX) falls under, or None."""
        if rel in ("", "."):
            return None
        parts = [c.lower() for c in rel.split("/") if c and c != "."]
        for pat in self.deny:
            if pat.endswith("/"):
                # a directory name anywhere in the path
                d = pat.rstrip("/")
                if any(fnmatch.fnmatchcase(c, d) for c in parts):
                    return pat
            elif any(fnmatch.fnmatchcase(c, pat) for c in parts):
                return pat
        return None

    def _inside(self, real: str) -> bool:
        """True when the absolute real path ``real`` is the root or under it."""
        r = os.path.normcase(real)
        if r == self._root_cmp:
            return True
        prefix = self._root_cmp if self._root_cmp.endswith(os.sep) else self._root_cmp + os.sep
        return r.startswith(prefix)

    def _rel_of(self, real: str) -> str:
        """Root-relative POSIX form of a real path known to be inside the root."""
        rel = os.path.relpath(real, self.root)
        return "." if rel == "." else rel.replace(os.sep, "/")

    def _resolve(self, rel: str) -> str:
        """The real absolute path of root-relative ``rel``, after the escape and deny checks; _Refusal otherwise."""
        pat = self._denied(rel)
        if pat:
            raise _Refusal(f"{rel}: access denied by the workspace policy (matches {pat})")
        joined = self.root if rel == "." else os.path.join(self.root, *rel.split("/"))
        real = os.path.realpath(joined)
        if not self._inside(real):
            raise _Refusal(f"{rel}: resolves outside the workspace through a link; refused")
        pat = self._denied(self._rel_of(real))
        if pat:
            raise _Refusal(f"{rel}: resolves to a path denied by the workspace policy (matches {pat})")
        return real

    def _entry_ok(self, rel: str, path: str, is_link: bool, is_dir: bool) -> str | None:
        """For a directory entry: its real path when it may be shown, else None (denied, or a link out)."""
        if self._denied(rel):
            return None
        # links, and every directory (a Windows junction is not reported as a link), are resolved and checked
        if not (is_link or is_dir):
            return path
        real = os.path.realpath(path)
        if not self._inside(real) or self._denied(self._rel_of(real)):
            return None
        return real

    def _dir_entries(self, real_dir: str, rel_dir: str) -> list:
        """The visible entries of one directory as (name, rel, real, is_dir, stat), sorted by name."""
        out = []
        try:
            with os.scandir(real_dir) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError as e:
            raise _Refusal(f"{rel_dir}: cannot list ({type(e).__name__}: {e.strerror or e})") from None
        for e in entries:
            rel = e.name if rel_dir == "." else f"{rel_dir}/{e.name}"
            try:
                is_link = e.is_symlink()
                is_dir = e.is_dir()                     # follows links
                if not is_dir and not e.is_file():
                    continue                            # sockets, devices, dangling links
                real = self._entry_ok(rel, e.path, is_link, is_dir)
                if real is None:
                    continue
                st = os.stat(real)
            except OSError:
                continue                                # vanished or unreadable: not shown
            out.append((e.name, rel, real, is_dir, st))
        return out

    def _files_under(self, real_dir: str, rel_dir: str) -> list:
        """Every visible file under a directory as (rel, real, stat), sorted by rel; links are not escaped."""
        files = []
        seen = {os.path.normcase(real_dir)}            # a link loop is walked once
        stack = [(real_dir, rel_dir)]
        while stack:
            cur_real, cur_rel = stack.pop()
            try:
                entries = self._dir_entries(cur_real, cur_rel)
            except _Refusal:
                continue                                # an unreadable subdirectory is skipped
            for _name, rel, real, is_dir, st in entries:
                if is_dir:
                    key = os.path.normcase(real)
                    if key not in seen:
                        seen.add(key)
                        stack.append((real, rel))
                else:
                    files.append((rel, real, st))
        files.sort(key=lambda f: f[0])
        return files

    @staticmethod
    def _listing_hash(rows) -> str:
        """Hash of a sorted listing of (rel, mtime_ns, size[, kind]) rows."""
        h = hashlib.sha256()
        for row in rows:
            h.update(("\x00".join(str(x) for x in row) + "\n").encode("utf-8", errors="surrogatepass"))
        return h.hexdigest()

    def _dependency(self, name: str, a: dict) -> str:
        """What a call's result depends on, as a string: content hash or scope listing hash."""
        if name in ("read", "edit", "write"):
            try:
                real = self._resolve(a["path"])
            except _Refusal as e:
                return "refused:" + str(e)
            if os.path.isdir(real):
                return "dir"
            if not os.path.isfile(real):
                return "missing"
            st = os.stat(real)
            if st.st_size > self.caps["scan_bytes"]:
                return f"big:{st.st_size}:{st.st_mtime_ns}"
            with open(real, "rb") as f:
                return "file:" + _sha256(f.read())
        if name == "grep":
            try:
                real = self._resolve(a["path"])
            except _Refusal as e:
                return "refused:" + str(e)
            if os.path.isfile(real):
                st = os.stat(real)
                return "scope:" + self._listing_hash([(a["path"], st.st_mtime_ns, st.st_size)])
            if not os.path.isdir(real):
                return "missing"
            files = self._files_under(real, a["path"])
            return "scope:" + self._listing_hash((rel, st.st_mtime_ns, st.st_size) for rel, _r, st in files)
        if name == "glob":
            files = self._files_under(self.root, ".")
            return "scope:" + self._listing_hash((rel, st.st_mtime_ns, st.st_size) for rel, _r, st in files)
        # ls: the directory's own entries
        try:
            real = self._resolve(a["path"])
        except _Refusal as e:
            return "refused:" + str(e)
        if not os.path.isdir(real):
            return "file" if os.path.isfile(real) else "missing"
        # a subdirectory shows only its name, so its own mtime and size do not enter the key
        rows = [(rel, "d") if is_dir else (rel, st.st_mtime_ns, st.st_size, "f")
                for _n, rel, _r, is_dir, st in self._dir_entries(real, a["path"])]
        return "scope:" + self._listing_hash(rows)

    # =======================================================================
    # File helpers
    # =======================================================================

    def _load_text(self, real: str, rel: str, strict: bool) -> tuple:
        """(bytes, text) of a regular file under the scan cap; _Refusal for directories, binaries, oversize.

        ``strict`` refuses text that is not valid UTF-8 (needed before an
        edit rewrites the file); otherwise bad bytes decode as U+FFFD.
        """
        if os.path.isdir(real):
            raise _Refusal(f"{rel}: is a directory; use ls")
        if not os.path.isfile(real):
            raise _Refusal(f"{rel}: no such file")
        size = os.path.getsize(real)
        if size > self.caps["scan_bytes"]:
            raise _Refusal(f"{rel}: {size} bytes is over the {self.caps['scan_bytes'] // (1024 * 1024)} MiB "
                           f"limit for opening a file")
        with open(real, "rb") as f:
            data = f.read()
        if b"\x00" in data[:_BINARY_SNIFF]:
            raise _Refusal(f"{rel}: binary file; not shown")
        try:
            text = data.decode("utf-8", errors="strict" if strict else "replace")
        except UnicodeDecodeError:
            raise _Refusal(f"{rel}: not UTF-8 text; refusing to rewrite it") from None
        if text.startswith("\ufeff"):
            text = text[1:]                             # a byte-order mark is not part of line 1
        return data, text

    @staticmethod
    def _lines(text: str) -> list:
        """Lines of ``text`` without terminators (a final newline does not start an extra empty line)."""
        if not text:
            return []
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        return [ln[:-1] if ln.endswith("\r") else ln for ln in lines]

    # =======================================================================
    # The tools
    # =======================================================================

    def _t_read(self, a: dict) -> str:
        """read: numbered lines offset..offset+limit-1, cut at the per-call byte cap."""
        rel = a["path"]
        real = self._resolve(rel)
        _data, text = self._load_text(real, rel, strict=False)
        lines = self._lines(text)
        total = len(lines)
        if total == 0:
            return f"({rel} is empty)"
        start = a["offset"]
        if start > total:
            raise _Refusal(f"{rel}: offset {start} is past the end of the file ({total} lines)")
        stop = min(total, start + a["limit"] - 1)
        cap, line_cap = self.caps["file_bytes"], self.caps["line_chars"]
        out, used, last = [], 0, start - 1
        # -- numbered lines until the range ends or the byte cap is reached -----------
        for n in range(start, stop + 1):
            line = lines[n - 1]
            if len(line) > line_cap:
                line = line[:line_cap] + f" [line cut at {line_cap} characters]"
            row = f"{n:>6}\t{line}"
            size = len(row.encode("utf-8")) + 1
            if out and used + size > cap:
                break
            out.append(row)
            used += size
            last = n
        # -- say what was left out, so the model can page on ---------------------------
        if last < total:
            why = f"the {cap // 1024} KiB per-call cap" if last < stop else "the line limit"
            out.append(f"[showing lines {start}-{last} of {total}; stopped at {why}; "
                       f"continue with offset={last + 1}]")
        return "\n".join(out)

    def _t_grep(self, a: dict) -> str:
        """grep: matching lines as path:line:text over the scope, sorted, capped."""
        try:
            rx = re.compile(a["pattern"])
        except re.error as e:
            raise _Refusal(f"grep: invalid regular expression ({e})") from None
        rel_scope = a["path"]
        real = self._resolve(rel_scope)
        # -- the files to search -----------------------------------------------------
        if os.path.isfile(real):
            files = [(rel_scope, real, os.stat(real))]
        elif os.path.isdir(real):
            files = self._files_under(real, rel_scope)
        else:
            raise _Refusal(f"{rel_scope}: no such file or directory")
        if a["glob"]:
            g = glob_regex(a["glob"])
            by_path = "/" in a["glob"]
            files = [f for f in files if g.match(f[0] if by_path else f[0].rsplit("/", 1)[-1])]
        # -- search line by line in path order ------------------------------------------
        cap, out_cap, line_cap = self.caps["grep_matches"], self.caps["file_bytes"], self.caps["grep_line_chars"]
        spec_line_cap = line_cap * SPEC_GREP_LINE_FACTOR
        out, used, stopped = [], 0, None
        for rel, freal, st in files:
            if st.st_size > self.caps["scan_bytes"]:
                continue
            try:
                with open(freal, "rb") as f:
                    data = f.read()
            except OSError:
                continue
            if b"\x00" in data[:_BINARY_SNIFF]:
                continue
            text = data.decode("utf-8", errors="replace")
            for n, line in enumerate(self._lines(text), 1):
                # -- speculative: never run the regex over an over-long line (see SPEC_GREP_LINE_FACTOR) --
                if self.speculative and len(line) > spec_line_cap:
                    raise _Refusal(f"grep: {rel}:{n} is longer than {spec_line_cap} characters; a speculative "
                                   f"grep does not search it")
                if not rx.search(line):
                    continue
                shown = line if len(line) <= line_cap else line[:line_cap] + " [cut]"
                row = f"{rel}:{n}:{shown}"
                size = len(row.encode("utf-8")) + 1
                if len(out) >= cap:
                    stopped = f"the {cap}-match cap"
                elif used + size > out_cap:
                    stopped = f"the {out_cap // 1024} KiB output cap"
                if stopped:
                    break
                out.append(row)
                used += size
            if stopped:
                break
        if not out:
            return "No matches."
        if stopped:
            out.append(f"[stopped at {stopped}; narrow the pattern, path or glob to see the rest]")
        return "\n".join(out)

    def _t_glob(self, a: dict) -> str:
        """glob: sorted workspace file paths matching the pattern, capped."""
        rx = glob_regex(a["pattern"])
        hits = [rel for rel, _real, _st in self._files_under(self.root, ".") if rx.match(rel)]
        if not hits:
            return "No files match."
        cap = self.caps["glob_results"]
        if len(hits) > cap:
            return "\n".join(hits[:cap] + [f"[{len(hits) - cap} more not shown; narrow the pattern]"])
        return "\n".join(hits)

    def _t_ls(self, a: dict) -> str:
        """ls: one directory's visible entries, sorted, directories marked with a trailing slash."""
        rel = a["path"]
        real = self._resolve(rel)
        if os.path.isfile(real):
            raise _Refusal(f"{rel}: is a file, not a directory; use read")
        if not os.path.isdir(real):
            raise _Refusal(f"{rel}: no such directory")
        entries = self._dir_entries(real, rel)
        if not entries:
            return f"({rel} is empty)" if rel != "." else "(the workspace is empty)"
        cap = self.caps["ls_entries"]
        rows = [f"{name}/" if is_dir else f"{name}  ({st.st_size} bytes)"
                for name, _rel, _real, is_dir, st in entries[:cap]]
        if len(entries) > cap:
            rows.append(f"[{len(entries) - cap} more entries not shown]")
        return "\n".join(rows)

    def _t_edit(self, a: dict) -> str:
        """edit: replace the one occurrence of old_string; CRLF files are matched and kept as CRLF."""
        rel = a["path"]
        real = self._resolve(rel)
        if not os.path.exists(real):
            raise _Refusal(f"{rel}: no such file; use write to create it")
        data, text = self._load_text(real, rel, strict=True)
        bom = data.startswith(b"\xef\xbb\xbf")
        old, new = a["old_string"], a["new_string"]
        # -- a file written with CRLF throughout is edited in LF form (as read shows it) --
        crlf = "\r\n" in text and text.count("\r\n") == text.count("\n")
        if crlf:
            text = text.replace("\r\n", "\n")
            old, new = old.replace("\r\n", "\n"), new.replace("\r\n", "\n")
        count = text.count(old)
        if count == 0:
            raise _Refusal(f"{rel}: old_string was not found; read the file and copy the text exactly "
                           f"(without line numbers)")
        if count > 1:
            raise _Refusal(f"{rel}: old_string occurs {count} times; include more surrounding lines so it "
                           f"matches exactly once")
        at = text.index(old)
        updated = text[:at] + new + text[at + len(old):]
        if crlf:
            updated = updated.replace("\n", "\r\n")
        payload = (b"\xef\xbb\xbf" if bom else b"") + updated.encode("utf-8")
        if len(payload) > max(self.caps["scan_bytes"], len(data)):
            raise _Refusal(f"{rel}: the edited file would exceed the size limit")
        with open(real, "wb") as f:
            f.write(payload)
        # -- report where the change landed --------------------------------------------
        line = text.count("\n", 0, at) + 1
        removed = old.count("\n") + 1
        added = new.count("\n") + 1 if new else 0
        return f"Edited {rel}: replaced {removed} line(s) at line {line} with {added} line(s)."

    def _t_write(self, a: dict) -> str:
        """write: create or overwrite a file with the given content (UTF-8, newlines kept as sent)."""
        rel = a["path"]
        if rel == ".":
            raise _Refusal("write: the path must name a file")
        payload = a["content"].encode("utf-8")
        cap = self.caps["file_bytes"]
        if len(payload) > cap:
            raise _Refusal(f"{rel}: content is {len(payload)} bytes, over the {cap // 1024} KiB write cap")
        real = self._resolve(rel)
        if os.path.isdir(real):
            raise _Refusal(f"{rel}: is a directory")
        existed = os.path.isfile(real)
        parent = os.path.dirname(real)
        if not os.path.isdir(parent):
            os.makedirs(parent, exist_ok=True)
            # the new directories are under a resolved, checked prefix; re-check the final location anyway
            if not self._inside(os.path.realpath(parent)):
                raise _Refusal(f"{rel}: resolves outside the workspace; refused")
        with open(real, "wb") as f:
            f.write(payload)
        return f"{'Overwrote' if existed else 'Created'} {rel} ({len(payload)} bytes)."
