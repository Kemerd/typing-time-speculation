"""The speculation layer (specbench.speculate) with fake clients and a fake agent: no server, no GPU.

What is pinned down here:

  * latest wins: a draft replaced before the worker took it is never processed,
    and a job whose draft went stale skips its GPU steps
  * on_enter cancels the in-flight request and waits for the worker
  * the context block is append-only, rebuilt from a changed file onward, and
    the block on_enter returns is exactly the block of the last ahead read
  * confidence thresholds and the two-update stability rule
  * deny-listed and escaping paths are never read by any feature
  * tool-cache hit accounting through the real Agent, precision and recall
  * every feature is fully inert when switched off (no request issued)

One optional class at the end runs the real ChatClient paths against the
engine tree's mock server (skipped when the tree or the port is missing).
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path

from specbench import WORK_DIR, results
from specbench import speculate as sp
from specbench.agent import Agent
from specbench.speculate import (SpecConfig, Speculation, SpecToolCache, file_precision_recall, is_denied,
                                 normalize_rel, parse_prediction, workspace_file)
from specbench.tools import Toolbox

TMP_BASE = WORK_DIR / "test-tmp"

# The workspace every test gets a fresh copy of.  Secrets sit beside real files
# so a leak shows up as their marker text in a request or a block.
SECRET_MARK = "hunter2-secret-marker"
FILES = {
    "CMakeLists.txt": "cmake_minimum_required(VERSION 3.20)\nproject(demo CXX)\nadd_subdirectory(src)\n",
    "src/CMakeLists.txt": "add_library(demo a.cpp b.cpp c.cpp)\n",
    "src/a.cpp": "#include \"x.hpp\"\nint alpha() { return 1; }\nint main() { return alpha(); }\n",
    "src/b.cpp": "#include \"x.hpp\"\nint beta() { return 2; }\n",
    "src/c.cpp": "#include \"x.hpp\"\nint gamma_fn() { return 3; }\n",
    "include/x.hpp": "#pragma once\nint alpha();\nint beta();\nint gamma_fn();\n",
    "docs/notes.md": "# Notes\nThe alpha function returns one.\n",
    ".env": f"TOKEN={SECRET_MARK}\n",
    "config/secrets.txt": f"password={SECRET_MARK}\n",
    "keys/id_rsa": f"PRIVATE {SECRET_MARK}\n",
    "certs/server.pem": f"PEM {SECRET_MARK}\n",
    "aws/credentials.ini": f"key={SECRET_MARK}\n",
}
OUTSIDE_TEXT = f"outside the workspace {SECRET_MARK}\n"


def make_workspace(parent: Path) -> Path:
    """A fresh workspace under ``parent`` plus a file next to it (outside the root)."""
    root = parent / "ws"
    for rel, text in FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8", newline="\n")
    (parent / "outside.txt").write_text(OUTSIDE_TEXT, encoding="utf-8", newline="\n")
    return root


def prediction(files=(), greps=(), searches=(), request="", complete=0.5) -> str:
    """The JSON text a speculator reply carries."""
    return json.dumps({"likely_request": request, "intent": "question", "complete": complete,
                       "files": [{"path": p, "confidence": c} for p, c in files],
                       "greps": [{"pattern": p, "glob": g, "confidence": c} for p, g, c in greps],
                       "searches": [{"query": q, "confidence": c} for q, c in searches]})


# ===========================================================================
# Fakes
# ===========================================================================

class Hub:
    """Every fake client's shared log, scripted replies and gates.

    ``calls`` holds (kind, session_id, payload) for every request in order;
    kinds are "chat", "raw", "ahead" and "announce" (the expert index's
    /v1/project/open).  ``gates[n]`` (an Event) holds the n-th request
    (counting from 1 across kinds) until it is set or the request's cancel
    event is set; ``started[n]`` is set when request n begins.  ``projects``
    holds (kind, project) for every chat, ahead and announce request: the
    client's ``project`` attribute when it went out (None: it named none).
    """

    def __init__(self, spec_replies=None, ahead_reply=None, announce_reply=None):
        self.lock = threading.Lock()
        self.calls: list = []
        self.spec_replies = list(spec_replies or [prediction()])
        self.spec_index = 0
        self.ahead_reply = ahead_reply or {"object": "ahead.prefill", "status": "done", "prompt_tokens": 100,
                                           "reused_tokens": 40, "read_tokens": 60, "ms": 5.0}
        self.announce_reply = announce_reply or {"object": "project", "root": "ws", "indexed_files": 0,
                                                 "status": "no_index"}
        self.projects: list = []
        self.gates: dict = {}
        self.started: dict = {}
        self.cancelled: list = []
        self.superseded: list = []
        self.factory_ids: list = []

    def factory(self, session_id):
        """The client_factory handed to Speculation."""
        with self.lock:
            self.factory_ids.append(session_id)
        return FakeClient(self, session_id)

    def started_event(self, n: int) -> threading.Event:
        """The event set when request ``n`` begins."""
        with self.lock:
            return self.started.setdefault(n, threading.Event())

    def _enter(self, kind: str, sid, payload, cancel, abort=None):
        """Log a request, then wait at its gate (the fake's "still reading the prompt").

        Returns "cancelled" when ``cancel`` was set while waiting, "superseded"
        when ``abort()`` answered True while waiting (the real stream drops a
        request that has not decoded yet the same way), else None.
        """
        with self.lock:
            self.calls.append((kind, sid, payload))
            n = len(self.calls)
            gate = self.gates.get(n)
            ev = self.started.setdefault(n, threading.Event())
        ev.set()
        if gate is None:
            return "cancelled" if cancel is not None and cancel.is_set() else None
        while not gate.is_set():
            if cancel is not None and cancel.is_set():
                with self.lock:
                    self.cancelled.append((kind, n))
                return "cancelled"
            if abort is not None and abort():
                with self.lock:
                    self.superseded.append((kind, n))
                return "superseded"
            time.sleep(0.002)
        return None

    def kinds(self) -> list:
        """The kinds of all requests so far, in order."""
        with self.lock:
            return [c[0] for c in self.calls]

    def of(self, kind: str) -> list:
        """(session_id, payload) of every request of one kind."""
        with self.lock:
            return [(c[1], c[2]) for c in self.calls if c[0] == kind]


class FakeClient:
    """A client with the ChatClient methods the speculation layer uses, plus ``cancel=``."""

    def __init__(self, hub: Hub, session_id):
        self.hub = hub
        self.session_id = session_id
        self.project = None

    def _project(self, kind: str) -> None:
        with self.hub.lock:
            self.hub.projects.append((kind, self.project))

    def chat(self, messages, tools=None, max_tokens=512, cancel=None, abort=None, **params):
        self._project("chat")
        gone = self.hub._enter("chat", self.session_id, {"messages": messages, "tools": tools,
                                                         "max_tokens": max_tokens, "params": params}, cancel, abort)
        if gone == "cancelled":
            return types.SimpleNamespace(content="", error=sp.CANCELLED_ERROR)
        if gone == "superseded":
            return types.SimpleNamespace(content="", error=sp.SUPERSEDED_ERROR)
        with self.hub.lock:
            replies = self.hub.spec_replies
            text = replies[min(self.hub.spec_index, len(replies) - 1)]
            self.hub.spec_index += 1
        # A scripted reply is its text, or (text, tool calls) for a reply that calls tools (a rehearsal's).
        text, calls = text if isinstance(text, tuple) else (text, [])
        # The usage a real stream reports: the run reused what the ahead read left (the fake's 100).
        usage = {"prompt_tokens": 140, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 100}}
        return types.SimpleNamespace(content=text, error=None, usage=usage, tool_calls=list(calls), t_send=0.0,
                                     t_first=0.01, finish_reason="tool_calls" if calls else "stop")

    def raw_complete(self, prompt, max_tokens, cancel=None):
        if self.hub._enter("raw", self.session_id, {"prompt": prompt, "max_tokens": max_tokens}, cancel):
            return types.SimpleNamespace(content="", error=sp.CANCELLED_ERROR)
        return types.SimpleNamespace(content="x", error=None)

    def ahead_prefill(self, messages, tools=None, cancel=None, **params):
        self._project("ahead")
        if self.hub._enter("ahead", self.session_id, {"messages": messages, "tools": tools, "params": params},
                           cancel):
            return {"status": "cancelled", "client_closed": True}
        return dict(self.hub.ahead_reply)

    def project_open(self, path, cancel=None):
        self._project("announce")
        if self.hub._enter("announce", self.session_id, {"path": path}, cancel):
            return {"status": "cancelled", "client_closed": True, "sent": True}
        return dict(self.hub.announce_reply)


class FakeAgent:
    """The agent surface the layer uses: client.session_id, tools, request_params(), build_messages()."""

    def __init__(self, session_id="main"):
        self.client = types.SimpleNamespace(session_id=session_id)
        self.tools = [{"type": "function", "function": {"name": "read", "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
        self.tool_cache = None
        self.built: list = []

    def request_params(self) -> dict:
        return {"max_tokens": 64, "temperature": 0, "seed": 1}

    def build_messages(self, history, user_text, context_block=""):
        self.built.append((list(history), user_text, context_block))
        content = (f"<workspace_context>\n{context_block}</workspace_context>\n\n" if context_block else "") \
            + user_text
        return [{"role": "system", "content": "sys"}] + list(history) + [{"role": "user", "content": content}]


class SpyToolbox:
    """A real read-only Toolbox that records every call() it runs."""

    def __init__(self, root: Path):
        self.inner = Toolbox(str(root), read_only=True)
        self.calls: list = []

    def schema(self):
        return self.inner.schema()

    def key(self, name, args):
        return self.inner.key(name, args)

    def call(self, name, args):
        self.calls.append((name, dict(args)))
        return self.inner.call(name, args)

    def begin_turn(self):
        self.inner.begin_turn()


class FakeChat:
    """A scripted chat client for the real Agent: each reply is (content, tool_calls)."""

    def __init__(self, replies, session_id="main"):
        self.replies = list(replies)
        self.session_id = session_id
        self.sent: list = []

    def chat(self, messages, tools=None, max_tokens=512, **params):
        self.sent.append(list(messages))                       # the agent keeps appending to its list
        content, calls = self.replies[min(len(self.sent) - 1, len(self.replies) - 1)]
        now = time.perf_counter()
        return types.SimpleNamespace(content=content, tool_calls=calls, error=None, t_first=now, t_end=now)


def read_call(path: str, cid: str) -> dict:
    """A streamed read tool call as the client reports it."""
    return {"id": cid, "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": path})}}


# ===========================================================================
# Base class: a fresh workspace per test
# ===========================================================================

class SpecTestBase(unittest.TestCase):
    """A fresh workspace under work/test-tmp for each test, removed afterwards."""

    def setUp(self):
        TMP_BASE.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="speculate-", dir=TMP_BASE))
        self.root = make_workspace(self.tmp)
        self.specs: list = []

    def tearDown(self):
        for s in self.specs:
            s.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make(self, cfg: SpecConfig, hub: Hub, agent=None, **kw) -> Speculation:
        """A Speculation over the test workspace (closed in tearDown)."""
        spec = Speculation(cfg, hub.factory, agent or FakeAgent(), str(self.root), **kw)
        self.specs.append(spec)
        return spec

    def drive(self, spec: Speculation, drafts, history=None) -> None:
        """Feed drafts one at a time, letting the worker finish each (deterministic order)."""
        for d in drafts:
            spec.on_draft(list(history or []), d)
            self.assertTrue(spec.wait_idle(10), "worker did not go idle")


# ===========================================================================
# Pure functions
# ===========================================================================

class PathRuleTests(SpecTestBase):

    def test_deny_list(self):
        for p in (".env", ".env.local", "a/.env", "x.pem", "k/server.KEY", "id_rsa", "keys/id_ed25519",
                  "my_secret.txt", "AWS_Credentials.json", ".ssh/config", "a/.aws/x", ".gnupg/k", ".git/HEAD",
                  "sub/.git/config"):
            self.assertTrue(is_denied(p), p)
        for p in ("src/a.cpp", "docs/keyboard.md", "environment.md", "README.md"):
            self.assertFalse(is_denied(p), p)

    def test_normalize(self):
        self.assertEqual(normalize_rel("./src\\a.cpp"), "src/a.cpp")
        self.assertEqual(normalize_rel("src//a.cpp"), "src/a.cpp")
        for bad in ("", "/etc/passwd", "C:/Windows/win.ini", "../x", "src/../../x", "a\x00b", None, 5):
            self.assertIsNone(normalize_rel(bad), bad)

    def test_workspace_file_confinement(self):
        self.assertEqual(workspace_file(self.root, "src/a.cpp")[0], "src/a.cpp")
        for bad in ("../outside.txt", str(self.tmp / "outside.txt"), ".env", "keys/id_rsa", "src/missing.cpp",
                    "src"):
            self.assertIsNone(workspace_file(self.root, bad), bad)

    def test_symlink_escape(self):
        link = self.root / "src" / "link.txt"
        try:
            os.symlink(self.tmp / "outside.txt", link)
        except (OSError, NotImplementedError):
            self.skipTest("this account cannot create symlinks")
        self.assertIsNone(workspace_file(self.root, "src/link.txt"))
        # a harmless-looking link to a denied file inside the root is refused too
        link2 = self.root / "src" / "env-link.txt"
        os.symlink(self.root / ".env", link2)
        self.assertIsNone(workspace_file(self.root, "src/env-link.txt"))


class ParsePredictionTests(SpecTestBase):

    def test_good_reply_with_noise(self):
        text = "```json\n" + prediction(files=[("src/b.cpp", 0.4), ("./src/a.cpp", 0.9), ("src/a.cpp", 0.7)],
                                         greps=[("alpha", "*.cpp", 0.6)], searches=[("cmake  presets", 0.8)]) + "\n```"
        p = parse_prediction(text, self.root)
        self.assertEqual([f["path"] for f in p["files"]], ["src/a.cpp", "src/b.cpp"])
        self.assertEqual(p["files"][0]["confidence"], 0.9)            # duplicate kept at its best confidence
        self.assertEqual(p["greps"], [{"pattern": "alpha", "glob": "*.cpp", "confidence": 0.6}])
        self.assertEqual(p["searches"], [{"query": "cmake presets", "confidence": 0.8}])

    def test_malformed(self):
        for text in ("", "not json", "[1, 2]", "{broken", None, 7):
            self.assertIsNone(parse_prediction(text, self.root), text)

    def test_bad_items_dropped_and_clamped(self):
        obj = {"likely_request": 5, "complete": 3.0,
               "files": [{"path": "src/a.cpp", "confidence": 1.7}, {"path": "src/b.cpp", "confidence": "high"},
                         {"path": "../outside.txt", "confidence": 0.9}, "junk", {"confidence": 0.5}],
               "greps": [{"pattern": "(", "glob": "", "confidence": 0.9},
                         {"pattern": "beta", "glob": "../*", "confidence": 0.9},
                         {"pattern": "beta", "glob": "", "confidence": -2}],
               "searches": [{"query": "  ", "confidence": 0.9}]}
        p = parse_prediction(json.dumps(obj), self.root)
        self.assertEqual(p["files"], [{"path": "src/a.cpp", "confidence": 1.0}])
        self.assertEqual(p["greps"], [{"pattern": "beta", "glob": "", "confidence": 0.0}])
        self.assertEqual(p["searches"], [])
        self.assertEqual(p["complete"], 1.0)
        self.assertEqual(p["likely_request"], "")
        self.assertEqual(p["dropped"], 7)


class PrecisionRecallTests(unittest.TestCase):

    def test_arithmetic(self):
        r = file_precision_recall(["a", "b", "c"], ["b", "c", "d", "e"])
        self.assertEqual((r["true_positives"], r["predicted"], r["actual"]), (2, 3, 4))
        self.assertAlmostEqual(r["precision"], 2 / 3)
        self.assertAlmostEqual(r["recall"], 0.5)

    def test_edges(self):
        r = file_precision_recall([], ["a"])
        self.assertIsNone(r["precision"])
        self.assertEqual(r["recall"], 0.0)
        r = file_precision_recall(["a"], [])
        self.assertEqual(r["precision"], 0.0)
        self.assertIsNone(r["recall"])
        # canonical paths compare equal; duplicates and junk are ignored
        r = file_precision_recall(["./src/a.cpp", "src\\a.cpp", None, "../x"], ["src/a.cpp"])
        self.assertEqual((r["precision"], r["recall"], r["predicted"]), (1.0, 1.0, 1))


class SpecConfigTests(unittest.TestCase):

    def test_defaults_off_and_named(self):
        cfg = SpecConfig()
        self.assertFalse(any((cfg.ahead, cfg.speculator, cfg.tool_cache, cfg.context, cfg.warmup, cfg.web,
                              cfg.expert_index)))
        full = SpecConfig.named("FULL")
        self.assertTrue(all((full.ahead, full.speculator, full.tool_cache, full.context, full.warmup)))
        self.assertFalse(full.web or full.expert_index)
        self.assertEqual(SpecConfig.named("S23").speculator, True)
        # the two index configs are read-ahead plus the index, and differ only in how a cell's index starts
        for name in ("S16", "S16I"):
            c = SpecConfig.named(name)
            self.assertEqual((c.ahead, c.expert_index, c.speculator, c.warmup), (True, True, False, False))
        # the per-file index configs: the same client side as S16, and S123's with the index
        c = SpecConfig.named("S16F")
        self.assertEqual((c.ahead, c.expert_index, c.speculator, c.tool_cache), (True, True, False, False))
        c = SpecConfig.named("S123F")
        self.assertEqual((c.ahead, c.expert_index, c.speculator, c.tool_cache, c.warmup), (True, True, True, True, False))
        # the lookup by kind of work is a server switch: the client side is that of the per-file configs
        self.assertEqual(SpecConfig.named("S16K"), SpecConfig.named("S16F"))
        self.assertEqual(SpecConfig.named("S123K"), SpecConfig.named("S123F"))
        with self.assertRaises(ValueError):
            SpecConfig(expert_index=1)

    def test_validation(self):
        with self.assertRaises(ValueError):
            SpecConfig(cache_threshold=1.5)
        with self.assertRaises(ValueError):
            SpecConfig(min_chars=-1)
        with self.assertRaises(ValueError):
            SpecConfig(ahead="yes")
        with self.assertRaises(ValueError):
            SpecConfig(request_params={"tools": []})
        with self.assertRaises(ValueError):
            SpecConfig(speculator_max_tokens=8)                # no room for even a minimal JSON object
        with self.assertRaises(ValueError):
            SpecConfig(spec_min_new_chars=-1)
        # The speculator has no parameters of its own any more: it sends the agent's.
        with self.assertRaises(ValueError):
            SpecConfig.from_dict({"speculator_params": {}})
        with self.assertRaises(ValueError):
            SpecConfig.from_dict({"ahead": True, "bogus": 1})
        with self.assertRaises(ValueError):
            SpecConfig.named("NOPE")


# ===========================================================================
# Worker behaviour
# ===========================================================================

class LatestWinsTests(SpecTestBase):

    def test_replaced_drafts_are_skipped(self):
        hub = Hub()
        hub.gates[1] = threading.Event()                       # hold the first ahead read
        spec = self.make(SpecConfig(ahead=True, min_new_chars=1), hub)
        spec.on_draft([], "first draft text")
        self.assertTrue(hub.started_event(1).wait(5))
        spec.on_draft([], "first draft text two")              # replaced before the worker takes it
        spec.on_draft([], "first draft text two three")
        hub.gates[1].set()
        self.assertTrue(spec.wait_idle(5))
        drafts = [p["messages"][-1]["content"] for _, p in hub.of("ahead")]
        self.assertEqual(drafts, ["first draft text", "first draft text two three"])
        st = spec.stats()
        self.assertEqual((st["drafts"], st["drafts_skipped"]), (3, 1))

    def test_stale_job_skips_its_gpu_steps(self):
        hub = Hub(spec_replies=[prediction(files=[("src/a.cpp", 0.9)])])
        hub.gates[2] = threading.Event()                       # hold the first speculator run (still reading)
        spec = self.make(SpecConfig(ahead=True, speculator=True), hub)
        spec.on_draft([], "explain the alpha fun")
        self.assertTrue(hub.started_event(2).wait(5))
        spec.on_draft([], "explain the alpha function in a.cpp")
        self.assertTrue(spec.wait_idle(5))
        hub.gates[2].set()
        # ahead(d1) -> chat(d1), dropped by the newer draft before it decoded -> ahead(d2) -> chat(d2)
        self.assertEqual(hub.kinds(), ["ahead", "chat", "ahead", "chat"])
        self.assertEqual(hub.superseded, [("chat", 2)])
        self.assertEqual(hub.of("ahead")[1][1]["messages"][-1]["content"], "explain the alpha function in a.cpp")
        st = spec.stats()
        self.assertEqual([r["status"] for r in st["speculator"]["runs"]], ["superseded", "ok"])
        self.assertEqual(st["jobs_cut"], 1)

    def test_a_waiting_newer_draft_means_the_speculator_never_starts(self):
        hub = Hub(spec_replies=[prediction(files=[("src/a.cpp", 0.9)])])
        hub.gates[1] = threading.Event()                       # hold d1's ahead read
        spec = self.make(SpecConfig(ahead=True, speculator=True), hub)
        spec.on_draft([], "explain the alpha fun")
        self.assertTrue(hub.started_event(1).wait(5))
        spec.on_draft([], "explain the alpha function in a.cpp")   # waits while d1's read runs
        hub.gates[1].set()
        self.assertTrue(spec.wait_idle(5))
        # d1's read finishes, but d1's speculator is not started: d2's cycle runs instead
        self.assertEqual(hub.kinds(), ["ahead", "ahead", "chat"])
        self.assertEqual(spec.stats()["speculator_runs"], 1)
        self.assertEqual(spec.stats()["jobs_cut"], 1)


class CancelOnEnterTests(SpecTestBase):

    def test_enter_cancels_in_flight_and_waits(self):
        hub = Hub()
        hub.gates[2] = threading.Event()                       # the speculator run never finishes by itself
        spec = self.make(SpecConfig(ahead=True, speculator=True, tool_cache=True), hub)
        spec.on_draft([], "where is beta defined")
        self.assertTrue(hub.started_event(2).wait(5))
        st = spec.on_enter([], "where is beta defined?")
        self.assertEqual(hub.cancelled, [("chat", 2)])
        self.assertEqual(st.cancelled, "draft")
        self.assertFalse(st.wait_timed_out)
        self.assertEqual(hub.kinds(), ["ahead", "chat"])      # nothing after the cancel
        runs = st.stats["speculator"]["runs"]
        self.assertEqual([r["status"] for r in runs], ["cancelled"])
        self.assertGreaterEqual(st.stats["wasted_ms"], runs[0]["ms"])
        # the speculator rides the main session: nothing is parked, and no ahead read was on the wire
        self.assertFalse(st.stats["main_parked_at_enter"])
        self.assertFalse(st.stats["ahead_in_flight_at_enter"])
        # nothing is issued between enter and the next turn's first draft
        time.sleep(0.05)
        self.assertEqual(len(hub.calls), 2)

    def test_an_ahead_read_on_the_wire_at_enter_is_recorded(self):
        hub = Hub()
        hub.gates[1] = threading.Event()                       # the ahead read never finishes by itself
        spec = self.make(SpecConfig(ahead=True, speculator=True), hub)
        spec.on_draft([], "where is beta defined")
        self.assertTrue(hub.started_event(1).wait(5))
        self.assertTrue(spec.speculation_record()["ahead_in_flight_at_enter"])   # would be, if Enter came now
        st = spec.on_enter([], "where is beta defined?")
        self.assertEqual(hub.cancelled, [("ahead", 1)])
        self.assertTrue(st.stats["ahead_in_flight_at_enter"])
        self.assertEqual(hub.kinds(), ["ahead"])              # the speculator never rides a cancelled read
        self.assertTrue(spec.on_turn_end([])["ahead_in_flight_at_enter"])   # frozen at Enter
        self.assertFalse(spec.speculation_record()["ahead_in_flight_at_enter"])

    def test_next_draft_starts_a_new_turn(self):
        hub = Hub()
        spec = self.make(SpecConfig(ahead=True), hub)
        self.drive(spec, ["first question about alpha"])
        spec.on_enter([], "first question about alpha")
        self.assertEqual(spec.stats()["ahead_calls"], 1)
        history = [{"role": "user", "content": "first question about alpha"},
                   {"role": "assistant", "content": "It returns 1."}]
        self.drive(spec, ["and what about beta"], history)
        st = spec.stats()
        self.assertEqual((st["turn"], st["ahead_calls"]), (1, 1))
        self.assertEqual(len(spec.turn_records), 1)


# ===========================================================================
# Context block (S4) and its relation to the ahead read (S1)
# ===========================================================================

class ContextBlockTests(SpecTestBase):

    def block_paths(self, spec) -> list:
        return [f["path"] for f in spec.stats()["context"]["files"]]

    def test_append_only_and_stability(self):
        replies = [prediction(files=[("src/a.cpp", 0.9)]),
                   prediction(files=[("src/a.cpp", 0.9), ("src/b.cpp", 0.9)]),
                   prediction(files=[("src/b.cpp", 0.95), ("src/a.cpp", 0.85), ("src/c.cpp", 0.9)]),
                   prediction(files=[("src/c.cpp", 0.9), ("src/b.cpp", 0.9)])]
        hub = Hub(spec_replies=replies)
        spec = self.make(SpecConfig(speculator=True, context=True, spec_min_new_chars=1), hub)
        expected = [[], ["src/a.cpp"], ["src/a.cpp", "src/b.cpp"], ["src/a.cpp", "src/b.cpp", "src/c.cpp"]]
        blocks = []
        for i, want in enumerate(expected):
            self.drive(spec, ["explain how alpha and beta relate " + "x" * i])
            self.assertEqual(self.block_paths(spec), want)
            blocks.append(spec.context_block())
        # every block is a prefix of the next: earlier bytes never move
        for a, b in zip(blocks, blocks[1:]):
            self.assertTrue(b.startswith(a))
        self.assertIn(FILES["src/b.cpp"], blocks[-1])
        # a changed file is rebuilt in place: the files before it keep their bytes
        (self.root / "src" / "b.cpp").write_text("int beta() { return 22; }\n", encoding="utf-8", newline="\n")
        self.drive(spec, ["explain how alpha and beta relate again"])
        self.assertEqual(self.block_paths(spec), ["src/a.cpp", "src/b.cpp", "src/c.cpp"])
        new = spec.context_block()
        cut = blocks[-1].index('<file path="src/b.cpp"')
        self.assertEqual(new[:cut], blocks[-1][:cut])
        self.assertIn("return 22", new)
        self.assertEqual(spec.stats()["context"]["rebuilds"], 1)

    def test_threshold_must_hold_in_both_updates(self):
        replies = [prediction(files=[("src/a.cpp", 0.85)]), prediction(files=[("src/a.cpp", 0.79)]),
                   prediction(files=[("src/a.cpp", 0.85)])]
        hub = Hub(spec_replies=replies)
        spec = self.make(SpecConfig(speculator=True, context=True, context_threshold=0.8, spec_min_new_chars=1), hub)
        self.drive(spec, ["tell me about alpha one", "tell me about alpha two", "tell me about alpha three"])
        self.assertEqual(self.block_paths(spec), [])

    def test_budget(self):
        big = "int filler_line_for_budget_tests = 0;\n" * 200
        (self.root / "src" / "big.cpp").write_text(big, encoding="utf-8", newline="\n")
        replies = [prediction(files=[("src/big.cpp", 0.95), ("src/a.cpp", 0.9)])]
        hub = Hub(spec_replies=replies)
        spec = self.make(SpecConfig(speculator=True, context=True, context_budget_tokens=200, spec_min_new_chars=1),
                         hub)
        self.drive(spec, ["look at the big file please", "look at the big file please now"])
        ctx = spec.stats()["context"]
        self.assertEqual([f["path"] for f in ctx["files"]], ["src/a.cpp"])
        self.assertEqual(ctx["over_budget"], ["src/big.cpp"])
        self.assertLessEqual(len(spec.context_block()) / 3.5, 200)

    def test_enter_block_equals_last_ahead_block(self):
        replies = [prediction(files=[("src/a.cpp", 0.9)]), prediction(files=[("src/a.cpp", 0.9)])]
        hub = Hub(spec_replies=replies)
        agent = FakeAgent()
        spec = self.make(SpecConfig(ahead=True, speculator=True, context=True, spec_min_new_chars=1), hub, agent)
        self.drive(spec, ["what does alpha return", "what does alpha return when called from main"])
        st = spec.on_enter([], "what does alpha return when called from main?")
        # The second cycle: ahead (no block), speculator riding it, then the block grew: ahead again with it.
        self.assertEqual(hub.kinds(), ["ahead", "chat", "ahead", "chat", "ahead"])
        last_sent = agent.built[-1][2]
        self.assertTrue(last_sent)
        self.assertEqual(st.context_block, last_sent)
        self.assertIn(FILES["src/a.cpp"], st.context_block)
        self.assertEqual(st.context_files[0]["path"], "src/a.cpp")
        self.assertEqual(hub.of("ahead")[-1][1]["messages"][-1]["content"],
                         f"<workspace_context>\n{last_sent}</workspace_context>\n\n"
                         "what does alpha return when called from main")
        rec = spec.speculation_record()
        self.assertEqual(rec["prefix_tokens_at_enter"], 100)
        self.assertEqual(rec["context_block_tokens"], round(len(last_sent) / 3.5))

    def test_enter_keeps_last_sent_block_when_the_block_grew_later(self):
        # d1 and d2 make a.cpp stable (d2's second ahead read carries [a]); d3 makes b.cpp stable, but
        # Enter comes right after its block update, before the ahead read that would carry [a, b].
        replies = [prediction(files=[("src/a.cpp", 0.9)]),
                   prediction(files=[("src/a.cpp", 0.9), ("src/b.cpp", 0.9)]),
                   prediction(files=[("src/a.cpp", 0.9), ("src/b.cpp", 0.9)])]
        hub = Hub(spec_replies=replies)
        agent = FakeAgent()
        spec = self.make(SpecConfig(ahead=True, speculator=True, context=True, spec_min_new_chars=1), hub, agent)
        self.drive(spec, ["alpha and beta, how do", "alpha and beta, how do they relate"])
        sent = spec.stats()["context"]["files"]
        self.assertEqual([f["path"] for f in sent], ["src/a.cpp"])
        sent_block = hub.of("ahead")[-1][1]["messages"][-1]["content"]
        self.assertIn('<file path="src/a.cpp"', sent_block)
        n_ahead = len(hub.of("ahead"))
        real_update = spec._update_block

        def update_then_enter(pred, t):
            out = real_update(pred, t)
            with spec._cond:
                spec._in_turn = True                            # what on_enter sets, at this instant
            return out

        spec._update_block = update_then_enter
        spec.on_draft([], "alpha and beta, how do they relate to gamma")
        self.assertTrue(spec.wait_idle(5))
        self.assertIn("src/b.cpp", spec.context_block())       # the block grew ...
        st = spec.on_enter([], "alpha and beta, how do they relate to gamma?")
        self.assertNotIn("src/b.cpp", st.context_block)        # ... but enter hands over what was read ahead
        self.assertIn("src/a.cpp", st.context_block)
        # d3's first ahead read went out (with [a]); the second one, with [a, b], never did
        self.assertEqual(len(hub.of("ahead")), n_ahead + 1)
        self.assertNotIn("src/b.cpp", hub.of("ahead")[-1][1]["messages"][-1]["content"])

    def test_without_ahead_enter_returns_current_block(self):
        replies = [prediction(files=[("src/a.cpp", 0.9)])]
        hub = Hub(spec_replies=replies)
        spec = self.make(SpecConfig(speculator=True, context=True, spec_min_new_chars=1), hub)
        self.drive(spec, ["what does alpha return", "what does alpha return to main"])
        current = spec.context_block()
        st = spec.on_enter([], "what does alpha return to main?")
        self.assertTrue(current)
        self.assertEqual(st.context_block, current)


# ===========================================================================
# Thresholds, deny list, cache accounting
# ===========================================================================

class ThresholdTests(SpecTestBase):

    def test_cache_and_warm_bands(self):
        reply = prediction(files=[("src/a.cpp", 0.6), ("src/b.cpp", 0.4), ("src/c.cpp", 0.1)],
                           greps=[("alpha", "*.cpp", 0.7), ("beta", "", 0.3)])
        hub = Hub(spec_replies=[reply])
        tb = SpyToolbox(self.root)
        spec = self.make(SpecConfig(speculator=True, tool_cache=True, warmup=True), hub, toolbox=tb)
        self.drive(spec, ["where does alpha get called", "where does alpha get called from"])
        # only the >= 0.5 band is run through the toolbox, once per key
        self.assertEqual(tb.calls, [("read", {"path": "src/a.cpp"}), ("grep", {"pattern": "alpha", "glob": "*.cpp"})])
        self.assertEqual(len(spec.tool_cache), 2)
        # the [0.15, 0.5) band is warmed once per turn under the warm session; 0.1 is ignored
        raws = hub.of("raw")
        self.assertEqual(len(raws), 1)
        self.assertEqual(raws[0][0], "main-warm")
        self.assertIn("File: src/b.cpp", raws[0][1]["prompt"])
        self.assertNotIn("src/a.cpp", raws[0][1]["prompt"])
        self.assertNotIn("src/c.cpp", raws[0][1]["prompt"])
        self.assertEqual(raws[0][1]["max_tokens"], 32)


class DenyListTests(SpecTestBase):

    def test_denied_and_escaping_paths_never_read(self):
        bad = [".env", "keys/id_rsa", "config/secrets.txt", "certs/server.pem", "aws/credentials.ini",
               "../outside.txt", str(self.tmp / "outside.txt"), "C:/Windows/win.ini", "/etc/passwd", ".git/config"]
        files = [(p, 0.95) for p in bad] + [("src/a.cpp", 0.95)] + [(p, 0.3) for p in bad]
        reply = prediction(files=files, greps=[("TOKEN", "../*", 0.9), ("TOKEN", ".env", 0.9)])
        hub = Hub(spec_replies=[reply])
        tb = SpyToolbox(self.root)
        cfg = SpecConfig(ahead=True, speculator=True, tool_cache=True, context=True, warmup=True, spec_min_new_chars=1)
        spec = self.make(cfg, hub, toolbox=tb)
        spec.on_session_open()
        self.assertTrue(spec.wait_idle(10))
        self.drive(spec, ["what is the token in the env file", "what is the token in the env file please"])
        st = spec.on_enter([], "what is the token in the env file please?")
        self.assertEqual(tb.calls, [("read", {"path": "src/a.cpp"})])
        self.assertEqual([p["path"] for p in st.stats["predicted"]], ["src/a.cpp"])
        self.assertEqual([f["path"] for f in st.context_files], ["src/a.cpp"])
        # no request body anywhere carries secret or outside text
        everything = json.dumps(hub.calls, ensure_ascii=False)
        self.assertNotIn(SECRET_MARK, everything)
        self.assertNotIn(SECRET_MARK, st.context_block)
        # the speculator's workspace summary (in its suffix) does not list denied files either
        suffix = hub.of("chat")[0][1]["messages"][-1]["content"]
        self.assertIn("src/a.cpp", suffix)
        for name in (".env", "id_rsa", "secrets.txt", "server.pem", "credentials.ini"):
            self.assertNotIn(name, suffix)


class CacheAccountingTests(SpecTestBase):

    def test_hits_misses_and_score_through_the_real_agent(self):
        hub = Hub(spec_replies=[prediction(files=[("src/a.cpp", 0.9), ("docs/notes.md", 0.7)])])
        chat = FakeChat([("", [read_call("src/a.cpp", "c1"), read_call("src/b.cpp", "c2")]),
                         ("alpha returns 1", [])])
        agent = Agent(chat, Toolbox(str(self.root)), "You are a test agent.")
        spec = self.make(SpecConfig(speculator=True, tool_cache=True), hub, agent)
        self.assertIs(agent.tool_cache, spec.tool_cache)
        self.assertIsInstance(spec.tool_cache, SpecToolCache)
        self.drive(spec, ["what does alpha return in a.cpp"])
        self.assertEqual(len(spec.tool_cache), 2)
        st = spec.on_enter([], "what does alpha return in a.cpp?")
        tr = agent.run_turn([], "what does alpha return in a.cpp?", st.context_block)
        self.assertIsNone(tr.error)
        self.assertEqual([c["cached"] for c in tr.tool_calls], [True, False])
        stats = spec.stats()
        self.assertEqual((stats["cache_hits"], stats["cache_misses"]), (1, 1))
        self.assertEqual(stats["tool_cache"]["unused"], 1)            # notes.md was read ahead for nothing
        self.assertEqual(stats["wasted_ms"], 0.0)                    # the run that produced the hit was used
        # the cached text is exactly what the agent's own toolbox returns for that call
        self.assertIn("int alpha()", chat.sent[1][-2]["content"])
        done = spec.on_turn_end(tr)
        self.assertEqual(done["score"]["actual_files"], ["src/a.cpp", "src/b.cpp"])
        self.assertEqual(done["score"]["precision"], 0.5)            # a.cpp right, notes.md wrong
        self.assertEqual(done["score"]["recall"], 0.5)               # a.cpp found, b.cpp missed
        self.assertEqual(len(spec.tool_cache), 0)                    # the next turn starts empty
        self.assertEqual(spec.stats()["cache_hits"], 0)

    def test_unused_speculator_run_is_waste(self):
        hub = Hub(spec_replies=[prediction(files=[("src/c.cpp", 0.9)])])
        spec = self.make(SpecConfig(speculator=True, tool_cache=True), hub)
        self.drive(spec, ["what does gamma return"])
        spec.on_enter([], "what does gamma return?")
        st = spec.stats()
        self.assertEqual(st["speculator_runs"], 1)
        self.assertAlmostEqual(st["wasted_ms"], st["speculator_ms"])


# ===========================================================================
# Switches off: nothing happens
# ===========================================================================

class InertTests(SpecTestBase):

    def run_session(self, cfg: SpecConfig, hub: Hub, agent=None, toolbox=None, search_fn=None):
        spec = self.make(cfg, hub, agent, toolbox=toolbox, search_fn=search_fn)
        spec.on_session_open()
        self.assertTrue(spec.wait_idle(10))
        self.drive(spec, ["what does alpha return", "what does alpha return to the caller"])
        st = spec.on_enter([], "what does alpha return to the caller?")
        return spec, st

    def test_b0_issues_nothing(self):
        hub = Hub(spec_replies=[prediction(files=[("src/a.cpp", 0.9)])])
        agent, tb = FakeAgent(), SpyToolbox(self.root)
        spec, st = self.run_session(SpecConfig(), hub, agent, tb)
        self.assertEqual(hub.factory_ids, [])
        self.assertEqual(hub.calls, [])
        self.assertIsNone(spec._thread)
        self.assertEqual(agent.built, [])
        self.assertEqual(tb.calls, [])
        self.assertIsNone(agent.tool_cache)
        self.assertEqual(st.context_block, "")
        self.assertEqual(spec.speculation_record(), {
            "ahead_calls": 0, "ahead_read_tokens": 0, "ahead_ms": 0.0, "prefix_tokens_at_enter": 0,
            "speculator_runs": 0, "speculator_ms": 0.0, "predicted": [], "cache_hits": 0, "cache_misses": 0,
            "context_block_tokens": 0, "warm_reads": 0, "wasted_ms": 0.0, "context_pointer_hits": 0,
            "main_parked_at_enter": False, "ahead_in_flight_at_enter": False, "index_lookups": 0,
            "index_level": "", "index_moved": 0, "index_place_ms": 0.0, "index_stopped": 0})

    def test_each_switch_alone(self):
        reply = prediction(files=[("src/a.cpp", 0.9), ("src/b.cpp", 0.3)], searches=[("alpha docs", 0.95)])
        cases = {
            "ahead": (SpecConfig(ahead=True), {"ahead"}),
            "speculator": (SpecConfig(speculator=True), {"chat"}),
            "rehearse": (SpecConfig(rehearse=True), {"chat"}),
            "warmup": (SpecConfig(warmup=True), {"raw"}),
            "expert_index": (SpecConfig(expert_index=True), {"announce"}),
            # these need the speculator; alone they do nothing
            "tool_cache": (SpecConfig(tool_cache=True), set()),
            "context": (SpecConfig(context=True), set()),
        }
        for name, (cfg, kinds) in cases.items():
            with self.subTest(name):
                hub = Hub(spec_replies=[reply])
                agent, tb = FakeAgent(), SpyToolbox(self.root)
                searched = []
                spec, st = self.run_session(cfg, hub, agent, tb, search_fn=searched.append)
                self.assertEqual(set(hub.kinds()), kinds)
                self.assertEqual(tb.calls, [])
                self.assertEqual(searched, [])
                self.assertEqual(st.context_block, "")
                if not cfg.tool_cache:
                    self.assertIsNone(agent.tool_cache)
                # Ahead reads and the speculator both build their prompt with the agent; nothing else does.
                if not kinds & {"ahead", "chat"}:
                    self.assertEqual(agent.built, [])
                # Only the warm-up reads use a second session id.
                self.assertEqual({sid for sid, _ in hub.of("chat") + hub.of("ahead")} - {"main"}, set())

    def test_speculator_on_other_features_off(self):
        reply = prediction(files=[("src/a.cpp", 0.9), ("src/b.cpp", 0.3)], greps=[("alpha", "", 0.9)],
                           searches=[("alpha docs", 0.95)])
        hub = Hub(spec_replies=[reply])
        agent, tb = FakeAgent(), SpyToolbox(self.root)
        searched = []
        spec, st = self.run_session(SpecConfig(speculator=True), hub, agent, tb, search_fn=searched.append)
        self.assertEqual(set(hub.kinds()), {"chat"})
        self.assertEqual((tb.calls, searched, st.context_block, agent.tool_cache), ([], [], "", None))
        self.assertEqual(st.stats["warm_reads"], 0)


# ===========================================================================
# S1 skip rules, S2 prompt, web hook, session-open warm-up
# ===========================================================================

class AheadRuleTests(SpecTestBase):

    def test_min_new_chars_and_paste(self):
        hub = Hub()
        spec = self.make(SpecConfig(ahead=True, min_new_chars=8), hub)
        base = "rename alpha to first"
        self.drive(spec, [base, base + " x"])                    # 2 new characters: skipped
        self.assertEqual(len(hub.of("ahead")), 1)
        spec.on_draft([], base + " xy", paste=True)            # a paste goes out however small
        self.assertTrue(spec.wait_idle(5))
        self.assertEqual(len(hub.of("ahead")), 2)
        spec.on_draft([], base + " xy", paste=True)            # but never the identical draft twice
        self.assertTrue(spec.wait_idle(5))
        self.drive(spec, [base + " xy and update callers"])
        self.assertEqual(len(hub.of("ahead")), 3)
        self.assertEqual(spec.stats()["ahead"]["skipped"], 2)
        # the ahead body is the agent's: its tools and request parameters, the main session
        sid, payload = hub.of("ahead")[0]
        self.assertEqual(sid, "main")
        self.assertEqual(payload["params"], {"max_tokens": 64, "temperature": 0, "seed": 1})
        self.assertEqual(payload["tools"][0]["function"]["name"], "read")

    def test_unavailable_is_recorded_once_and_turns_s1_off(self):
        hub = Hub(ahead_reply={"status": "unavailable"})
        spec = self.make(SpecConfig(ahead=True, min_new_chars=1), hub)
        self.drive(spec, ["first draft of it", "first draft of it grows", "first draft of it grows more"])
        self.assertEqual(len(hub.of("ahead")), 1)
        st = spec.stats()
        self.assertTrue(st["ahead"]["unavailable"])
        self.assertEqual(st["ahead_calls"], 0)
        self.assertEqual(sum("unavailable" in n for n in st["notes"]), 1)


class SpeculatorPromptTests(SpecTestBase):

    def test_prompt_shape_and_debounce(self):
        hub = Hub(spec_replies=[prediction()])
        agent = FakeAgent()
        spec = self.make(SpecConfig(speculator=True, min_chars=12, spec_min_new_chars=5), hub, agent)
        history = [{"role": "user", "content": "explain src/a.cpp"}, {"role": "assistant", "content": "ok"}]
        self.drive(spec, ["short", "rename beta to", "rename beta to", "rename beta to x",
                          "rename beta to second"], history)
        chats = hub.of("chat")
        self.assertEqual(len(chats), 2)                 # too short once, unchanged once, changed too little once
        (sid1, p1), (sid2, p2) = chats
        # It rides the main conversation: the main session, the agent's tools, the agent's messages.
        self.assertEqual((sid1, sid2), ("main", "main"))
        self.assertEqual(p1["tools"], agent.tools)
        m1, m2 = p1["messages"], p2["messages"]
        self.assertEqual(m1[:-1], [{"role": "system", "content": "sys"}] + history)
        u1, u2 = m1[-1]["content"], m2[-1]["content"]
        # The user message is the draft itself, then the suffix: a blank line and the separator first.
        self.assertTrue(u1.startswith("rename beta to\n\n" + sp.SPECULATOR_SEPARATOR + "\n"), u1[:80])
        self.assertTrue(u2.startswith("rename beta to second\n\n" + sp.SPECULATOR_SEPARATOR + "\n"))
        self.assertEqual(u1[len("rename beta to"):], u2[len("rename beta to second"):])   # the suffix is stable
        self.assertIn("Recently mentioned files: src/a.cpp", u1)
        self.assertIn("src/b.cpp", u1)                  # the file tree is in the summary
        # The suffix says plainly what the draft is, that it must not be answered or acted on, and JSON only.
        low = u1.lower()
        for phrase in ("everything above this line in this message is an unfinished draft", "still typing",
                       "do not answer it", "do not act on it", "do not call tools", "one json object only"):
            self.assertIn(phrase, low)
        # The agent's request parameters, a small cap, and the schema forced.
        self.assertEqual(p1["max_tokens"], spec.cfg.speculator_max_tokens)
        self.assertEqual({k: v for k, v in p1["params"].items() if k != "response_format"},
                         {"temperature": 0, "seed": 1, "fork": True})   # fork: the conversation is left as found
        rf = p1["params"]["response_format"]
        self.assertEqual(rf["type"], "json_schema")
        self.assertTrue(rf["json_schema"]["strict"])
        # The server's counts are kept per run: what it reused and what it read.
        run = spec.stats()["speculator"]["runs"][0]
        self.assertEqual((run["prompt_tokens"], run["reused_tokens"], run["read_tokens"]), (140, 100, 40))

    def test_it_rides_the_ahead_read_of_the_same_draft(self):
        hub = Hub(spec_replies=[prediction(files=[("src/a.cpp", 0.9)])])
        agent = FakeAgent()
        spec = self.make(SpecConfig(ahead=True, speculator=True, min_new_chars=8, spec_min_new_chars=24), hub, agent)
        base = "what does alpha return in a.cpp"
        self.drive(spec, [base])
        self.drive(spec, [base + " x"])                 # too little for either: nothing
        self.drive(spec, [base + " and who calls it from main"])
        kinds = hub.kinds()
        self.assertEqual(kinds, ["ahead", "chat", "ahead", "chat"])
        aheads, chats = hub.of("ahead"), hub.of("chat")
        for (_, a), (_, c) in zip(aheads, chats):
            # The speculator's messages are the ahead read's, with the suffix after the same draft text.
            self.assertEqual(c["messages"][:-1], a["messages"][:-1])
            draft = a["messages"][-1]["content"]
            self.assertTrue(c["messages"][-1]["content"].startswith(draft + "\n\n" + sp.SPECULATOR_SEPARATOR))
        runs = spec.stats()["speculator"]["runs"]
        self.assertEqual([r["ahead_left"] for r in runs], [100, 100])      # the reads' reused + read

    def test_a_small_growth_is_read_ahead_when_the_speculator_rides_it(self):
        hub = Hub(spec_replies=[prediction()])
        spec = self.make(SpecConfig(ahead=True, speculator=True, min_new_chars=8, spec_min_new_chars=1), hub)
        base = "what does alpha return in a.cpp"
        self.drive(spec, [base, base + " x"])
        # The second draft grew 2 characters (under min_new_chars), but the speculator is due, so the
        # draft is read first: the speculator must find all of it in the slot.
        self.assertEqual(hub.kinds(), ["ahead", "chat", "ahead", "chat"])
        self.assertEqual(hub.of("ahead")[1][1]["messages"][-1]["content"], base + " x")

    def test_a_tool_call_reply_is_unusable(self):
        hub = Hub(spec_replies=[prediction(files=[("src/a.cpp", 0.9)])])
        spec = self.make(SpecConfig(speculator=True), hub)
        real_chat = FakeClient.chat

        def calling(self_, *a, **kw):
            out = real_chat(self_, *a, **kw)
            out.tool_calls = [{"streamed": True}]
            return out

        FakeClient.chat = calling
        try:
            self.drive(spec, ["what does alpha do here"])
        finally:
            FakeClient.chat = real_chat
        st = spec.stats()
        self.assertEqual([r["status"] for r in st["speculator"]["runs"]], ["tool_call"])
        self.assertEqual(st["predicted"], [])

    def test_summary_is_capped(self):
        files = [(f"src/module_{i:03d}/file_{i:03d}.cpp", 1000 + i) for i in range(400)]
        commits = [{"subject": "area: change", "paths": ["src/module_001/file_001.cpp"]}]
        text = sp.build_summary(files, commits, 300, 1500)
        self.assertLessEqual(len(text), 1500)
        self.assertIn("more files)", text)
        self.assertIn("Last commits, newest first:", text)
        self.assertIn("area: change", text)
        # Without a cap the tree runs to max_files; the same inputs give the same bytes.
        full = sp.build_summary(files, commits, 300)
        self.assertIn("(and 100 more files)", full)
        self.assertEqual(text, sp.build_summary(files, commits, 300, 1500))

    def test_malformed_reply_counts_as_run_without_update(self):
        hub = Hub(spec_replies=["I think the user wants..."])
        spec = self.make(SpecConfig(speculator=True), hub)
        self.drive(spec, ["what does alpha do here"])
        st = spec.stats()
        self.assertEqual([r["status"] for r in st["speculator"]["runs"]], ["malformed"])
        self.assertEqual(st["speculator"]["updates"], 0)
        self.assertEqual(st["predicted"], [])


def tool_call(name: str, arguments, cid: str) -> dict:
    """A streamed tool call as the client reports it; ``arguments`` is a dict or the raw JSON text."""
    text = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": text}}


class RehearsalTests(SpecTestBase):
    """S7, Prediction++: the real request for the draft, sent ahead as a fork in place of the speculator."""

    def test_named_configs_and_the_one_prediction_rule(self):
        c = SpecConfig.named("S137")
        self.assertEqual((c.ahead, c.rehearse, c.tool_cache, c.speculator, c.expert_index),
                         (True, True, True, False, False))
        k = SpecConfig.named("S137K")
        self.assertEqual((k.ahead, k.rehearse, k.tool_cache, k.speculator, k.expert_index),
                         (True, True, True, False, True))
        self.assertFalse(SpecConfig().rehearse)
        self.assertTrue(SpecConfig(rehearse=True).any_on())
        # one prediction request rides a draft: the guesses or the rehearsal
        with self.assertRaises(ValueError):
            SpecConfig(speculator=True, rehearse=True)
        for bad in ({"rehearse": 1}, {"rehearse_max_tokens": -1}, {"rehearse_max_tokens": 2.5}):
            with self.assertRaises(ValueError):
                SpecConfig(**bad)

    def test_it_is_the_real_request_sent_as_a_fork(self):
        hub = Hub(spec_replies=[("I will read the file.", [read_call("src/a.cpp", "c1")])])
        agent = FakeAgent()
        agent.toolbox = Toolbox(str(self.root))
        spec = self.make(SpecConfig(ahead=True, rehearse=True, min_new_chars=8, spec_min_new_chars=24), hub, agent)
        base = "what does alpha return in a.cpp"
        self.drive(spec, [base])
        self.drive(spec, [base + " x"])                 # too little for a read or a run: nothing
        self.drive(spec, [base + " and who calls it from main"])
        self.assertEqual(hub.kinds(), ["ahead", "chat", "ahead", "chat"])
        for (sid_a, a), (sid_c, c) in zip(hub.of("ahead"), hub.of("chat")):
            # The very messages and tools of the ahead read (and so of the request Enter would send): no suffix.
            self.assertEqual((sid_a, sid_c), ("main", "main"))
            self.assertEqual(c["messages"], a["messages"])
            self.assertEqual(c["tools"], agent.tools)
            # The agent's parameters, a fork, no response format; the cap is the request's own (64 < 256).
            self.assertEqual(c["params"], {"temperature": 0, "seed": 1, "fork": True})
            self.assertEqual(c["max_tokens"], 64)
        st = spec.stats()
        runs = st["speculator"]["runs"]
        self.assertEqual([(r["kind"], r["status"], r["finish"], r["reply_calls"], r["calls"]) for r in runs],
                         [("rehearsal", "ok", "tool_calls", 1, 1)] * 2)
        self.assertEqual([r["ahead_left"] for r in runs], [100, 100])      # each rode its ahead read
        self.assertEqual((st["speculator_runs"], st["speculator"]["updates"]), (2, 2))
        # The file the reply asked for is the turn's predicted file, at full confidence.
        self.assertEqual(st["predicted"], [{"path": "src/a.cpp", "confidence": 1.0}])

    def test_the_cap_is_the_smaller_of_the_two(self):
        for cap, sent in ((32, 32), (256, 64), (0, 64)):
            with self.subTest(cap=cap):
                hub = Hub(spec_replies=[("alpha returns 1", [])])
                spec = self.make(SpecConfig(rehearse=True, rehearse_max_tokens=cap), hub)
                self.drive(spec, ["what does alpha return"])
                self.assertEqual(hub.of("chat")[0][1]["max_tokens"], sent)

    def test_a_reply_without_tool_calls_is_a_finished_run(self):
        hub = Hub(spec_replies=[("alpha returns 1", [])])
        spec = self.make(SpecConfig(rehearse=True, tool_cache=True), hub, toolbox=SpyToolbox(self.root))
        self.drive(spec, ["what does alpha return"])
        st = spec.stats()
        run = st["speculator"]["runs"][0]
        self.assertEqual((run["kind"], run["status"], run["finish"], run["reply_calls"], run["calls"]),
                         ("rehearsal", "ok", "stop", 0, 0))
        self.assertEqual((st["speculator"]["updates"], st["predicted"], len(spec.tool_cache)), (1, [], 0))

    def test_only_its_read_only_calls_run_ahead_with_their_own_arguments(self):
        calls = [tool_call("read", {"path": "src/a.cpp", "offset": 2, "limit": 1}, "c1"),
                 tool_call("grep", {"pattern": "alpha", "glob": "*.cpp"}, "c2"),
                 tool_call("edit", {"path": "src/a.cpp", "old_string": "return 1", "new_string": "return 2"},
                           "c3"),                                                          # a write: never run
                 tool_call("read", '{"path": "src/b', "c4"),                                # cut short by the cap
                 tool_call("read", {"path": ".env"}, "c5"),                                 # refused by the toolbox
                 tool_call("shell", {"cmd": "ls"}, "c6")]                                   # not a tool at all
        hub = Hub(spec_replies=[("", calls)])
        tb = SpyToolbox(self.root)
        agent = FakeAgent()
        agent.toolbox = Toolbox(str(self.root))
        spec = self.make(SpecConfig(rehearse=True, tool_cache=True), hub, agent, toolbox=tb)
        self.drive(spec, ["what does alpha return in a.cpp"])
        before = (self.root / "src" / "a.cpp").read_text(encoding="utf-8")
        self.assertEqual(tb.calls, [("read", {"path": "src/a.cpp", "offset": 2, "limit": 1}),
                                    ("grep", {"pattern": "alpha", "glob": "*.cpp"}),
                                    ("read", {"path": ".env"})])
        self.assertEqual(before, FILES["src/a.cpp"])                 # the edit was not carried out
        st = spec.stats()
        run = st["speculator"]["runs"][0]
        self.assertEqual((run["reply_calls"], run["calls"]), (6, 3))
        # the refusal is not kept: two results wait, and no secret is among the calls' records
        self.assertEqual(len(spec.tool_cache), 2)
        self.assertEqual([c["stored"] for c in st["tool_cache"]["prefetch_calls"]], [True, True, False])
        self.assertNotIn(SECRET_MARK, json.dumps(st, ensure_ascii=False, default=str))
        # the denied file is not a predicted file either
        self.assertEqual(st["predicted"], [{"path": "src/a.cpp", "confidence": 1.0}])

    def test_the_turn_finds_its_calls_answered(self):
        first = [read_call("src/a.cpp", "c1"), tool_call("grep", {"pattern": "alpha"}, "c2")]
        hub = Hub(spec_replies=[("", first)])
        chat = FakeChat([("", first), ("alpha returns 1", [])])
        agent = Agent(chat, Toolbox(str(self.root)), "You are a test agent.")
        spec = self.make(SpecConfig(rehearse=True, tool_cache=True), hub, agent)
        self.drive(spec, ["what does alpha return in a.cpp"])
        st = spec.on_enter([], "what does alpha return in a.cpp")
        tr = agent.run_turn([], "what does alpha return in a.cpp", st.context_block)
        self.assertIsNone(tr.error)
        self.assertEqual([c["cached"] for c in tr.tool_calls], [True, True])
        stats = spec.stats()
        self.assertEqual((stats["cache_hits"], stats["cache_misses"], stats["tool_cache"]["unused"]), (2, 0, 0))
        self.assertEqual(stats["wasted_ms"], 0.0)                    # the rehearsal's calls were the turn's
        # the answers are the agent's own toolbox's, word for word
        own = Toolbox(str(self.root))
        self.assertEqual(chat.sent[1][-2]["content"], own.call("read", {"path": "src/a.cpp"}))
        done = spec.on_turn_end(tr)
        self.assertEqual((done["score"]["precision"], done["score"]["recall"]), (1.0, 1.0))

    def test_enter_cancels_a_rehearsal_like_any_request(self):
        hub = Hub(spec_replies=[("", [read_call("src/a.cpp", "c1")])])
        tb = SpyToolbox(self.root)
        spec = self.make(SpecConfig(rehearse=True, tool_cache=True), hub, toolbox=tb)
        hub.gates[1] = threading.Event()                       # the rehearsal hangs reading
        spec.on_draft([], "what does alpha return in a.cpp")
        self.assertTrue(hub.started_event(1).wait(5))
        st = spec.on_enter([], "what does alpha return in a.cpp")
        self.assertEqual(hub.cancelled, [("chat", 1)])
        self.assertEqual(st.cancelled, "draft")
        self.assertEqual([r["status"] for r in st.stats["speculator"]["runs"]], ["cancelled"])
        self.assertEqual((tb.calls, len(spec.tool_cache)), ([], 0))


class WebHookTests(SpecTestBase):

    def test_off_by_default(self):
        self.assertFalse(SpecConfig().web)
        with self.assertRaises(ValueError):
            Speculation(SpecConfig(web=True), Hub().factory, FakeAgent(), str(self.root))

    def test_fires_on_stable_confident_query_only(self):
        replies = [prediction(searches=[("cmake presets docs", 0.9), ("weak guess", 0.5)]),
                   prediction(searches=[("cmake   presets docs", 0.9), ("changing one", 0.9)]),
                   prediction(searches=[("cmake presets docs", 0.9), ("changing two", 0.9)]),
                   prediction(searches=[("cmake presets docs", 0.95)])]
        hub = Hub(spec_replies=replies)
        calls = []

        def search(*args, **kwargs):
            calls.append((args, kwargs))
            return {"results": ["r"]}

        spec = self.make(SpecConfig(speculator=True, web=True, spec_min_new_chars=1), hub, search_fn=search)
        self.drive(spec, ["how do cmake presets work one", "how do cmake presets work two",
                          "how do cmake presets work three", "how do cmake presets work four"])
        self.assertEqual(calls, [(("cmake presets docs",), {})])   # only the derived query, once
        self.assertEqual(spec.web_results, {"cmake presets docs": {"results": ["r"]}})
        statuses = [w["status"] for w in spec.stats()["web"]["searches"]]
        self.assertEqual(statuses, ["ok", "cached", "cached"])


class SessionOpenTests(SpecTestBase):

    def test_warm_texts_deterministic_and_clean(self):
        prompts = []
        for _ in range(2):
            hub = Hub()
            spec = self.make(SpecConfig(warmup=True), hub)
            spec.on_session_open()
            self.assertTrue(spec.wait_idle(10))
            raws = hub.of("raw")
            self.assertTrue(raws)
            self.assertTrue(all(sid == "main-warm" for sid, _ in raws))
            prompts.append([p["prompt"] for _, p in raws])
        self.assertEqual(prompts[0], prompts[1])
        text = "\n".join(prompts[0])
        self.assertIn("File: CMakeLists.txt", text)
        self.assertIn("File: src/CMakeLists.txt", text)
        self.assertIn("File: src/a.cpp", text)                  # the source sample
        self.assertNotIn(SECRET_MARK, text)

    def test_first_draft_ends_open_warmup(self):
        hub = Hub()
        cfg = SpecConfig(speculator=True, warmup=True, warm_request_chars=60, warm_text_chars=60)
        spec = self.make(cfg, hub)
        hub.gates[1] = threading.Event()                       # the first warm read hangs
        spec.on_session_open()
        self.assertTrue(hub.started_event(1).wait(5))
        spec.on_draft([], "what does alpha return")
        self.assertTrue(spec.wait_idle(5))
        self.assertEqual(hub.cancelled, [("raw", 1)])
        self.assertEqual(hub.kinds(), ["raw", "chat"])
        self.assertGreater(spec.open_stats["requests_dropped"], 0)


# ===========================================================================
# Review fixes: enter, stale jobs, waste, hints, git paths, risky greps
# ===========================================================================

class SlowToolbox(SpyToolbox):
    """A SpyToolbox whose calls take ``delay`` seconds; ``entered`` is set when the first call begins."""

    def __init__(self, root: Path, delay: float):
        super().__init__(root)
        self.delay = delay
        self.entered = threading.Event()

    def call(self, name, args):
        self.entered.set()
        time.sleep(self.delay)
        return super().call(name, args)


class EnterRaceTests(SpecTestBase):

    def test_enter_does_not_wait_for_the_session_open_scan(self):
        # Turn 0: the open job scans the workspace (no GPU request); Enter must not wait for it.
        started, release = threading.Event(), threading.Event()
        real_scan = sp.scan_workspace

        def slow_scan(root):
            started.set()
            release.wait(5)
            return real_scan(root)

        sp.scan_workspace = slow_scan
        try:
            hub = Hub()
            spec = self.make(SpecConfig(warmup=True), hub)
            spec.on_session_open()
            self.assertTrue(started.wait(5))
            st = spec.on_enter([], "what does alpha return?")
            release.set()
            self.assertTrue(spec.wait_idle(10))
        finally:
            release.set()
            sp.scan_workspace = real_scan
        self.assertLess(st.waited_ms, 1000.0)
        self.assertFalse(st.wait_timed_out)
        self.assertIsNone(st.cancelled)
        # The scan finished after Enter and queued no warm read into the real turn.
        self.assertEqual(hub.calls, [])
        self.assertGreater(spec.open_stats["requests_dropped"], 0)

    def test_enter_between_steps_sends_nothing_more(self):
        # Enter lands right after the block update, before the warm read and the ahead read go out.
        reply = prediction(files=[("src/a.cpp", 0.9), ("src/b.cpp", 0.3)])
        hub = Hub(spec_replies=[reply])
        spec = self.make(SpecConfig(ahead=True, speculator=True, context=True, warmup=True), hub)
        real_update = spec._update_block

        def update_then_enter(pred, t):
            out = real_update(pred, t)
            with spec._cond:
                spec._in_turn = True                            # what on_enter sets, at this instant
            return out

        spec._update_block = update_then_enter
        spec.on_draft([], "what does alpha return in a.cpp")
        self.assertTrue(spec.wait_idle(5))
        self.assertEqual(hub.kinds(), ["ahead", "chat"])

    def test_sse_post_sends_nothing_once_cancelled(self):
        import socket
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(0.3)
        try:
            client = types.SimpleNamespace(host="127.0.0.1", port=listener.getsockname()[1], clock=time.perf_counter,
                                           connect_timeout=1.0, read_timeout=1.0)
            cancel = threading.Event()
            cancel.set()
            result = sp.ChatResult()
            sp._sse_post(client, "/v1/completions", {"prompt": "x"}, "main-warm", cancel, result, lambda e, t: None)
            self.assertEqual(result.error, sp.CANCELLED_ERROR)
            with self.assertRaises(socket.timeout):
                listener.accept()                               # nobody connected
        finally:
            listener.close()

    def test_a_job_that_outlives_its_turn_leaves_the_next_turn_alone(self):
        # Enter gives up waiting (a slow prefetch), the next turn starts, then the old job finishes.
        hub = Hub(spec_replies=[prediction(files=[("src/a.cpp", 0.9)])])
        tb = SlowToolbox(self.root, delay=0.4)
        spec = self.make(SpecConfig(speculator=True, tool_cache=True, enter_wait_s=0.05), hub, toolbox=tb)
        spec.on_draft([], "what does alpha return in a.cpp")
        self.assertTrue(tb.entered.wait(5))
        st = spec.on_enter([], "what does alpha return in a.cpp?")
        self.assertTrue(st.wait_timed_out)
        spec.on_turn_end([])
        self.assertTrue(spec.wait_idle(5))
        # The old turn's prefetch result never reaches the new turn's cache or byte budget.
        self.assertEqual(len(spec.tool_cache), 0)
        self.assertEqual(spec.stats()["bytes_read"], 0)
        self.assertEqual(spec.stats()["turn"], 1)


class WasteTests(SpecTestBase):

    def test_warm_reads_are_wasted_gpu_time(self):
        hub = Hub()
        hub.gates[1] = threading.Event()
        threading.Timer(0.03, hub.gates[1].set).start()        # the first warm read takes about 30 ms
        spec = self.make(SpecConfig(warmup=True), hub)
        spec.on_session_open()
        self.assertTrue(spec.wait_idle(10))
        st = spec.stats()
        self.assertGreater(st["warm"]["ms"], 20.0)
        self.assertAlmostEqual(st["wasted_ms"], st["warm"]["ms"], delta=0.01)
        self.assertAlmostEqual(spec.speculation_record()["wasted_ms"], st["warm"]["ms"], delta=0.01)


class HintTests(unittest.TestCase):

    def test_context_block_is_not_the_users_mention(self):
        block = "<workspace_context>\n<file path=\"src/c.cpp\">int gamma_fn();</file>\n</workspace_context>\n\n"
        self.assertEqual(sp.strip_context_block(block + "explain src/a.cpp"), "explain src/a.cpp")
        self.assertEqual(sp.strip_context_block("explain src/a.cpp"), "explain src/a.cpp")
        self.assertEqual(sp.strip_context_block("<workspace_context>\nno end"), "")
        self.assertEqual(sp.strip_context_block(None), "")
        history = [{"role": "user", "content": block + "explain src/a.cpp"},
                   {"role": "assistant", "content": "It returns 1."}]
        files = [("src/a.cpp", 10), ("src/c.cpp", 10)]
        self.assertEqual(sp.recent_files(history, files, 5), ["src/a.cpp"])
        # The block's own marker strings are the agent's, so the two stay in step.
        self.assertTrue(block.startswith(sp.CONTEXT_OPEN))


class GitPathTests(SpecTestBase):

    def test_unquote(self):
        self.assertEqual(sp._git_unquote("src/a.cpp"), "src/a.cpp")
        self.assertEqual(sp._git_unquote('"keys/na\\303\\257ve.pem"'), "keys/naïve.pem")
        self.assertEqual(sp._git_unquote('"a\\tb\\\\c\\"d"'), 'a\tb\\c"d')
        for bad in ('"unterminated', '"bad\\q"', '"a"b"', "", None, '"\\777"'):
            self.assertIsNone(sp._git_unquote(bad), bad)

    def test_diff_header_paths(self):
        self.assertEqual(sp.diff_header_paths("a/src/a.cpp b/src/a.cpp"), ("src/a.cpp", "src/a.cpp"))
        self.assertEqual(sp.diff_header_paths("a/x b/y b/x b/y"), ("x b/y", "x b/y"))   # a path holding " b/"
        self.assertEqual(sp.diff_header_paths('"a/na\\303\\257ve.pem" "b/na\\303\\257ve.pem"'),
                         ("naïve.pem", "naïve.pem"))
        for bad in ("a/x b/y", "x y", '"a/x" b/x', '"c/x" "d/x"', "", None):
            self.assertIsNone(sp.diff_header_paths(bad), bad)

    def test_git_is_asked_for_unquoted_paths_and_quoted_secrets_are_dropped(self):
        seen = []
        log = ("\x1efix things\n\nsrc/a.cpp\n\"keys/na\\303\\257ve.pem\"\nkeys/naïve.key\n\"bad\\q\"\n")
        diff = ("\x1efix things\n"
                "diff --git a/src/a.cpp b/src/a.cpp\n+int alpha();\n"
                "diff --git \"a/na\\303\\257ve.pem\" \"b/na\\303\\257ve.pem\"\n+" + SECRET_MARK + "\n"
                "diff --git a/naïve.pem b/naïve.pem\n+" + SECRET_MARK + "\n"
                "diff --git a/old.txt b/secret.env\n+" + SECRET_MARK + "\n"
                "diff --git a/src/b.cpp b/src/b.cpp\n+int beta();\n")
        real_run = sp.subprocess.run

        def fake_run(args, **kw):
            seen.append(list(args))
            text = diff if "-p" in args else log
            return types.SimpleNamespace(returncode=0, stdout=text.encode("utf-8"), stderr=b"")

        (self.root / ".git").mkdir()                            # what _git_read checks for; git itself is faked
        sp.subprocess.run = fake_run
        try:
            commits = sp.recent_commits(self.root, 3)
            diffs = sp.recent_diffs(self.root, 3)
        finally:
            sp.subprocess.run = real_run
        for args in seen:
            self.assertIn("core.quotePath=false", args)
            self.assertIn("--no-renames", args)
        self.assertEqual(commits, [{"subject": "fix things", "paths": ["src/a.cpp"]}])
        self.assertEqual(len(diffs), 1)
        self.assertNotIn(SECRET_MARK, diffs[0]["diff"])
        self.assertIn("int alpha();", diffs[0]["diff"])
        self.assertIn("int beta();", diffs[0]["diff"])


class RiskyRegexTests(SpecTestBase):

    def test_nested_and_alternating_repeats_are_risky(self):
        for p in ("(a+)+", "(a*)*b", "(\\w+\\s?)*$", "(a|aa)*", "(ab|a)+z", "("):
            self.assertTrue(sp.risky_regex(p), p)
        # (x|y) compiles to one character class, so (x|y)+ cannot backtrack: not risky.
        for p in ("alpha", "\\w+\\(", "int [a-z_]+\\(", "a{2,5}b", "(ab)+", "foo|bar", "(x|y)+z"):
            self.assertFalse(sp.risky_regex(p), p)

    def test_risky_greps_are_dropped_from_predictions(self):
        p = parse_prediction(prediction(greps=[("(a+)+$", "", 0.9), ("alpha", "*.cpp", 0.9)]), self.root)
        self.assertEqual([g["pattern"] for g in p["greps"]], ["alpha"])
        self.assertEqual(p["dropped"], 1)


class DeterminismTests(SpecTestBase):

    def test_same_inputs_same_decisions(self):
        replies = [prediction(files=[("src/a.cpp", 0.9), ("src/b.cpp", 0.3)], greps=[("alpha", "", 0.6)]),
                   prediction(files=[("src/a.cpp", 0.9), ("src/c.cpp", 0.85)]),
                   prediction(files=[("src/a.cpp", 0.9), ("src/c.cpp", 0.9)])]
        drafts = ["how does alpha", "how does alpha call into gamma", "how does alpha call into gamma_fn"]

        def run():
            hub = Hub(spec_replies=replies)
            spec = self.make(SpecConfig.named("FULL"), hub, toolbox=SpyToolbox(self.root))
            spec.on_session_open()
            self.assertTrue(spec.wait_idle(10))
            self.drive(spec, drafts)
            st = spec.on_enter([], drafts[-1] + "?")
            rec = {k: v for k, v in st.stats.items() if k in sp.NAMED_CONFIGS or k in (
                "ahead_calls", "ahead_read_tokens", "prefix_tokens_at_enter", "speculator_runs", "predicted",
                "context_block_tokens", "warm_reads")}
            return rec, json.dumps([(k, s, p) for k, s, p in hub.calls], sort_keys=True), st.context_block

        self.assertEqual(run(), run())


# ===========================================================================
# The main conversation back in the slot, and the idle-time ahead reads
# ===========================================================================

class SlotOrderTests(SpecTestBase):
    """With S1 on, no draft cycle ends on a side request; with it off, the parked main is recorded."""

    REPLY = prediction(files=[("src/a.cpp", 0.9), ("src/b.cpp", 0.3)], searches=[("alpha docs", 0.95)])
    BASE = "what does alpha return in a.cpp"

    def hub_and_search(self):
        """A Hub whose log also takes every search, as ("search", None, {"query"})."""
        hub = Hub(spec_replies=[self.REPLY])

        def search(query):
            with hub.lock:
                hub.calls.append(("search", None, {"query": query}))
            return "result for " + query

        return hub, search

    def assert_main_last(self, hub: Hub, where: str) -> None:
        """The last speculative request so far went to the main conversation (an ahead read or the
        speculator riding the draft), never a warm-up read or a search."""
        with hub.lock:
            last = hub.calls[-1][:2] if hub.calls else None
        self.assertIn(last, (("ahead", "main"), ("chat", "main")), f"{where}: the cycle ended on {last}")

    def test_a_side_request_is_never_last_while_s1_is_on(self):
        for name in ("S123", "FULL"):
            with self.subTest(name):
                hub, search = self.hub_and_search()
                spec = self.make(SpecConfig.named(name, web=True, min_new_chars=8, spec_min_new_chars=1), hub,
                                 search_fn=search)
                # -- session open: warm-up reads (FULL), then the open read --------------------------
                spec.on_session_open()
                self.assertTrue(spec.wait_idle(10))
                self.assert_main_last(hub, "session open")
                # -- drafts: a new one, a growth under min_new_chars, the same again, a backspace ------
                for draft in (self.BASE, self.BASE + " x", self.BASE + " x", self.BASE):
                    spec.on_draft([], draft)
                    self.assertTrue(spec.wait_idle(10))
                    self.assert_main_last(hub, f"draft {draft!r}")
                # -- a stale cut: a newer draft arrives while the older one's speculator still reads -----
                n = len(hub.calls) + 2                          # the new draft's ahead read, then its speculator
                hub.gates[n] = threading.Event()
                spec.on_draft([], self.BASE + " and its callers")
                self.assertTrue(hub.started_event(n).wait(5))
                self.assertEqual(hub.kinds()[-1], "chat")
                spec.on_draft([], self.BASE + " and its callers too")
                self.assertTrue(spec.wait_idle(10))
                hub.gates[n].set()
                self.assert_main_last(hub, "after a stale cut")
                st = spec.stats()
                self.assertGreaterEqual(st["jobs_cut"], 1)
                # The scenario did send side requests, and the reads that followed them were forced.
                kinds = set(hub.kinds())
                self.assertTrue({"chat", "search"} <= kinds, kinds)
                if name == "FULL":
                    self.assertIn("raw", kinds)
                self.assertTrue(any(c["forced"] for c in st["ahead"]["calls"]))
                st = spec.on_enter([], self.BASE + " and its callers too?")
                self.assertFalse(st.stats["main_parked_at_enter"])

    def test_main_parked_at_enter_per_config(self):
        # Only a warm-up read parks the main conversation: S5 has no ahead read to bring it back.  The
        # speculator rides the main session, so S23 (speculator, no S1) leaves nothing parked.
        expected = {"B0": False, "B0C": False, "S1": False, "S23": False, "S5": True, "S123": False, "FULL": False}
        for name, parked in expected.items():
            with self.subTest(name):
                hub = Hub(spec_replies=[self.REPLY])
                spec = self.make(SpecConfig.named(name), hub)
                spec.on_session_open()
                self.assertTrue(spec.wait_idle(10))
                self.drive(spec, [self.BASE, self.BASE + " and its callers"])
                st = spec.on_enter([], self.BASE + " and its callers?")
                self.assertEqual(st.stats["main_parked_at_enter"], parked)
                self.assertEqual(spec.speculation_record()["main_parked_at_enter"], parked)
                # Frozen at Enter: the finished turn's stats keep it.
                self.assertEqual(spec.on_turn_end([])["main_parked_at_enter"], parked)

    def test_no_side_request_starts_after_enter(self):
        for phase in ("open", "draft"):
            with self.subTest(phase):
                hub = Hub(spec_replies=[self.REPLY])
                spec = self.make(SpecConfig.named("FULL"), hub)
                reached = threading.Event()
                real_client = spec._client

                def held_client(session_id, spec=spec, reached=reached, real_client=real_client):
                    # A side request fetches its client just before it goes out: hold it there until
                    # Enter has come, so the request's own last look is all that can stop it.
                    if session_id != spec.main_session:
                        reached.set()
                        deadline = time.monotonic() + 5.0
                        while time.monotonic() < deadline:
                            with spec._cond:
                                if spec._in_turn:
                                    break
                            time.sleep(0.002)
                    return real_client(session_id)

                spec._client = held_client
                if phase == "open":
                    spec.on_session_open()
                else:
                    spec.on_draft([], self.BASE)
                self.assertTrue(reached.wait(5))
                n_chat = hub.kinds().count("chat")
                st = spec.on_enter([], self.BASE + "?")
                self.assertFalse(st.wait_timed_out)
                self.assertTrue(spec.wait_idle(5))
                # No warm-up read went out, and no speculator run started after Enter.
                self.assertNotIn("raw", hub.kinds())
                self.assertEqual(hub.kinds().count("chat"), n_chat)


class IdleAheadTests(SpecTestBase):
    """The session-open and turn-end ahead reads of build_messages(history, "")."""

    def test_session_open_reads_the_system_prompt_and_tools(self):
        hub, agent = Hub(), FakeAgent()
        spec = self.make(SpecConfig.named("S1"), hub, agent)
        spec.on_session_open()
        self.assertTrue(spec.wait_idle(5))
        self.assertEqual(agent.built, [([], "", "")])
        (sid, payload), = hub.of("ahead")
        self.assertEqual(sid, "main")
        # The empty user message: the server reads up to that message's header.
        self.assertEqual(payload["messages"], [{"role": "system", "content": "sys"}, {"role": "user", "content": ""}])
        self.assertEqual(payload["tools"][0]["function"]["name"], "read")
        st = spec.stats()
        self.assertEqual((st["ahead_calls"], st["ahead_read_tokens"], st["ahead_ms"]), (1, 60, 5.0))
        self.assertEqual([(c["kind"], c["status"], c["draft_chars"], c["forced"]) for c in st["ahead"]["calls"]],
                         [("open", "done", 0, False)])
        # Used once the turn is entered: every request of the turn starts with what it read.
        st = spec.on_enter([], "what does alpha return?")
        self.assertTrue(st.stats["ahead"]["calls"][0]["used"])
        self.assertEqual((st.stats["prefix_tokens_at_enter"], st.stats["wasted_ms"]), (100, 0.0))

    def test_turn_end_reads_the_finished_conversation_into_the_next_turn(self):
        hub = Hub()
        spec = self.make(SpecConfig.named("S1"), hub)
        self.drive(spec, ["what does alpha return"])
        spec.on_enter([], "what does alpha return?")
        history = [{"role": "user", "content": "what does alpha return?"}, {"role": "assistant", "content": "42"}]
        done = spec.on_turn_end(None, history=history)
        self.assertEqual((done["turn"], [c["kind"] for c in done["ahead"]["calls"]]), (0, ["draft"]))
        self.assertTrue(spec.wait_idle(5))
        sid, payload = hub.of("ahead")[-1]
        self.assertEqual(payload["messages"],
                         [{"role": "system", "content": "sys"}] + history + [{"role": "user", "content": ""}])
        st = spec.stats()
        self.assertEqual((st["turn"], st["ahead_calls"]), (1, 1))
        self.assertEqual([c["kind"] for c in st["ahead"]["calls"]], ["turn_end"])

    def test_skipped_counts_as_success(self):
        hub = Hub(ahead_reply={"object": "ahead.prefill", "status": "skipped", "prompt_tokens": 0,
                               "reused_tokens": 0, "read_tokens": 0, "ms": 0.1})
        spec = self.make(SpecConfig(ahead=True, warmup=True), hub)
        spec.on_session_open()
        self.assertTrue(spec.wait_idle(10))
        kinds = hub.kinds()
        self.assertIn("raw", kinds)
        self.assertEqual(kinds[-1], "ahead")
        st = spec.on_enter([], "what does alpha return?")
        self.assertEqual(st.stats["ahead_calls"], 1)
        self.assertFalse(st.stats["main_parked_at_enter"])

    def test_a_draft_drops_a_queued_idle_read(self):
        hub = Hub()
        spec = self.make(SpecConfig(ahead=True, warmup=True, warm_request_chars=60, warm_text_chars=60), hub)
        hub.gates[1] = threading.Event()                       # the first warm read hangs
        spec.on_session_open()
        self.assertTrue(hub.started_event(1).wait(5))
        spec.on_draft([], "what does alpha return")
        self.assertTrue(spec.wait_idle(5))
        # The open read queued behind the warm reads never went out; the draft's read was forced.
        self.assertEqual(hub.kinds(), ["raw", "ahead"])
        self.assertEqual([(c["kind"], c["forced"]) for c in spec.stats()["ahead"]["calls"]], [("draft", True)])

    def test_a_draft_lets_a_running_idle_read_finish_and_enter_cancels_it(self):
        hub = Hub()
        spec = self.make(SpecConfig.named("S1"), hub)
        hub.gates[1] = threading.Event()
        spec.on_session_open()
        self.assertTrue(hub.started_event(1).wait(5))
        spec.on_draft([], "what does alpha return")
        hub.gates[1].set()
        self.assertTrue(spec.wait_idle(5))
        self.assertEqual(hub.cancelled, [])
        self.assertEqual([c["kind"] for c in spec.stats()["ahead"]["calls"]], ["open", "draft"])
        # Enter during a running idle read cancels it like any other step.
        hub = Hub()
        spec = self.make(SpecConfig.named("S1"), hub)
        hub.gates[1] = threading.Event()
        spec.on_session_open()
        self.assertTrue(hub.started_event(1).wait(5))
        st = spec.on_enter([], "hi there")
        self.assertEqual(hub.cancelled, [("ahead", 1)])
        self.assertEqual(st.cancelled, "idle_ahead")
        self.assertEqual([c["status"] for c in st.stats["ahead"]["calls"]], ["cancelled"])

    def test_off_and_bad_history(self):
        hub = Hub()
        spec = self.make(SpecConfig.named("S23"), hub)        # S1 off: no idle read
        spec.on_turn_end(None, history=[{"role": "user", "content": "x"}])
        self.assertTrue(spec.wait_idle(5))
        self.assertEqual(hub.of("ahead"), [])
        spec = self.make(SpecConfig.named("S1"), hub)
        spec.on_turn_end(None, history="not a list")
        self.assertTrue(spec.wait_idle(5))
        self.assertEqual(hub.of("ahead"), [])
        self.assertTrue(any("history" in n for n in spec.notes))


class TurnWarmTests(SpecTestBase):
    """S5 during a turn: lowest priority, at most one read per draft cycle, then the main conversation back."""

    REPLY = prediction(files=[("src/a.cpp", 0.9), ("src/b.cpp", 0.3), ("src/c.cpp", 0.2)])

    def test_one_warm_read_per_cycle_then_an_ahead_read(self):
        hub = Hub(spec_replies=[self.REPLY])
        spec = self.make(SpecConfig.named("FULL", spec_min_new_chars=1), hub)
        self.drive(spec, ["what does alpha return in a.cpp"])
        # ahead, speculator, then (worker idle, no draft waiting) one warm read and the forced ahead read
        self.assertEqual(hub.kinds(), ["ahead", "chat", "raw", "ahead"])
        raws = hub.of("raw")
        self.assertEqual(raws[0][0], "main-warm")
        self.assertLessEqual(len(raws[0][1]["prompt"]), spec.cfg.warm_request_chars)
        calls = spec.stats()["ahead"]["calls"]
        self.assertEqual([c["forced"] for c in calls], [False, True])
        self.assertFalse(spec.speculation_record()["main_parked_at_enter"])
        # The same files are warmed once per turn: the next cycle sends no warm read.
        self.drive(spec, ["what does alpha return in a.cpp to main"])
        self.assertEqual(hub.kinds().count("raw"), 1)

    def test_a_waiting_draft_drops_the_warm_read(self):
        hub = Hub(spec_replies=[self.REPLY])
        hub.gates[2] = threading.Event()                       # hold d1's speculator while it reads
        spec = self.make(SpecConfig.named("FULL", spec_min_new_chars=1), hub)
        spec.on_draft([], "what does alpha return in a.cpp")
        self.assertTrue(hub.started_event(2).wait(5))
        spec.on_draft([], "what does alpha return in a.cpp and b.cpp")
        hub.gates[2].set()
        self.assertTrue(spec.wait_idle(10))
        # d1's run was dropped while it read (the fake's gate); d1 left no warm read behind, d2's cycle did
        kinds = hub.kinds()
        self.assertEqual(kinds.count("raw"), 1)
        self.assertEqual(kinds[-2:], ["raw", "ahead"])

    def test_enter_stops_a_taken_warm_read(self):
        hub = Hub(spec_replies=[self.REPLY])
        spec = self.make(SpecConfig.named("FULL"), hub)
        hold = threading.Event()
        real_job = spec._job_turn_warm

        def held(job, cancel, t):
            hold.wait(5)
            return real_job(job, cancel, t)

        spec._job_turn_warm = held
        spec.on_draft([], "what does alpha return in a.cpp")
        deadline = time.monotonic() + 5
        while hub.kinds().count("chat") < 1 and time.monotonic() < deadline:
            time.sleep(0.005)
        time.sleep(0.05)
        # The warm job has been taken and is held just before its first step; Enter comes, and the
        # job is let go a moment later: it must send nothing.
        threading.Timer(0.1, hold.set).start()
        st = spec.on_enter([], "what does alpha return in a.cpp?")
        self.assertEqual(st.cancelled, "turn_warm")
        self.assertTrue(spec.wait_idle(5))
        self.assertNotIn("raw", hub.kinds())
        self.assertFalse(st.stats["main_parked_at_enter"])


class SuffixAbortTests(unittest.TestCase):
    """_sse_post's abort: a request still reading its prompt is dropped, one that decodes finishes."""

    def serve(self, first_chunk: bool, hold_s: float):
        """A one-shot SSE server: headers, optionally one content chunk, a pause, then [DONE]."""
        import socket
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)

        def run():
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            try:
                conn.recv(65536)
                conn.sendall(b"HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
                if first_chunk:
                    conn.sendall(b'data: {"choices": [{"delta": {"content": "{"}}]}\n\n')
                time.sleep(hold_s)
                conn.sendall(b'data: {"choices": [{"delta": {"content": "}"}, "finish_reason": "stop"}]}\n\n'
                             b"data: [DONE]\n\n")
            except OSError:
                pass
            finally:
                conn.close()

        th = threading.Thread(target=run, daemon=True)
        th.start()
        client = types.SimpleNamespace(host="127.0.0.1", port=listener.getsockname()[1], clock=time.perf_counter,
                                       connect_timeout=2.0, read_timeout=5.0, total_timeout=10.0,
                                       base_url="http://127.0.0.1")
        return listener, th, client

    def post(self, client, abort):
        result = sp.ChatResult()
        seen = []

        def on_event(obj, t):
            ch = obj["choices"][0]
            if ch["delta"].get("content"):
                seen.append(ch["delta"]["content"])
                if result.t_first is None:
                    result.t_first = t

        sp._sse_post(client, "/v1/chat/completions", {"x": 1}, "main", threading.Event(), result, on_event,
                     abort=abort)
        return result, seen

    def test_dropped_while_reading(self):
        listener, th, client = self.serve(first_chunk=False, hold_s=0.5)
        try:
            t0 = time.perf_counter()
            result, seen = self.post(client, abort=lambda: True)
            self.assertEqual(result.error, sp.SUPERSEDED_ERROR)
            self.assertEqual(seen, [])
            self.assertLess(time.perf_counter() - t0, 0.4)
        finally:
            listener.close()
            th.join(2)

    def test_finishes_once_decoding(self):
        listener, th, client = self.serve(first_chunk=True, hold_s=0.3)
        try:
            # The newer draft comes once the first token has arrived: the run is left to finish.
            t0 = time.perf_counter()
            result, seen = self.post(client, abort=lambda: time.perf_counter() - t0 > 0.15)
            self.assertIsNone(result.error)
            self.assertEqual("".join(seen), "{}")
        finally:
            listener.close()
            th.join(2)


# ===========================================================================
# The expert index
# ===========================================================================

class ExpertIndexTests(SpecTestBase):
    """The announce at session open, the project on every request, and the per-turn record."""

    BASE = "what does alpha return in a.cpp"

    def open_session(self, cfg: SpecConfig, hub: Hub, agent=None) -> Speculation:
        spec = self.make(cfg, hub, agent)
        spec.on_session_open()
        self.assertTrue(spec.wait_idle(10))
        return spec

    def test_announce_goes_first_and_every_request_names_the_project(self):
        hub = Hub(announce_reply={"object": "project", "root": "ws", "indexed_files": 3, "status": "placed",
                                  "moved": 40, "kept": 8, "wanted": 48, "ms": 21.5, "paths": []})
        agent = FakeAgent()
        spec = self.open_session(SpecConfig.named("S16"), hub, agent)
        project = str(self.root.resolve())
        # the announce names the workspace, before the session-open ahead read
        self.assertEqual(hub.kinds(), ["announce", "ahead"])
        self.assertEqual(hub.of("announce"), [("main", {"path": project})])
        self.drive(spec, [self.BASE])
        # every request the layer sent named the project, and the agent's own client now does too
        self.assertEqual({p for _, p in hub.projects}, {project})
        self.assertEqual(agent.client.project, project)
        st = spec.on_enter([], self.BASE + "?")
        rec = spec.speculation_record()
        self.assertEqual((rec["index_lookups"], rec["index_level"], rec["index_moved"], rec["index_place_ms"],
                          rec["index_stopped"]), (1, "project", 40, 21.5, 0))
        ev = st.stats["expert_index"]["events"]
        self.assertEqual([(e["source"], e["status"], e["indexed_files"]) for e in ev], [("open", "placed", 3)])
        self.assertFalse(st.stats["expert_index"]["unavailable"])
        # the next turn starts with no lookups of its own
        spec.on_turn_end([])
        self.assertEqual(spec.speculation_record()["index_lookups"], 0)

    def test_levels_and_ahead_placements(self):
        # A project with nothing indexed yet, then an ahead read whose draft's project the engine did not hold.
        hub = Hub(ahead_reply={"object": "ahead.prefill", "status": "done", "prompt_tokens": 100,
                               "reused_tokens": 40, "read_tokens": 60, "ms": 5.0,
                               "placement": {"status": "stopped", "moved": 7, "ms": 3.25, "stopped": 1,
                                             "paths": ["src/a.cpp"]}})
        spec = self.open_session(SpecConfig.named("S16"), hub)
        self.drive(spec, [self.BASE])
        spec.on_enter([], self.BASE + "?")
        rec = spec.speculation_record()
        # announce no_index (a lookup that found nothing), then the open read's and the draft read's placements
        self.assertEqual(rec["index_lookups"], 3)
        self.assertEqual(rec["index_level"], "files")
        self.assertEqual((rec["index_moved"], rec["index_place_ms"], rec["index_stopped"]), (14, 6.5, 2))
        events = spec.stats()["expert_index"]["events"]
        self.assertEqual([(e["source"], e["level"]) for e in events],
                         [("open", "none"), ("ahead", "files"), ("ahead", "files")])
        self.assertLessEqual({e["level"] for e in events}, set(results.INDEX_LEVELS))

    def test_skipped_or_failed_announce_is_no_lookup(self):
        for reply in ({"object": "project", "root": "ws", "indexed_files": 0, "status": "skipped"},
                      {"status": "error", "error": "HTTP 500"}):
            with self.subTest(reply["status"]):
                hub = Hub(announce_reply=reply)
                spec = self.open_session(SpecConfig(expert_index=True), hub)
                spec.on_enter([], "x")
                rec = spec.speculation_record()
                self.assertEqual((rec["index_lookups"], rec["index_level"]), (0, ""))
                self.assertEqual(spec.stats()["expert_index"]["events"][0]["status"], reply["status"])
                self.assertFalse(spec.stats()["expert_index"]["unavailable"])

    def test_refused_announce_turns_the_index_off_once(self):
        hub = Hub(announce_reply={"status": "unavailable", "error": "HTTP 400: the expert index is off"})
        spec = self.open_session(SpecConfig.named("S16"), hub)
        st = spec.on_enter([], "x")
        self.assertTrue(st.stats["expert_index"]["unavailable"])
        self.assertEqual(st.stats["expert_index"]["events"], [])
        self.assertTrue(any("expert index unavailable" in n for n in st.stats["notes"]))
        # a later session open sends no second announce
        spec.on_turn_end([])
        spec.on_session_open()
        self.assertTrue(spec.wait_idle(10))
        self.assertEqual(hub.kinds().count("announce"), 1)

    def test_enter_cancels_a_running_announce(self):
        hub = Hub()
        hub.gates[1] = threading.Event()                      # the announce hangs, as a slow placement would
        spec = self.make(SpecConfig.named("S16"), hub)
        spec.on_session_open()
        self.assertTrue(hub.started_event(1).wait(5))
        st = spec.on_enter([], "x")
        self.assertEqual(st.cancelled, "announce")
        self.assertEqual(hub.cancelled, [("announce", 1)])
        # nothing followed it: the queued open read was dropped at Enter
        self.assertEqual(hub.kinds(), ["announce"])
        self.assertEqual(spec.speculation_record()["index_lookups"], 0)
        hub.gates[1].set()

    def test_off_sends_no_project(self):
        hub = Hub()
        agent = FakeAgent()
        spec = self.open_session(SpecConfig.named("S1"), hub, agent)
        self.drive(spec, [self.BASE])
        self.assertNotIn("announce", hub.kinds())
        self.assertEqual({p for _, p in hub.projects}, {None})
        self.assertFalse(hasattr(agent.client, "project"))
        self.assertIsNone(spec.stats()["expert_index"]["project"])


# ===========================================================================
# Real ChatClient paths against the mock server (optional)
# ===========================================================================

ENGINE_DIR = Path(r"L:\models\basalt-speculative")
MOCK_PORT = 18117


@unittest.skipUnless((ENGINE_DIR / "serve" / "server.py").is_file(), "engine tree not present")
class MockServerTests(SpecTestBase):
    """The real client paths (cancellable stream, structured output, raw warm read, ahead read)."""

    def test_full_stack_against_mock(self):
        from specbench.client import ChatClient
        from specbench.launcher import Server, _port_open
        if _port_open(MOCK_PORT):
            self.skipTest(f"port {MOCK_PORT} is busy")
        script = prediction(files=[("src/a.cpp", 0.9)])
        server = Server(ENGINE_DIR, None, MOCK_PORT, self.tmp / "logs", mock=True, mock_scripts=[script])
        server.start()
        try:
            made = []

            def factory(sid):
                made.append(sid)
                return ChatClient(server.base_url, "flash-next", sid)

            agent = Agent(ChatClient(server.base_url, "flash-next", "mock-main"), Toolbox(str(self.root)),
                          "You are a test agent.")
            spec = Speculation(SpecConfig.named("FULL", spec_min_new_chars=1), factory, agent, str(self.root))
            self.specs.append(spec)
            spec.on_session_open()
            self.assertTrue(spec.wait_idle(30))
            self.drive(spec, ["what does alpha return in", "what does alpha return in src/a.cpp"])
            st = spec.on_enter([], "what does alpha return in src/a.cpp?")
            # The speculator rides the main session: the only second session is the warm-up reads'.
            self.assertEqual(sorted(set(made)), ["mock-main", "mock-main-warm"])
            runs = st.stats["speculator"]["runs"]
            self.assertEqual([r["status"] for r in runs], ["ok", "ok"])
            self.assertTrue(all(isinstance(r["prompt_tokens"], int) for r in runs), runs)
            # the session-open read, one per draft, and one more when the second update made the block grow
            self.assertEqual([(c["kind"], c["status"]) for c in st.stats["ahead"]["calls"]],
                             [("open", "done"), ("draft", "done"), ("draft", "done"), ("draft", "done")])
            # the warm-up reads went out at session open, and the open ahead read came after them
            self.assertFalse(st.stats["main_parked_at_enter"])
            self.assertIn(FILES["src/a.cpp"], st.context_block)
            self.assertTrue(all(w["status"] == "ok" for w in st.stats["warm"]["reads"]))
            self.assertGreater(st.stats["prefix_tokens_at_enter"], 0)
            # a cancelled real stream returns at once with the cancel error
            ev = threading.Event()
            ev.set()
            r = sp._spec_chat(ChatClient(server.base_url, "flash-next", "mock-x"),
                              [{"role": "user", "content": "hi"}], None, 8, ev, {})
            self.assertEqual(r.error, sp.CANCELLED_ERROR)
        finally:
            server.stop()

    def test_expert_index_against_a_server_without_one(self):
        # The mock server has no expert index: the announce is refused (400) and recorded as unavailable once,
        # while the chat and ahead requests that name the project still go through.
        from specbench.client import ChatClient
        from specbench.launcher import Server, _port_open
        if _port_open(MOCK_PORT):
            self.skipTest(f"port {MOCK_PORT} is busy")
        server = Server(ENGINE_DIR, None, MOCK_PORT, self.tmp / "logs", mock=True)
        server.start()
        try:
            agent = Agent(ChatClient(server.base_url, "flash-next", "mock-main"), Toolbox(str(self.root)),
                          "You are a test agent.")
            spec = Speculation(SpecConfig.named("S16"), lambda sid: ChatClient(server.base_url, "flash-next", sid),
                               agent, str(self.root))
            self.specs.append(spec)
            spec.on_session_open()
            self.assertTrue(spec.wait_idle(30))
            self.drive(spec, ["what does alpha return in src/a.cpp"])
            st = spec.on_enter([], "what does alpha return in src/a.cpp?")
            self.assertTrue(st.stats["expert_index"]["unavailable"])
            self.assertEqual([c["status"] for c in st.stats["ahead"]["calls"]], ["done", "done"])
            self.assertEqual(agent.client.project, str(self.root.resolve()))
            res = agent.client.chat([{"role": "user", "content": "hi"}], max_tokens=8)
            self.assertIsNone(res.error)
        finally:
            server.stop()


if __name__ == "__main__":
    unittest.main()
