"""Agent: prompt assembly (byte stability, context-block placement) and the tool loop, against a fake client
and against the engine tree's mock server."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from specbench import WORK_DIR
from specbench.agent import (CONTEXT_CLOSE, CONTEXT_OPEN, Agent, TurnResult, context_block_files, loaded_files,
                             load_system_prompt)
from specbench.client import ChatClient, ChatResult
from specbench.launcher import Server, _port_open
from specbench.speculate import render_context_block
from specbench.tools import ToolCache, Toolbox

ENGINE_DIR = Path(r"L:\models\basalt-speculative")
PORT = 18102


def _workspace(tmp: Path) -> Path:
    """A small workspace: one source file and one note."""
    root = tmp / "ws"
    (root / "src").mkdir(parents=True)
    (root / "src" / "x.cpp").write_bytes(b"int answer() {\n    return 42;\n}\n")
    (root / "notes.txt").write_bytes(b"hello from the notes\n")
    return root


def _tool_call(name: str, args: dict, cid: str | None = "call_a") -> dict:
    """A tool call in the shape ChatClient.chat() returns."""
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class FakeClock:
    """A manual clock: each read advances it by ``step`` seconds."""

    def __init__(self, start: float = 100.0, step: float = 0.001):
        self.t, self.step = start, step

    def __call__(self) -> float:
        self.t += self.step
        return self.t


class FakeClient:
    """Stands in for ChatClient: replays scripted replies and records every request it is sent."""

    def __init__(self, replies: list, clock: FakeClock | None = None):
        self.replies = list(replies)
        self.clock = clock or FakeClock()
        self.sent = []                                  # (messages, tools JSON, max_tokens, params) per request

    def chat(self, messages, tools=None, max_tokens=512, **params) -> ChatResult:
        self.sent.append((copy.deepcopy(messages), json.dumps(tools), max_tokens, dict(params)))
        spec = self.replies[min(len(self.sent) - 1, len(self.replies) - 1)]
        r = ChatResult()
        r.t_send = self.clock()
        r.t_first = self.clock() + 0.05                 # the first token arrives 50 ms after the send
        self.clock.t = r.t_first
        r.content = spec.get("content", "")
        r.tool_calls = copy.deepcopy(spec.get("tool_calls", []))
        r.error = spec.get("error")
        r.finish_reason = "tool_calls" if r.tool_calls else "stop"
        r.t_end = self.clock()
        return r


class BuildMessagesTests(unittest.TestCase):
    def setUp(self):
        (WORK_DIR / "test-tmp").mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="agent-", dir=WORK_DIR / "test-tmp"))
        self.agent = Agent(FakeClient([{"content": "ok"}]), Toolbox(_workspace(self.tmp)), "SYSTEM PROMPT")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_layout_and_byte_stability(self):
        history = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "reply"}]
        a = self.agent.build_messages(history, "second")
        b = self.agent.build_messages(copy.deepcopy(history), "second")
        self.assertEqual(json.dumps(a, ensure_ascii=False), json.dumps(b, ensure_ascii=False))
        self.assertEqual(a[0], {"role": "system", "content": "SYSTEM PROMPT"})
        self.assertEqual(a[1:3], history)
        self.assertEqual(a[-1], {"role": "user", "content": "second"})
        # the history is copied: changing the caller's list later cannot reach a built message list
        history[0]["content"] = "changed"
        self.assertEqual(a[1]["content"], "first")
        # a draft's messages are a prefix of the final text's messages, byte for byte up to the draft
        draft = json.dumps(self.agent.build_messages([], "Explain the ans", "ctx"), ensure_ascii=False)
        final = json.dumps(self.agent.build_messages([], "Explain the answer", "ctx"), ensure_ascii=False)
        self.assertTrue(final.startswith(draft[:-3]))

    def test_context_block_placement(self):
        m = self.agent.build_messages([], "What does x.cpp return?", "File src/x.cpp:\nint answer();")
        self.assertEqual(m[-1]["content"], f"{CONTEXT_OPEN}\nFile src/x.cpp:\nint answer();\n{CONTEXT_CLOSE}\n\n"
                                           f"What does x.cpp return?")
        self.assertEqual(len(m), 2)                          # the block lives inside the user message
        # an empty block leaves the text alone; a block ending in a newline gets no second one
        self.assertEqual(self.agent.build_messages([], "hi")[-1]["content"], "hi")
        self.assertEqual(self.agent.build_messages([], "hi", "")[-1]["content"], "hi")
        self.assertEqual(self.agent.build_messages([], "hi", "B\n")[-1]["content"],
                         f"{CONTEXT_OPEN}\nB\n{CONTEXT_CLOSE}\n\nhi")
        # a block that grows by appending keeps every earlier byte in place
        short = self.agent.build_messages([], "hi", "AAA")[-1]["content"]
        longer = self.agent.build_messages([], "hi", "AAA\nBBB")[-1]["content"]
        self.assertTrue(longer.startswith(short[:len(CONTEXT_OPEN) + 1 + 3]))

    def test_bad_input(self):
        for history in ("text", [{"role": "system", "content": "x"}], [{"content": "no role"}], [5]):
            with self.assertRaises(ValueError):
                self.agent.build_messages(history, "hi")
        with self.assertRaises(ValueError):
            self.agent.build_messages([], None)
        with self.assertRaises(ValueError):
            self.agent.build_messages([], "hi", 5)
        r = self.agent.run_turn("not a list", "hi")
        self.assertEqual(r.stop, "error")
        self.assertIn("history", r.error)

    def test_context_block_files_counts_only_whole_files(self):
        def entry(path, content):
            return {"path": path, "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(), "content": content}

        files = [entry("src/a.cpp", "int a();\n"), entry("src/b.txt", "no newline at the end"),
                 entry("src/c.md", "text with </file> inside\n"),
                 # an excerpt: the tag names the whole file's hash, the body is only part of it
                 {"path": "src/d.cpp", "sha256": hashlib.sha256(b"the whole file\n").hexdigest(),
                  "content": "the whole"}]
        text = self.agent.build_messages([], "question", render_context_block(files))[-1]["content"]
        got = context_block_files(text)
        self.assertEqual(sorted(got), ["src/a.cpp", "src/b.txt", "src/c.md"])
        self.assertEqual(got["src/a.cpp"], files[0]["sha256"])
        # Only a closed block at the very start of a user message counts.
        self.assertEqual(context_block_files("question " + text), {})
        self.assertEqual(context_block_files(text.replace(CONTEXT_CLOSE, "")), {})
        self.assertEqual(context_block_files(None), {})
        msgs = [{"role": "system", "content": text}, {"role": "user", "content": text},
                {"role": "user", "content": "plain"}, "junk"]
        self.assertEqual(loaded_files(msgs), got)
        self.assertEqual(loaded_files("junk"), {})

    def test_shipped_system_prompt(self):
        text = load_system_prompt()
        self.assertEqual(text, load_system_prompt())
        self.assertNotIn("\r", text)
        self.assertTrue(1500 <= len(text.split()) <= 2200, len(text.split()))
        text.encode("ascii")                                 # plain ASCII, the same bytes everywhere
        self.assertIn("# Files already loaded", text)
        self.assertIn("do not call read on it again", text)

    def test_constructor_checks(self):
        tb = Toolbox(self.tmp / "ws")
        with self.assertRaises(ValueError):
            Agent(None, tb, "s")
        with self.assertRaises(ValueError):
            Agent(FakeClient([]), object(), "s")
        with self.assertRaises(ValueError):
            Agent(FakeClient([]), tb, "")
        with self.assertRaises(ValueError):
            Agent(FakeClient([]), tb, "s", max_round_trips=0)
        with self.assertRaises(ValueError):
            Agent(FakeClient([]), tb, "s", tool_cache=object())


class FakeClientLoopTests(unittest.TestCase):
    def setUp(self):
        (WORK_DIR / "test-tmp").mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="agent-", dir=WORK_DIR / "test-tmp"))
        self.root = _workspace(self.tmp)
        self.tb = Toolbox(self.root)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_tool_round_trip(self):
        client = FakeClient([{"content": "", "tool_calls": [_tool_call("read", {"path": "src/x.cpp"})]},
                             {"content": "It returns 42."}])
        agent = Agent(client, self.tb, "SYS", max_tokens=300, seed=7)
        history = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "earlier reply"}]
        t_enter = client.clock.t
        r = agent.run_turn(history, "What does x.cpp return?", "ctx", t_enter=t_enter)
        self.assertIsInstance(r, TurnResult)
        self.assertEqual((r.stop, r.error, r.answer), ("answer", None, "It returns 42."))
        self.assertEqual((r.round_trips, r.tool_round_trips), (2, 1))
        # every request: the same tools, greedy, fixed seed, thinking off
        self.assertEqual(len(client.sent), 2)
        for _msgs, tools, max_tokens, params in client.sent:
            self.assertEqual(tools, json.dumps(self.tb.schema()))
            self.assertEqual(max_tokens, 300)
            self.assertEqual(params, {"temperature": 0, "seed": 7, "chat_template_kwargs": {"enable_thinking": False}})
        # the second request extends the first: assistant tool call, then the tool's result
        first, second = client.sent[0][0], client.sent[1][0]
        self.assertEqual(second[:len(first)], first)
        self.assertEqual(second[len(first)]["tool_calls"][0]["function"]["name"], "read")
        self.assertEqual(second[len(first) + 1], {"role": "tool", "tool_call_id": "call_a",
                                                   "content": self.tb.call("read", {"path": "src/x.cpp"})})
        # the tool call record
        self.assertEqual(len(r.tool_calls), 1)
        call = r.tool_calls[0]
        self.assertEqual((call["tool"], call["args"], call["cached"], call["error"]),
                         ("read", {"path": "src/x.cpp"}, False, False))
        self.assertGreaterEqual(call["ms"], 0.0)
        self.assertEqual(r.tool_call_records(), [{"tool": "read", "args": {"path": "src/x.cpp"}, "cached": False,
                                                  "ms": call["ms"]}])
        # the history: what came in, the user message as sent, the tool exchange, the answer
        self.assertEqual(r.history[:2], history)
        self.assertEqual(r.history[2], {"role": "user", "content": r.user_message})
        self.assertTrue(r.user_message.startswith(CONTEXT_OPEN))
        self.assertEqual([m["role"] for m in r.history[3:]], ["assistant", "tool", "assistant"])
        self.assertEqual(r.history[-1], {"role": "assistant", "content": "It returns 42."})
        # times from the caller's enter stamp
        self.assertAlmostEqual(r.ttft_ms, (r.chat_results[0].t_first - t_enter) * 1000.0)
        self.assertGreater(r.ttft_ms, 50.0)
        self.assertGreaterEqual(r.wall_ms, r.ttft_ms)
        self.assertAlmostEqual(r.wall_ms, (r.t_end - t_enter) * 1000.0)

    def test_read_of_a_file_in_the_context_block_gets_a_pointer(self):
        data = (self.root / "src" / "x.cpp").read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        block = render_context_block([{"path": "src/x.cpp", "sha256": sha, "content": data.decode("utf-8")}])
        whole, part = {"path": "src/x.cpp"}, {"path": "src/x.cpp", "offset": 2, "limit": 1}
        client = FakeClient([{"tool_calls": [_tool_call("read", whole, "c1"), _tool_call("read", part, "c2")]},
                             {"content": "42"}])
        r = Agent(client, self.tb, "SYS").run_turn([], "What does x.cpp return?", block)
        pointer = (f"src/x.cpp is already loaded in <workspace_context> above (sha256 {sha[:12]}, unchanged). "
                   f"Use that copy.")
        tool_msgs = [m["content"] for m in client.sent[1][0] if m["role"] == "tool"]
        self.assertEqual(tool_msgs, [pointer, self.tb.call("read", part)])      # a partial read gets its lines
        self.assertEqual(r.context_pointer_hits, 1)
        self.assertEqual([(c["cached"], c["context_pointer"]) for c in r.tool_calls], [(True, True), (False, False)])
        self.assertIsNone(r.tool_calls[0]["saved_ms"])
        self.assertEqual((r.cache_hits, r.cache_misses), (0, 0))
        # A later turn: the block sits in the history, the file is unchanged on disk.
        client = FakeClient([{"tool_calls": [_tool_call("read", whole)]}, {"content": "still 42"}])
        r2 = Agent(client, self.tb, "SYS").run_turn(r.history, "And now?")
        self.assertEqual(r2.context_pointer_hits, 1)
        self.assertEqual(client.sent[1][0][-1]["content"], pointer)
        # Changed on disk: the read returns the new content.
        (self.root / "src" / "x.cpp").write_bytes(b"int answer() {\n    return 43;\n}\n")
        client = FakeClient([{"tool_calls": [_tool_call("read", whole)]}, {"content": "43"}])
        r3 = Agent(client, self.tb, "SYS").run_turn(r.history, "And now?")
        self.assertEqual(r3.context_pointer_hits, 0)
        self.assertFalse(r3.tool_calls[0]["cached"])
        self.assertIn("return 43", client.sent[1][0][-1]["content"])

    def test_a_pointer_over_the_read_budget_is_a_plain_error(self):
        # A turn budget smaller than the pointer line: the model is sent the budget refusal, so the
        # call must be recorded as an error, neither cached nor a pointer hit.
        data = (self.root / "src" / "x.cpp").read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        block = render_context_block([{"path": "src/x.cpp", "sha256": sha, "content": data.decode("utf-8")}])
        tb = Toolbox(self.root, caps={"turn_bytes": 16})
        client = FakeClient([{"tool_calls": [_tool_call("read", {"path": "src/x.cpp"}, "c1")]}, {"content": "42"}])
        r = Agent(client, tb, "SYS").run_turn([], "What does x.cpp return?", block)
        sent = [m["content"] for m in client.sent[1][0] if m["role"] == "tool"]
        self.assertEqual(len(sent), 1)
        self.assertIn("read budget", sent[0])
        self.assertEqual(r.context_pointer_hits, 0)
        call = r.tool_calls[0]
        self.assertEqual((call["cached"], call["context_pointer"], call["error"]), (False, False, True))

    def test_round_trip_limit(self):
        client = FakeClient([{"tool_calls": [_tool_call("grep", {"pattern": "answer"}, cid=None)]}])
        agent = Agent(client, self.tb, "SYS", max_round_trips=3)
        r = agent.run_turn([], "Find the answer")
        self.assertEqual(r.stop, "round_trip_limit")
        self.assertEqual(len(client.sent), 3)
        self.assertEqual(r.round_trips, 3)
        self.assertEqual(len(r.tool_calls), 3)
        # every call is answered, so the history stays a valid conversation for the next turn
        roles = [m["role"] for m in r.history]
        self.assertEqual(roles, ["user"] + ["assistant", "tool"] * 3)
        ids = [m["tool_call_id"] for m in r.history if m["role"] == "tool"]
        self.assertEqual(ids, ["call_0_0", "call_1_0", "call_2_0"])

    def test_cached_tool_result_and_invalidation(self):
        cache = ToolCache()
        args = {"path": "src/x.cpp"}
        cache.put(self.tb.key("read", args), self.tb.call("read", args), 250.0)
        replies = [{"tool_calls": [_tool_call("read", args)]}, {"content": "42"}]
        client = FakeClient(replies)
        r = Agent(client, self.tb, "SYS", tool_cache=cache).run_turn([], "q")
        call = r.tool_calls[0]
        self.assertTrue(call["cached"])
        self.assertEqual((r.cache_hits, r.cache_misses), (1, 0))
        self.assertAlmostEqual(call["saved_ms"], 250.0 - call["ms"])
        self.assertEqual(client.sent[1][0][-1]["content"], self.tb.call("read", args))
        # after the file changes, the stored entry no longer matches and the tool runs for real
        (self.root / "src" / "x.cpp").write_bytes(b"int answer() {\n    return 43;\n}\n")
        client = FakeClient(replies)
        r = Agent(client, self.tb, "SYS", tool_cache=cache).run_turn([], "q")
        self.assertFalse(r.tool_calls[0]["cached"])
        self.assertEqual((r.cache_hits, r.cache_misses), (0, 1))
        self.assertIn("return 43", client.sent[1][0][-1]["content"])
        # write tools never use the cache
        client = FakeClient([{"tool_calls": [_tool_call("write", {"path": "n.txt", "content": "x"})]},
                             {"content": "done"}])
        r = Agent(client, self.tb, "SYS", tool_cache=cache).run_turn([], "q")
        self.assertEqual((r.cache_hits, r.cache_misses), (0, 0))
        self.assertEqual((self.root / "n.txt").read_bytes(), b"x")

    def test_bad_tool_arguments_and_request_errors(self):
        bad = {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{oops"}}
        client = FakeClient([{"tool_calls": [bad]}, {"content": "sorry"}])
        r = Agent(client, self.tb, "SYS").run_turn([], "q")
        self.assertEqual(r.stop, "answer")
        self.assertTrue(r.tool_calls[0]["error"])
        self.assertIn("not valid JSON", client.sent[1][0][-1]["content"])
        # a failed request ends the turn with the error
        r = Agent(FakeClient([{"error": "HTTP 500: boom"}]), self.tb, "SYS").run_turn([], "q")
        self.assertEqual(r.stop, "error")
        self.assertIn("boom", r.error)
        self.assertEqual(r.round_trips, 1)


# The mock engine answers requests with these scripts in turn (the last one repeats).  Thinking is off, so the
# reply streams straight as content or a tool call.
MOCK_SCRIPTS = [
    "<tool_call>\n<function=read>\n<parameter=path>\nnotes.txt\n</parameter>\n</function>\n</tool_call>",
    "The notes say hello.",
    "<tool_call>\n<function=grep>\n<parameter=pattern>\nhello\n</parameter>\n</function>\n</tool_call>",
]


@unittest.skipUnless((ENGINE_DIR / "serve" / "server.py").is_file(), "engine tree not present")
class MockServerAgentTests(unittest.TestCase):
    """One mock server for the class; test names are numbered because the scripts are served in order."""

    @classmethod
    def setUpClass(cls):
        if _port_open(PORT):
            raise unittest.SkipTest(f"port {PORT} is busy")
        (WORK_DIR / "test-tmp").mkdir(parents=True, exist_ok=True)
        cls.tmp = Path(tempfile.mkdtemp(prefix="agent-mock-", dir=WORK_DIR / "test-tmp"))
        cls.root = _workspace(cls.tmp)
        cls.server = Server(ENGINE_DIR, None, PORT, cls.tmp, mock=True, mock_scripts=MOCK_SCRIPTS)
        cls.server.start()

    @classmethod
    def tearDownClass(cls):
        try:
            cls.server.stop()
        finally:
            shutil.rmtree(cls.tmp, ignore_errors=True)

    def _agent(self, **kw) -> Agent:
        client = ChatClient(self.server.base_url, "flash-next", "agent-test-session")
        return Agent(client, Toolbox(self.root), load_system_prompt(), max_tokens=512, **kw)

    def test_1_tool_round_trip(self):
        agent = self._agent()
        r = agent.run_turn([], "What do the notes say?")
        self.assertIsNone(r.error, r.error)
        self.assertEqual(r.stop, "answer")
        self.assertEqual(r.answer, "The notes say hello.")
        self.assertEqual(r.round_trips, 2)
        self.assertEqual(r.chat_results[0].finish_reason, "tool_calls")
        self.assertEqual(r.chat_results[0].reasoning, "")         # thinking is off
        self.assertEqual(len(r.tool_calls), 1)
        self.assertEqual((r.tool_calls[0]["tool"], r.tool_calls[0]["args"]), ("read", {"path": "notes.txt"}))
        tool_msg = r.history[2]
        self.assertEqual(tool_msg["role"], "tool")
        self.assertEqual(tool_msg["content"], "     1\thello from the notes")
        self.assertGreater(r.ttft_ms, 0.0)
        self.assertGreater(r.wall_ms, r.ttft_ms)
        # the second request's prompt holds the first one's and more
        self.assertGreater(r.chat_results[1].usage["prompt_tokens"], r.chat_results[0].usage["prompt_tokens"])

    def test_2_round_trip_limit(self):
        agent = self._agent(max_round_trips=2)
        r = agent.run_turn([], "Find hello")
        self.assertIsNone(r.error, r.error)
        self.assertEqual(r.stop, "round_trip_limit")
        self.assertEqual(r.round_trips, 2)
        self.assertEqual([c["tool"] for c in r.tool_calls], ["grep", "grep"])
        self.assertEqual(r.history[2]["content"], "notes.txt:1:hello from the notes")


if __name__ == "__main__":
    unittest.main()
