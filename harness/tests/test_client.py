"""ChatClient against the engine's mock server (streamed chat, tool call, ahead prefill, raw completion)
and against a small stub server for the ahead prefill reply, the 404 path and cancellation."""
from __future__ import annotations

import json
import shutil
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from specbench import WORK_DIR, results
from specbench.client import ChatClient, ChatResult
from specbench.launcher import Server, _port_open

ENGINE_DIR = Path(r"L:\models\basalt-speculative")
PORT = 18101

# The mock engine answers requests with these scripts in turn (the last one repeats).  The chat
# template opens a thinking block, so text before </think> streams as reasoning.
SCRIPTS = [
    "Let me look.</think>\n\nThe answer is 42.",
    "I will read it.</think>\n\n<tool_call>\n<function=read>\n<parameter=path>\nsrc/x.cpp\n</parameter>\n"
    "</function>\n</tool_call>",
    "raw continuation text",
]
READ_TOOL = [{"type": "function", "function": {
    "name": "read", "description": "Read a file of the workspace.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]


def turn_record(req: dict, answer: str) -> dict:
    """A whole turn record around one request entry, for validating request_record()."""
    return {"run_id": "20261201T120000Z", "hw": "H1", "config": "B0", "rep": 1, "workspace": "cpp",
            "session": "cpp-qa-1", "turn": 0, "typing": "typed", "typing_ms": 0, "ttft_ms": req["ttft_ms"],
            "wall_ms": 1.0, "round_trips": 1, "requests": [req], "tool_calls": [],
            "speculation": results.blank_speculation(), "checks": {"passed": 0, "total": 0, "failed": []},
            "energy_j": None, "answer_sha256": results.answer_digest(answer), "answer": answer}


@unittest.skipUnless((ENGINE_DIR / "serve" / "server.py").is_file(), "engine tree not present")
class MockServerClientTests(unittest.TestCase):
    """One mock server for the class; test names are numbered because the scripts are served in order."""

    @classmethod
    def setUpClass(cls):
        if _port_open(PORT):
            raise unittest.SkipTest(f"port {PORT} is busy")
        (WORK_DIR / "test-tmp").mkdir(parents=True, exist_ok=True)
        cls.tmp = Path(tempfile.mkdtemp(prefix="client-", dir=WORK_DIR / "test-tmp"))
        cls.server = Server(ENGINE_DIR, None, PORT, cls.tmp, mock=True, mock_scripts=SCRIPTS)
        cls.server.start()
        cls.client = ChatClient(cls.server.base_url, "flash-next", "client-test-session")

    @classmethod
    def tearDownClass(cls):
        try:
            cls.server.stop()
        finally:
            shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_1_streamed_chat(self):
        r = self.client.chat([{"role": "user", "content": "What is the answer?"}], max_tokens=200, temperature=0,
                             seed=7)
        self.assertIsNone(r.error, r.error)
        self.assertEqual(r.content, "The answer is 42.")
        self.assertEqual(r.reasoning, "Let me look.")
        self.assertEqual(r.finish_reason, "stop")
        self.assertEqual(r.http_status, 200)
        self.assertTrue(r.request_id and r.request_id.startswith("chatcmpl-"))
        # usage, including the cached-prompt figure the server reports
        self.assertEqual(r.usage["completion_tokens"], 40)
        self.assertIn("cached_tokens", r.usage["prompt_tokens_details"])
        # one arrival per text-carrying chunk, in order, starting at the first token
        self.assertEqual(len(r.token_ms), len(r.chunks))
        self.assertEqual(r.token_ms, sorted(r.token_ms))
        self.assertAlmostEqual(r.ttft_ms, r.token_ms[0])
        self.assertGreater(r.ttft_ms, 0.0)
        self.assertLessEqual(r.t_send, r.t_first)
        self.assertLessEqual(r.t_first, r.t_end)
        # the /metrics row of this very request
        row = r.server_row
        self.assertIsNotNone(row, r.row_error)
        self.assertEqual(row["path"], "/v1/chat/completions")
        self.assertEqual(row["output_tokens"], 40)
        self.assertEqual(row["prompt_tokens"], r.usage["prompt_tokens"])
        for key in ("hit_rate", "pcie_share", "prompt_ms", "decode_tok_s", "ttft_s", "reused"):
            self.assertIn(key, row)
        # tokens per chunk with the server's tokenizer (the mock's is one token per byte)
        counts = self.client.count_chunk_tokens(r)
        self.assertEqual(len(counts), len(r.chunks))
        self.assertEqual(sum(counts), len("Let me look.") + len("The answer is 42."))
        self.assertEqual(r.untimed_tokens, 40 - sum(counts))
        # the per-request entry fits the turn schema
        req = r.request_record()
        self.assertEqual(req["completion_tokens"], 40)
        self.assertEqual(req["read_tokens"], req["prompt_tokens"] - req["reused_tokens"])
        results.validate_turn(turn_record(req, r.content))

    def test_2_tool_call(self):
        # 512 tokens: with a small cap the server's answer room splits the reply into several engine passes,
        # and the mock replays its script from the start on every pass
        r = self.client.chat([{"role": "user", "content": "Open src/x.cpp"}], tools=READ_TOOL, max_tokens=512)
        self.assertIsNone(r.error, r.error)
        self.assertEqual(r.finish_reason, "tool_calls")
        self.assertEqual(len(r.tool_calls), 1)
        call = r.tool_calls[0]
        self.assertEqual(call["function"]["name"], "read")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"path": "src/x.cpp"})
        self.assertTrue(call["id"])
        self.assertTrue(any(ch.startswith("tool:") for c in r.chunks for ch, _ in c["parts"]))
        self.assertIsNotNone(r.server_row, r.row_error)

    def test_3_ahead_prefill_reply(self):
        # The engine tree carries S1, so the mock answers with the contract's ahead.prefill object.  A server
        # without the endpoint is covered by AheadStubTests.test_404_is_unavailable.
        out = self.client.ahead_prefill([{"role": "user", "content": "draft text"}], max_tokens=200)
        if out == {"status": "unavailable"}:
            self.skipTest("this engine tree has no /v1/ahead/prefill")
        self.assertEqual(out["object"], "ahead.prefill")
        self.assertIn(out["status"], ("done", "cancelled", "skipped"))
        # The server holds back the unfinished last word of the draft and a cancelled read stops early, so
        # read_tokens is at most prompt - reused (the contract's N - R is the upper bound, not an identity).
        for key in ("prompt_tokens", "reused_tokens", "read_tokens", "ms"):
            self.assertIn(key, out)
        self.assertGreaterEqual(out["read_tokens"], 0)
        self.assertLessEqual(out["read_tokens"], out["prompt_tokens"] - out["reused_tokens"])
        self.assertGreaterEqual(out["client_ms"], 0.0)

    def test_4_raw_completion(self):
        r = self.client.raw_complete("Once upon a time", 64)
        self.assertIsNone(r.error, r.error)
        self.assertEqual(r.content, "raw continuation text")
        self.assertEqual(r.path, "/v1/completions")
        self.assertIsNotNone(r.server_row, r.row_error)
        self.assertEqual(r.usage["completion_tokens"], r.server_row["output_tokens"])

    def test_5_counters(self):
        h = self.client.health()
        self.assertTrue(h["loaded"])
        self.assertIsInstance(self.client.slots(), list)
        m = self.client.metrics()
        self.assertIsInstance(m["requests"], list)
        self.assertGreaterEqual(len(m["requests"]), 3)
        self.assertEqual(self.client.tokenize("ab"), [97, 98])

    def test_6_server_side_errors_come_back_as_results(self):
        r = self.client.chat([{"role": "user", "content": "hi"}], max_tokens=10, temperature=-1)
        self.assertIsInstance(r, ChatResult)
        self.assertIn("HTTP 400", r.error)
        self.assertIn("temperature", r.error)


class OfflineClientTests(unittest.TestCase):
    def test_refused_connection_is_an_error_result(self):
        c = ChatClient("http://127.0.0.1:9", "m", "s", connect_timeout=2)
        r = c.chat([{"role": "user", "content": "hi"}])
        # Windows retries a refused localhost connect for about two seconds, so either message is right
        self.assertTrue("refused" in r.error or "could not connect" in r.error, r.error)
        self.assertEqual(r.token_ms, [])
        out = c.ahead_prefill([{"role": "user", "content": "hi"}])
        self.assertEqual(out["status"], "error")
        err = c.raw_complete("p", 5).error
        self.assertTrue("refused" in err or "could not connect" in err, err)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            ChatClient("https://127.0.0.1:1", "m", "s")
        with self.assertRaises(ValueError):
            ChatClient("http://127.0.0.1:1", "", "s")
        with self.assertRaises(ValueError):
            ChatClient("http://127.0.0.1:1", "m", "bad\nsession")
        c = ChatClient("http://127.0.0.1:1/v1", "m", None)
        self.assertEqual(c.base_url, "http://127.0.0.1:1")
        self.assertIn("bad request arguments", c.chat([]).error)
        self.assertIn("bad request arguments", c.chat([{"role": "user", "content": "x"}], stream=False).error)
        self.assertIn("bad request arguments", c.raw_complete("", 5).error)
        self.assertEqual(c.ahead_prefill([])["status"], "error")

    def test_chat_and_ahead_bodies_are_identical(self):
        c = ChatClient("http://127.0.0.1:1", "flash-next", "s")
        msgs = [{"role": "user", "content": "draft"}]
        self.assertEqual(c.chat_body(msgs, READ_TOOL, 300, temperature=0, seed=1),
                         c.chat_body(msgs, READ_TOOL, 300, seed=1, temperature=0))


class _StubAhead(BaseHTTPRequestHandler):
    """Answers /v1/ahead/prefill after ``delay`` seconds, recording what it was sent."""

    protocol_version = "HTTP/1.0"
    delay = 0.0
    missing = False                                         # True: behave like a server without S1 (404)
    seen: list = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        type(self).seen.append({"path": self.path, "session": self.headers.get("x-session-id"), "body": body,
                                "project": self.headers.get("x-basalt-project")})
        # -- a server without the endpoint answers 404 with the OpenAI error shape --
        if type(self).missing:
            err = json.dumps({"error": {"message": "not found", "type": "invalid_request_error"}}).encode()
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return
        time.sleep(type(self).delay)
        out = json.dumps({"object": "ahead.prefill", "status": "done", "prompt_tokens": 120, "reused_tokens": 100,
                          "read_tokens": 20, "ms": 12.5}).encode()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
        except OSError:
            pass                                            # the client hung up: that is the point


class AheadStubTests(unittest.TestCase):
    def setUp(self):
        _StubAhead.seen = []
        _StubAhead.missing = False
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _StubAhead)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.client = ChatClient(f"http://127.0.0.1:{self.httpd.server_address[1]}", "flash-next", "sess-1")

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_done_reply_and_same_body_as_chat(self):
        _StubAhead.delay = 0.0
        msgs = [{"role": "user", "content": "half a dra"}]
        out = self.client.ahead_prefill(msgs, tools=READ_TOOL, max_tokens=300, temperature=0)
        self.assertEqual(out["status"], "done")
        self.assertEqual(out["read_tokens"], 20)
        self.assertGreaterEqual(out["client_ms"], 0.0)
        seen = _StubAhead.seen[0]
        self.assertEqual(seen["path"], "/v1/ahead/prefill")
        self.assertEqual(seen["session"], "sess-1")
        self.assertEqual(seen["body"], self.client.chat_body(msgs, READ_TOOL, 300, temperature=0))

    def test_404_is_unavailable(self):
        # S1 is reported as unavailable, never as a failure, when the server lacks the endpoint
        _StubAhead.missing = True
        out = self.client.ahead_prefill([{"role": "user", "content": "draft"}], max_tokens=200)
        self.assertEqual(out, {"status": "unavailable"})
        self.assertEqual(_StubAhead.seen[0]["path"], "/v1/ahead/prefill")

    def test_cancel_closes_the_socket(self):
        _StubAhead.delay = 3.0
        cancel = threading.Event()
        threading.Timer(0.3, cancel.set).start()
        t0 = time.perf_counter()
        out = self.client.ahead_prefill([{"role": "user", "content": "draft"}], cancel=cancel)
        took = time.perf_counter() - t0
        self.assertEqual(out["status"], "cancelled")
        self.assertTrue(out["client_closed"])
        self.assertLess(took, 2.0)
        # an event that is already set sends nothing
        out = self.client.ahead_prefill([{"role": "user", "content": "draft"}], cancel=cancel)
        self.assertEqual(out, {"status": "cancelled", "client_closed": True, "sent": False, "client_ms": 0.0})

    def test_project_header_on_ahead_reads(self):
        self.client.project = "L:/work/ws"
        self.client.ahead_prefill([{"role": "user", "content": "draft"}], max_tokens=200)
        self.assertEqual(_StubAhead.seen[0]["project"], "L:/work/ws")
        # none without a project
        self.client.project = None
        self.client.ahead_prefill([{"role": "user", "content": "draft"}], max_tokens=200)
        self.assertIsNone(_StubAhead.seen[1]["project"])


class _StubIndex(BaseHTTPRequestHandler):
    """The expert index's routes as serve/handler.py answers them: /v1/project/open (after ``delay`` seconds),
    /v1/project/index (POST 202, GET the run's progress), a 400 when ``refuse``."""

    protocol_version = "HTTP/1.0"
    delay = 0.0
    refuse = False
    polls = 0                                               # GETs answered "reading" before "done"
    seen: list = []

    def log_message(self, *args):
        pass

    def _send(self, status: int, obj: dict) -> None:
        out = json.dumps(obj).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
        except OSError:
            pass                                            # the client hung up

    def _run(self, state: str) -> dict:
        return {"object": "project.index", "root": "L:/work/ws", "state": state, "done": 4, "total": 4,
                "skipped": 1, "unchanged": 0, "removed": 0, "tokens": 900, "gen": 0, "elapsed_s": 2.5,
                "eta_s": None, "files": 3, "bytes": 4096}

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        type(self).seen.append({"method": "POST", "path": self.path, "body": body,
                                "project": self.headers.get("x-basalt-project")})
        if type(self).refuse:
            self._send(400, {"error": {"type": "invalid_request_error",
                                       "message": "the expert index is off for this model"}})
        elif self.path == "/v1/project/open":
            time.sleep(type(self).delay)
            self._send(200, {"object": "project", "root": body["path"], "indexed_files": 3, "status": "placed",
                             "moved": 12, "kept": 4, "wanted": 16, "ms": 8.5, "paths": [], "stopped": 0})
        else:
            self._send(202, {"status": "started", **self._run("reading")})

    def do_GET(self):
        type(self).seen.append({"method": "GET", "path": self.path})
        type(self).polls -= 1
        self._send(200, self._run("reading" if type(self).polls >= 0 else "done"))


class ExpertIndexStubTests(unittest.TestCase):
    def setUp(self):
        _StubIndex.seen, _StubIndex.refuse, _StubIndex.delay, _StubIndex.polls = [], False, 0.0, 0
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _StubIndex)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.client = ChatClient(f"http://127.0.0.1:{self.httpd.server_address[1]}", "flash-next", "sess-1")

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_project_open_reply(self):
        out = self.client.project_open("L:/work/ws")
        self.assertEqual((out["status"], out["moved"], out["ms"]), ("placed", 12, 8.5))
        self.assertGreaterEqual(out["client_ms"], 0.0)
        self.assertEqual(_StubIndex.seen[0]["path"], "/v1/project/open")
        self.assertEqual(_StubIndex.seen[0]["body"], {"path": "L:/work/ws"})

    def test_refusal_is_unavailable(self):
        _StubIndex.refuse = True
        out = self.client.project_open("L:/work/ws")
        self.assertEqual(out["status"], "unavailable")
        self.assertIn("expert index is off", out["error"])
        from specbench.client import ClientError
        with self.assertRaises(ClientError):
            self.client.project_index("L:/work/ws")

    def test_project_open_cancel_hangs_up(self):
        _StubIndex.delay = 3.0
        cancel = threading.Event()
        threading.Timer(0.3, cancel.set).start()
        t0 = time.perf_counter()
        out = self.client.project_open("L:/work/ws", cancel=cancel)
        self.assertEqual(out["status"], "cancelled")
        self.assertLess(time.perf_counter() - t0, 2.0)
        for bad in ("", None, 5):
            self.assertEqual(self.client.project_open(bad)["status"], "error")

    def test_indexer_start_and_progress(self):
        _StubIndex.polls = 1
        run = self.client.project_index("L:/work/ws", max_files=50)
        self.assertEqual((run["status"], run["state"]), ("started", "reading"))
        self.assertEqual(_StubIndex.seen[0]["body"], {"path": "L:/work/ws", "max_files": 50})
        self.assertEqual(self.client.project_index_status("L:/work/ws")["state"], "reading")
        st = self.client.project_index_status("L:/work/ws")
        self.assertEqual((st["state"], st["tokens"], st["done"]), ("done", 900, 4))
        self.assertEqual(_StubIndex.seen[1]["path"], "/v1/project/index?path=L%3A%2Fwork%2Fws")
        from specbench.client import ClientError
        with self.assertRaises(ClientError):
            self.client.project_index("L:/work/ws", max_files=0)

    def test_project_must_be_one_printable_ascii_line(self):
        for bad in ("a\nb", "", "x" * 5000, "C:/Users/\u00e9t\u00e9"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                ChatClient("http://127.0.0.1:1", "m", "s", project=bad)
        self.assertEqual(ChatClient("http://127.0.0.1:1", "m", "s", project="L:/w").project, "L:/w")


if __name__ == "__main__":
    unittest.main()
