"""HTTP client for the Basalt server: streaming chat, ahead prefill, raw completions, counters.

Every request the harness sends goes through ChatClient.  It talks plain
HTTP/1.0 over ``http.client`` (the server is a stdlib ThreadingHTTPServer that
ends each Server-Sent-Events stream by closing the connection) and stamps
every event on one monotonic clock, ``time.perf_counter`` by default, so the
typing replay, the request timeline and the power samples line up.

What a streamed chat records (ChatResult):

    t_send      clock time just before the connection is opened
    t_first     arrival of the first chunk that carries generated text
                (content, reasoning or a tool call), not the role-only opener
    token_ms    arrival of every text-carrying chunk, ms since t_send
    chunks      the same chunks with their channel and text, for token counting
    content, reasoning, tool_calls, finish_reason, usage, timings
    server_row  the matching per-request row of GET /metrics (hit_rate,
                pcie_share, prompt_ms, decode_tok_s, ttft_s, reused, ...)
    error       set instead of raising when anything fails

Per-token timeline (how p5_roll32_tok_s is made defensible)
-----------------------------------------------------------
The engine writes one ``T <id>`` line per generated token
(serve/engine/process.py) and the server turns each token into at most one
SSE chunk (serve/api/openai.py, openai_chunks), so chunks are per token, not
per draft window.  With MTP drafting the tokens of one accepted verify window
are written back to back, so their chunks arrive in a burst a few
microseconds apart: the timeline is per token, its gaps are per window.

The match is not exact.  A chunk can carry several tokens (text the parser or
a stop string held back, a multi-byte character split across tokens) and some
tokens carry no chunk at all (``</think>``, tool-call markup, the end-of-turn
token).  ChatClient.count_chunk_tokens() therefore counts the tokens of each
chunk after the fact with the server's own tokenizer (POST /tokenize, which
runs in the server process and never touches the engine): for each channel it
tokenizes the cumulative streamed text after every chunk and takes the
difference, so a chunk's count is the tokens its text adds to everything before
it.  Tokens the stream never showed are reported as ``untimed_tokens`` and left
off the timeline.  results.p5_roll32() then expands each chunk into its tokens
at the chunk's arrival time and takes the 5th percentile of the 32-token
rolling rate.  Counting is a separate call because it costs one /tokenize
request per chunk and must not sit inside a measured turn.
"""
from __future__ import annotations

import http.client
import json
import select
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Callable
from urllib.parse import urlsplit

from specbench import results as _results

# The header the server reads a session from (serve/handler.py SESSION_HEADERS).
SESSION_HEADER = "x-session-id"

CHAT_PATH = "/v1/chat/completions"
RAW_PATH = "/v1/completions"
AHEAD_PATH = "/v1/ahead/prefill"

# How often a cancellable wait looks at its cancel event (ahead_prefill here, the speculative
# streams in speculate.py).  Enter waits for that look before the real request goes out, so the
# step is on the critical path: 2 ms keeps it inside the S1 kill criterion's 5 ms, at the cost of
# a few hundred select() calls per second on one thread while speculative work runs.  It needs the
# 1 ms timer resolution (traces.RealClock) on Windows, which the runners hold through every turn.
CANCEL_POLL_S = 0.002

# Body keys the client owns; a caller's **params may not replace them.
_RESERVED = frozenset({"model", "messages", "stream", "stream_options", "tools", "prompt"})


class ClientError(RuntimeError):
    """A GET helper or token count failed (requests themselves report through ChatResult.error)."""


@dataclass
class ChatResult:
    """Everything one streamed request produced; ``error`` is set instead of raising."""

    path: str = CHAT_PATH
    t_send: float | None = None            # clock seconds, just before connecting
    t_first: float | None = None           # clock seconds, first text-carrying chunk
    t_end: float | None = None             # clock seconds, stream closed
    wall_send: float | None = None         # time.time() at send, for matching the /metrics row
    token_ms: list = field(default_factory=list)     # ms since t_send of each text-carrying chunk
    chunks: list = field(default_factory=list)       # {"ms", "parts": [(channel, text), ...]} per such chunk
    content: str = ""
    reasoning: str = ""
    tool_calls: list = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict | None = None
    timings: dict | None = None
    server_row: dict | None = None
    row_error: str | None = None           # why server_row is missing, when it is
    request_id: str | None = None          # the server's X-Request-Id
    http_status: int | None = None
    error: str | None = None
    chunk_tokens: list | None = None       # tokens per entry of chunks, after count_chunk_tokens()
    untimed_tokens: int | None = None      # completion tokens the stream never showed

    @property
    def ok(self) -> bool:
        """True when the request completed without an error."""
        return self.error is None

    @property
    def ttft_ms(self) -> float | None:
        """Send to first generated text, in ms on the client clock."""
        if self.t_send is None or self.t_first is None:
            return None
        return (self.t_first - self.t_send) * 1000.0

    @property
    def decode_ms(self) -> float | None:
        """First to last text-carrying chunk, in ms on the client clock (None for fewer than two)."""
        if len(self.token_ms) < 2:
            return None
        return self.token_ms[-1] - self.token_ms[0]

    def request_record(self) -> dict:
        """The contract's per-request entry of a turn record (turns.jsonl ``requests[]``).

        Sources, in order of preference: the server's /metrics row (the
        engine's own figures), then the stream's ``usage`` and ``timings``,
        then the client clock.  ``decode_tok_s`` is the engine's decode rate
        when the server reports it (it excludes HTTP and parsing), else the
        client-side rate over the chunk timeline.  ``p5_roll32_tok_s`` needs
        count_chunk_tokens() first and is None until then.
        """
        row = self.server_row or {}
        usage = self.usage or {}
        timings = self.timings or {}

        def as_int(*vals) -> int | None:
            for v in vals:
                if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                    return v
            return None

        def as_num(*vals) -> float | None:
            for v in vals:
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    return float(v)
            return None

        prompt = as_int(usage.get("prompt_tokens"), row.get("prompt_tokens")) or 0
        details = usage.get("prompt_tokens_details") or {}
        reused = as_int(row.get("reused"), details.get("cached_tokens") if isinstance(details, dict) else None,
                        timings.get("cache_n")) or 0
        reused = min(reused, prompt)
        completion = as_int(usage.get("completion_tokens"), row.get("output_tokens"))
        if completion is None:
            completion = len(self.token_ms)
        decode_ms = self.decode_ms
        decode_tok_s = as_num(row.get("decode_tok_s"), timings.get("predicted_per_second"))
        if decode_tok_s is None and decode_ms and completion > 1:
            decode_tok_s = (completion - 1) * 1000.0 / decode_ms
        p5 = None
        if self.chunk_tokens is not None:
            p5 = _results.p5_roll32(self.token_ms, self.chunk_tokens)
        return {"prompt_tokens": prompt, "reused_tokens": reused, "read_tokens": prompt - reused,
                "prompt_ms": as_num(row.get("prompt_ms"), timings.get("prompt_ms")),
                "ttft_ms": self.ttft_ms, "completion_tokens": completion, "decode_ms": decode_ms,
                "decode_tok_s": decode_tok_s, "p5_roll32_tok_s": p5,
                "hit_rate": as_num(row.get("hit_rate")), "pcie_share": as_num(row.get("pcie_share")),
                "token_ms": list(self.token_ms)}


def _error_text(status: int, raw: bytes) -> str:
    """'HTTP <status>: <message>' from an error body, whatever shape it has."""
    text = raw.decode("utf-8", errors="replace").strip()
    try:
        obj = json.loads(text)
        err = obj.get("error") if isinstance(obj, dict) else None
        if isinstance(err, dict) and err.get("message"):
            text = str(err["message"])
        elif isinstance(err, str):
            text = err
    except ValueError:
        pass
    return f"HTTP {status}: {text[:500] or 'no body'}"


class ChatClient:
    """Client for one server and one conversation (session).

    ``base_url`` is ``http://HOST:PORT`` (a trailing ``/v1`` is accepted and
    dropped).  ``session_id`` goes out as the ``x-session-id`` header on every
    chat and ahead request, which pins the conversation to its slot; None
    sends no session.  Timeouts: ``connect_timeout`` for opening the
    connection, ``read_timeout`` for any single wait on the socket (the server
    sends keep-alives at least every few seconds while it works), and
    ``total_timeout`` for a whole request.
    """

    def __init__(self, base_url: str, model: str, session_id: str | None, connect_timeout: float = 10.0,
                 read_timeout: float = 600.0, total_timeout: float = 3600.0,
                 clock: Callable[[], float] = time.perf_counter):
        # -- validate the address ------------------------------------------
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url: expected http://HOST:PORT")
        parts = urlsplit(base_url.strip())
        if parts.scheme != "http" or not parts.hostname:
            raise ValueError(f"base_url: only plain http://HOST:PORT is supported, not {base_url!r}")
        path = parts.path.rstrip("/")
        if path not in ("", "/v1"):
            raise ValueError(f"base_url: unexpected path {parts.path!r} (give http://HOST:PORT)")
        self.host = parts.hostname
        self.port = parts.port or 80
        self.base_url = f"http://{self.host}:{self.port}"
        # -- validate the identity -----------------------------------------
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model: a non-empty model name (the config's alias)")
        self.model = model
        if session_id is not None:
            if not isinstance(session_id, str) or not session_id or len(session_id) > 256 \
                    or any(c in session_id for c in "\r\n\x00"):
                raise ValueError(f"session_id: 1-256 printable characters, not {session_id!r}")
        self.session_id = session_id
        # -- timeouts and clock --------------------------------------------
        for name, v in (("connect_timeout", connect_timeout), ("read_timeout", read_timeout),
                        ("total_timeout", total_timeout)):
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0:
                raise ValueError(f"{name}: a positive number of seconds, not {v!r}")
        self.connect_timeout = float(connect_timeout)
        self.read_timeout = float(read_timeout)
        self.total_timeout = float(total_timeout)
        self.clock = clock

    # =======================================================================
    # Request bodies
    # =======================================================================

    def chat_body(self, messages, tools=None, max_tokens: int = 512, **params) -> dict:
        """The JSON body of a streamed chat request.

        chat() and ahead_prefill() both build their body here, so the ahead
        call carries exactly the body the real request will (the contract
        requires it for the prompt prefix to match token for token).
        """
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages: a non-empty list of chat messages")
        for i, m in enumerate(messages):
            if not isinstance(m, dict) or not isinstance(m.get("role"), str):
                raise ValueError(f"messages[{i}]: expected an object with a role")
        if tools is not None and not isinstance(tools, list):
            raise ValueError("tools: a list of OpenAI tool definitions or None")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise ValueError(f"max_tokens: a positive integer, not {max_tokens!r}")
        clash = sorted(set(params) & _RESERVED)
        if clash:
            raise ValueError(f"params may not set {', '.join(clash)}")
        body = {"model": self.model, "messages": messages, "stream": True,
                "stream_options": {"include_usage": True}, "max_tokens": max_tokens}
        if tools:
            body["tools"] = tools
        body.update(params)
        return body

    # =======================================================================
    # Streaming core
    # =======================================================================

    def _headers(self, session_id: str | None, stream: bool) -> dict:
        """Request headers: JSON body, SSE accept for streams, the session header when there is one."""
        h = {"Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json"}
        if session_id:
            h[SESSION_HEADER] = session_id
        return h

    def _stream(self, path: str, body: dict, session_id: str | None, result: ChatResult,
                on_event: Callable[[dict, float], None]) -> None:
        """POST ``body`` to ``path`` and feed each SSE JSON event to ``on_event(obj, clock_time)``.

        Fills t_send, t_end, http_status, request_id and error on ``result``.
        Never raises for network or server failures; those land in
        ``result.error``.
        """
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.connect_timeout)
        result.wall_send = time.time()
        result.t_send = self.clock()
        done = False
        connected = False
        try:
            # -- connect and send ---------------------------------------------
            conn.connect()
            connected = True
            conn.sock.settimeout(self.read_timeout)
            conn.request("POST", path, body=data, headers=self._headers(session_id, True))
            resp = conn.getresponse()
            result.http_status = resp.status
            result.request_id = resp.getheader("X-Request-Id")
            if resp.status != 200:
                result.error = _error_text(resp.status, resp.read())
                return
            ctype = (resp.getheader("Content-Type") or "").lower()
            if "text/event-stream" not in ctype:
                result.error = f"expected an event stream, got Content-Type {ctype or 'none'}"
                return
            # -- read events until [DONE] or the server closes -----------------
            pending: list[str] = []
            pending_t = None
            while True:
                if self.clock() - result.t_send > self.total_timeout:
                    result.error = f"request exceeded the total timeout of {self.total_timeout:.0f} s"
                    return
                raw = resp.readline()
                now = self.clock()
                if not raw:
                    break                                          # the server closed the stream
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line.startswith(":"):
                    continue                                       # keep-alive comment
                if line.startswith("data:"):
                    if not pending:
                        pending_t = now                            # the event's arrival time
                    pending.append(line[5:].lstrip(" "))
                    continue
                if line != "" or not pending:
                    continue                                       # other fields (event:, id:) are unused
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
                    msg = err.get("message") if isinstance(err, dict) else str(err)
                    result.error = f"server error mid-stream: {msg}"
                    return
                if isinstance(obj, dict):
                    on_event(obj, t_evt)
            if not done:
                result.error = "the stream ended without [DONE] (server closed the connection early)"
        except socket.timeout:
            if connected:
                result.error = f"timed out after {self.read_timeout:.0f} s without data from {self.base_url}{path}"
            else:
                result.error = (f"could not connect to {self.base_url} within {self.connect_timeout:.0f} s "
                                f"(is the server running?)")
        except ConnectionRefusedError:
            result.error = f"connection refused by {self.base_url} (is the server running?)"
        except (OSError, http.client.HTTPException) as e:
            result.error = f"{type(e).__name__} talking to {self.base_url}{path}: {e}"
        finally:
            result.t_end = self.clock()
            try:
                conn.close()
            except OSError:
                pass

    def _note_chunk(self, result: ChatResult, t: float, parts: list) -> None:
        """Record one text-carrying chunk: its arrival (ms since send) and its (channel, text) parts."""
        if not parts:
            return
        if result.t_first is None:
            result.t_first = t
        ms = (t - result.t_send) * 1000.0
        result.token_ms.append(ms)
        result.chunks.append({"ms": ms, "parts": parts})

    # =======================================================================
    # Public requests
    # =======================================================================

    def chat(self, messages, tools=None, max_tokens: int = 512, **params) -> ChatResult:
        """Stream one /v1/chat/completions request and return its ChatResult (never raises).

        ``params`` go into the body as given (temperature, seed, top_k, ...).
        After the stream ends the matching /metrics row is fetched and
        attached as ``server_row``.
        """
        result = ChatResult(path=CHAT_PATH)
        try:
            body = self.chat_body(messages, tools, max_tokens, **params)
        except ValueError as e:
            result.error = f"bad request arguments: {e}"
            return result
        calls: dict[int, dict] = {}

        def on_event(obj: dict, t: float) -> None:
            # usage and timings ride the last chunk
            if isinstance(obj.get("usage"), dict):
                result.usage = obj["usage"]
            if isinstance(obj.get("timings"), dict):
                result.timings = obj["timings"]
            choices = obj.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                return
            ch = choices[0]
            if ch.get("finish_reason"):
                result.finish_reason = ch["finish_reason"]
            delta = ch.get("delta") if isinstance(ch.get("delta"), dict) else {}
            parts = []
            # -- reasoning and visible text ------------------------------------
            r = delta.get("reasoning_content")
            if isinstance(r, str) and r:
                result.reasoning += r
                parts.append(("reasoning", r))
            c = delta.get("content")
            if isinstance(c, str) and c:
                result.content += c
                parts.append(("content", c))
            # -- tool calls arrive in pieces: merge by index ------------------
            for tc in delta.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                idx = tc.get("index") if isinstance(tc.get("index"), int) else len(calls)
                cur = calls.setdefault(idx, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    cur["id"] = tc["id"]
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                name, args = fn.get("name") or "", fn.get("arguments") or ""
                cur["function"]["name"] += name
                cur["function"]["arguments"] += args
                if name or args:
                    parts.append((f"tool:{idx}", name + args))
            self._note_chunk(result, t, parts)

        self._stream(CHAT_PATH, body, self.session_id, result, on_event)
        result.tool_calls = [calls[i] for i in sorted(calls)]
        if result.error is None:
            self._attach_row(result)
        return result

    def raw_complete(self, prompt: str, max_tokens: int, session_id: str | None = None, **params) -> ChatResult:
        """Stream one /v1/completions request (raw prompt, no chat template); never raises.

        Used for throwaway warm-up reads.  ``session_id`` None sends no session
        header (the read does not claim the conversation's slot by name).
        The raw stream reports no usage, so ``usage`` is filled from the
        /metrics row when it is found.
        """
        result = ChatResult(path=RAW_PATH)
        if not isinstance(prompt, str) or not prompt:
            result.error = "bad request arguments: prompt must be a non-empty string"
            return result
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            result.error = f"bad request arguments: max_tokens must be a positive integer, not {max_tokens!r}"
            return result
        clash = sorted(set(params) & _RESERVED)
        if clash:
            result.error = f"bad request arguments: params may not set {', '.join(clash)}"
            return result
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens, "stream": True, **params}

        def on_event(obj: dict, t: float) -> None:
            choices = obj.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                return
            ch = choices[0]
            if ch.get("finish_reason"):
                result.finish_reason = ch["finish_reason"]
            text = ch.get("text")
            if isinstance(text, str) and text:
                result.content += text
                self._note_chunk(result, t, [("content", text)])

        self._stream(RAW_PATH, body, session_id, result, on_event)
        if result.error is None:
            self._attach_row(result)
            row = result.server_row
            if row is not None and result.usage is None:
                p, o = row.get("prompt_tokens"), row.get("output_tokens")
                if isinstance(p, int) and isinstance(o, int):
                    result.usage = {"prompt_tokens": p, "completion_tokens": o, "total_tokens": p + o}
        return result

    def ahead_prefill(self, messages, tools=None, cancel: threading.Event | None = None, **params) -> dict:
        """POST /v1/ahead/prefill with the real request's body and session; returns the server's answer.

        The answer is {"object": "ahead.prefill", "status": "done" | "cancelled"
        | "skipped", "prompt_tokens", "reused_tokens", "read_tokens", "ms"}
        plus ``client_ms`` (wall time seen here).  Special results:

          {"status": "unavailable"}          the server has no such endpoint (404)
          {"status": "cancelled", "client_closed": True, ...}
                                             another thread set ``cancel``: the
                                             waiting call shut and closed the
                                             socket within a few ms, which the
                                             server treats as the client
                                             leaving and ends the read
          {"status": "error", "error": ...}  anything else that went wrong

        ``params`` must match the real chat() call's (including max_tokens) so
        the bodies are identical.  Never raises.
        """
        t0 = self.clock()
        try:
            max_tokens = params.pop("max_tokens", 512)
            body = self.chat_body(messages, tools, max_tokens, **params)
        except ValueError as e:
            return {"status": "error", "error": f"bad request arguments: {e}", "client_ms": 0.0}
        if cancel is not None and not hasattr(cancel, "is_set"):
            return {"status": "error", "error": "cancel must be a threading.Event or None", "client_ms": 0.0}
        if cancel is not None and cancel.is_set():
            return {"status": "cancelled", "client_closed": True, "sent": False, "client_ms": 0.0}

        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.connect_timeout)

        def elapsed() -> float:
            return round((self.clock() - t0) * 1000.0, 3)

        def hang_up() -> None:
            # Shut the connection both ways and close it: the server sees the
            # client leave and ends the read at its next chunk boundary.
            sock = conn.sock
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            try:
                conn.close()
            except OSError:
                pass

        connected = False
        try:
            conn.connect()
            connected = True
            conn.sock.settimeout(self.read_timeout)
            conn.request("POST", AHEAD_PATH, body=data, headers=self._headers(self.session_id, False))
            # Wait for the first byte of the reply in short steps, so a cancel
            # set from another thread closes the socket within CANCEL_POLL_S.  (A
            # blocked recv is not reliably woken by another thread closing the
            # socket on Windows, so the waiting thread does the closing.)
            deadline = self.clock() + self.read_timeout
            while True:
                if cancel is not None and cancel.is_set():
                    hang_up()
                    return {"status": "cancelled", "client_closed": True, "sent": True, "client_ms": elapsed()}
                readable, _, _ = select.select([conn.sock], [], [], CANCEL_POLL_S)
                if readable:
                    break
                if self.clock() > deadline:
                    hang_up()
                    return {"status": "error", "error": f"timed out after {self.read_timeout:.0f} s",
                            "client_ms": elapsed()}
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status == 404:
                return {"status": "unavailable"}
            if resp.status != 200:
                return {"status": "error", "error": _error_text(resp.status, raw), "client_ms": elapsed()}
            try:
                obj = json.loads(raw.decode("utf-8", errors="replace"))
            except ValueError:
                return {"status": "error", "error": f"reply is not JSON: {raw[:200]!r}", "client_ms": elapsed()}
            if not isinstance(obj, dict) or obj.get("status") not in ("done", "cancelled", "skipped"):
                return {"status": "error", "error": f"unexpected reply: {str(obj)[:300]}", "client_ms": elapsed()}
            obj["client_ms"] = elapsed()
            return obj
        except socket.timeout:
            what = "without a reply" if connected else "connecting"
            return {"status": "error", "error": f"timed out {what} ({self.base_url}{AHEAD_PATH})",
                    "client_ms": elapsed()}
        except (OSError, http.client.HTTPException, ValueError) as e:
            return {"status": "error", "error": f"{type(e).__name__}: {e}", "client_ms": elapsed()}
        finally:
            try:
                conn.close()
            except OSError:
                pass

    # =======================================================================
    # Counters and tokenizer
    # =======================================================================

    def _get_json(self, path: str, timeout: float = 30.0):
        """GET ``path`` and decode JSON; ClientError with the reason on any failure."""
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            conn.request("GET", path, headers={"Accept": "application/json"})
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise ClientError(f"GET {path}: {_error_text(resp.status, raw)}")
            return json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError as e:
            raise ClientError(f"GET {path}: reply is not JSON ({e})") from None
        except (OSError, http.client.HTTPException) as e:
            raise ClientError(f"GET {self.base_url}{path}: {type(e).__name__}: {e}") from None
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _post_json(self, path: str, body: dict, timeout: float = 30.0):
        """POST a JSON body and decode the JSON reply; ClientError on any failure."""
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            conn.request("POST", path, body=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                         headers=self._headers(None, False))
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise ClientError(f"POST {path}: {_error_text(resp.status, raw)}")
            return json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError as e:
            raise ClientError(f"POST {path}: reply is not JSON ({e})") from None
        except (OSError, http.client.HTTPException) as e:
            raise ClientError(f"POST {self.base_url}{path}: {type(e).__name__}: {e}") from None
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def health(self) -> dict:
        """GET /health: {"status", "loaded", "loading", "percent", "model", "max_context", ...}."""
        obj = self._get_json("/health", timeout=10.0)
        if not isinstance(obj, dict):
            raise ClientError("GET /health: expected an object")
        return obj

    def slots(self) -> list:
        """GET /slots: one row per slot (state, ctx_used, reused, hit {vram, peer, cpu}, ...)."""
        obj = self._get_json("/slots")
        if not isinstance(obj, list):
            raise ClientError("GET /slots: expected a list")
        return obj

    def metrics(self) -> dict:
        """GET /metrics (JSON): engine facts, live state, recent per-request rows, totals, hardware."""
        obj = self._get_json("/metrics")
        if not isinstance(obj, dict):
            raise ClientError("GET /metrics: expected an object")
        return obj

    def tokenize(self, text: str) -> list:
        """POST /tokenize: the model's token ids for ``text`` read as plain text (no special tokens)."""
        if not isinstance(text, str):
            raise ClientError("tokenize: text must be a string")
        obj = self._post_json("/tokenize", {"content": text, "parse_special": False})
        tokens = obj.get("tokens") if isinstance(obj, dict) else None
        if not isinstance(tokens, list):
            raise ClientError("POST /tokenize: reply has no token list")
        return tokens

    def _attach_row(self, result: ChatResult) -> None:
        """Find this request's row among /metrics ``requests`` and attach it (or say why not).

        A row matches on the API path, a start time inside this request's
        window, and, when the stream reported usage, the same prompt and output
        token counts.  The newest match wins.  The server appends the row
        before it sends the last chunk, so it is there once the stream ends.
        """
        try:
            rows = self.metrics().get("requests")
        except ClientError as e:
            result.row_error = str(e)
            return
        if not isinstance(rows, list):
            result.row_error = "GET /metrics has no requests list"
            return
        lo = (result.wall_send or 0.0) - 1.0
        hi = time.time() + 1.0
        usage = result.usage or {}
        best = None
        for r in rows:
            if not isinstance(r, dict) or r.get("path") != result.path:
                continue
            t = r.get("time")
            if not isinstance(t, (int, float)) or not lo <= t <= hi:
                continue
            if isinstance(usage.get("prompt_tokens"), int) and r.get("prompt_tokens") != usage["prompt_tokens"]:
                continue
            if isinstance(usage.get("completion_tokens"), int) and r.get("output_tokens") != usage["completion_tokens"]:
                continue
            if best is None or t > best.get("time", 0):
                best = r
        if best is None:
            result.row_error = "no /metrics row matched this request"
        result.server_row = best

    def count_chunk_tokens(self, result: ChatResult) -> list:
        """Count the tokens each streamed chunk carried, with the server's tokenizer; fills the result.

        For every channel (reasoning, content, each tool call) the cumulative
        streamed text after each chunk is tokenized; a chunk's count is the
        growth of that channel's total.  A tokenization that shrinks when text
        is appended (a merge across the boundary) gives that chunk 0 and the
        later chunks absorb the difference, so per-channel totals stay exact.
        ``untimed_tokens`` is the completion count minus everything placed on
        the timeline.  Raises ClientError when the tokenizer is unreachable.
        """
        if not isinstance(result, ChatResult):
            raise ClientError("count_chunk_tokens: expected a ChatResult")
        text_so_far: dict[str, str] = {}
        assigned: dict[str, int] = {}
        counts: list[int] = []
        for chunk in result.chunks:
            n_chunk = 0
            for channel, text in chunk.get("parts") or []:
                full = text_so_far.get(channel, "") + text
                text_so_far[channel] = full
                total = len(self.tokenize(full))
                add = max(0, total - assigned.get(channel, 0))
                assigned[channel] = assigned.get(channel, 0) + add
                n_chunk += add
            counts.append(n_chunk)
        result.chunk_tokens = counts
        completion = (result.usage or {}).get("completion_tokens")
        if isinstance(completion, int):
            result.untimed_tokens = max(0, completion - sum(counts))
        return counts
