"""The agent loop: one user turn as a run of real chat requests with tool calls in between.

Agent.build_messages() is the only place a prompt is assembled.  The ahead
prefill (feature S1) and the real request both call it, and both send the
same tool list (Agent.tools) and the same request parameters
(Agent.request_params()), so the prompt the server reads ahead is a byte
prefix of the prompt the real request carries.

Message layout of a turn:

    [system]  the system prompt, verbatim
    ...       the history: earlier user, assistant and tool messages
    [user]    "<workspace_context>\\n" + block + "\\n</workspace_context>\\n\\n" + user text
              when a context block is given (feature S4), else the user text

The block is the first thing in the final user message, so a block that only
grows by appending keeps every earlier byte of the prompt in place.

Agent.run_turn() sends the request with the tools, runs every tool call the
reply makes (through the Toolbox, or from the speculative tool cache when it
holds an entry for the call's key), appends the results and sends the next
request, until a reply makes no tool call or max_round_trips requests have
been sent.  A whole-file ``read`` of a file whose current content already sits
in a ``<workspace_context>`` block of the session (this turn's or an earlier
one's, same sha256 as on disk now) is answered with a one-line pointer to
that copy instead of the content again (Toolbox.context_pointer); it counts as
cached and in ``context_pointer_hits``.

Decoding is greedy with a fixed seed, and thinking is off through the
request's ``chat_template_kwargs`` (the server's openai_to_messages reads
``enable_thinking`` there; serve/frontend.py).
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from specbench.tools import ERROR_PREFIX, READ_TOOLS, is_error

# The system prompt shipped with the harness.
SYSTEM_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "agent_system.md"

# The fixed sampling seed every request carries (greedy decoding makes it a formality, but it is recorded).
DEFAULT_SEED = 1234

# Per-request generation cap when the caller gives none.
DEFAULT_MAX_TOKENS = 1024

# The tags that wrap the predicted-context block.
CONTEXT_OPEN = "<workspace_context>"
CONTEXT_CLOSE = "</workspace_context>"

# Roles a history may hold (the system prompt is added by build_messages, never taken from history).
_HISTORY_ROLES = ("user", "assistant", "tool")

# One file of a context block, as speculate.render_context_block writes it:
#     <file path="src/a.cpp" sha256="<64 hex>">\n<content>[\n]</file>\n
# (a newline is added after content that does not end in one).
_FILE_OPEN_RE = re.compile(r'<file path="([^"\n]+)" sha256="([0-9a-f]{64})">\n')
_FILE_CLOSE = "</file>"


def context_block_files(text) -> dict:
    """{path: sha256} of every file whose FULL content is in the ``<workspace_context>`` block of ``text``.

    ``text`` is a user message's content; only a block at its very start
    counts (Agent.user_content puts it there).  A file counts only when the
    text between its opening tag and a closing ``</file>`` hashes to the
    sha256 the tag names (allowing for the newline the renderer adds), so an
    excerpt, a cut-off file or a file whose content holds a stray ``</file>``
    is never mistaken for the whole file.  Never raises; {} for anything else.
    """
    out: dict = {}
    if not isinstance(text, str) or not text.startswith(CONTEXT_OPEN):
        return out
    end = text.find("\n" + CONTEXT_CLOSE)
    if end < 0:
        return out                                      # an unterminated block: trust none of it
    block = text[len(CONTEXT_OPEN):end + 1]
    for m in _FILE_OPEN_RE.finditer(block):
        path, sha = m.group(1), m.group(2)
        start = m.end()
        # -- try every closing tag after the opener until one gives the named hash ---------
        at = block.find(_FILE_CLOSE, start)
        while at >= 0:
            body = block[start:at]
            data = body.encode("utf-8", errors="surrogatepass")
            if hashlib.sha256(data).hexdigest() == sha or (
                    body.endswith("\n") and hashlib.sha256(data[:-1]).hexdigest() == sha):
                out[path] = sha
                break
            at = block.find(_FILE_CLOSE, at + len(_FILE_CLOSE))
    return out


def loaded_files(messages) -> dict:
    """{path: sha256} of the files fully loaded in the context blocks of every user message in ``messages``.

    A later block wins for a path that appears twice, since it shows the file
    as it was more recently.
    """
    out: dict = {}
    for m in messages if isinstance(messages, list) else []:
        if isinstance(m, dict) and m.get("role") == "user":
            out.update(context_block_files(m.get("content")))
    return out


def load_system_prompt(path=None) -> str:
    """The system prompt text: the file read as UTF-8, line endings made LF, outer whitespace stripped.

    The normalisation makes the prompt the same bytes on every platform and
    whatever the checkout did to line endings.
    """
    p = Path(path) if path is not None else SYSTEM_PROMPT_PATH
    if not p.is_file():
        raise FileNotFoundError(f"system prompt not found: {p}")
    text = p.read_text(encoding="utf-8")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError(f"system prompt is empty: {p}")
    return text


@dataclass
class TurnResult:
    """Everything one user turn produced.

    ``chat_results``  every ChatResult of the turn, in order
    ``tool_calls``    one dict per executed tool call: tool, args, cached, ms
                      (execution, or key + lookup on a cache hit), saved_ms
                      (on a hit: the original execution time minus ms), key,
                      id, round_trip, t_start, t_end (clock seconds),
                      result_bytes, error (True when the result was a refusal)
    ``answer``        the final reply's text
    ``history``       the input history plus this turn's messages (the full
                      user message as sent, assistant replies, tool results)
    ``user_message``  the final user message content as sent
    ``ttft_ms``       enter -> first streamed token of the first request
    ``wall_ms``       enter -> end of the turn (last request, tool work included)
    ``stop``          "answer", "round_trip_limit" or "error"
    ``context_pointer_hits``  read calls answered with a one-line pointer
                      because the file's current content is already in a
                      ``<workspace_context>`` block (Toolbox.context_pointer)
    """

    chat_results: list = field(default_factory=list)
    tool_calls: list = field(default_factory=list)
    answer: str = ""
    history: list = field(default_factory=list)
    user_message: str = ""
    t_enter: float | None = None
    t_end: float | None = None
    ttft_ms: float | None = None
    wall_ms: float | None = None
    stop: str = "answer"
    error: str | None = None
    cache_hits: int = 0
    cache_misses: int = 0
    saved_ms: float = 0.0
    context_pointer_hits: int = 0

    @property
    def round_trips(self) -> int:
        """Requests sent in this turn."""
        return len(self.chat_results)

    @property
    def tool_round_trips(self) -> int:
        """Requests whose reply made tool calls."""
        return sum(1 for r in self.chat_results if getattr(r, "tool_calls", None))

    def tool_call_records(self) -> list:
        """The tool calls in the contract's turns.jsonl shape: {"tool", "args", "cached", "ms"}."""
        return [{"tool": c["tool"], "args": c["args"], "cached": c["cached"], "ms": c["ms"]}
                for c in self.tool_calls]


class Agent:
    """A tool-using agent over one ChatClient and one Toolbox.

    ``client``           a ChatClient (or any object with the same chat())
    ``toolbox``          the Toolbox whose tools the model may call
    ``system_prompt``    the system prompt text (see load_system_prompt())
    ``max_round_trips``  most requests one turn may send
    ``tool_cache``       None, or an object whose get(key) returns a cached
                         entry {"result": str, "ms": float} or None
                         (specbench.tools.ToolCache); consulted for read tools
    ``max_tokens``       generation cap per request
    ``seed``             the fixed sampling seed
    """

    def __init__(self, client, toolbox, system_prompt: str, max_round_trips: int = 8, tool_cache=None,
                 max_tokens: int = DEFAULT_MAX_TOKENS, seed: int = DEFAULT_SEED):
        # -- collaborators ---------------------------------------------------------
        if client is None or not callable(getattr(client, "chat", None)):
            raise ValueError("client: an object with a chat(messages, tools, max_tokens, **params) method")
        for attr in ("call", "key", "schema", "charge", "begin_turn"):
            if not callable(getattr(toolbox, attr, None)):
                raise ValueError(f"toolbox: a specbench.tools.Toolbox (missing {attr}())")
        if tool_cache is not None and not callable(getattr(tool_cache, "get", None)):
            raise ValueError("tool_cache: None or an object with get(key)")
        self.client = client
        self.toolbox = toolbox
        self.tool_cache = tool_cache
        # -- prompt and limits -----------------------------------------------------
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt: the non-empty system prompt text")
        self.system_prompt = system_prompt
        for name, v in (("max_round_trips", max_round_trips), ("max_tokens", max_tokens)):
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise ValueError(f"{name}: a positive integer, not {v!r}")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError(f"seed: an integer, not {seed!r}")
        self.max_round_trips = max_round_trips
        self.max_tokens = max_tokens
        self.seed = seed
        # -- the tool list, fixed for the agent's life (byte-stable prompt prefix) --
        self.tools = toolbox.schema()
        # -- one clock for everything: the client's when it has one ------------------
        clock = getattr(client, "clock", None)
        self.clock = clock if callable(clock) else time.perf_counter

    # =======================================================================
    # Prompt assembly
    # =======================================================================

    def request_params(self) -> dict:
        """The body parameters of every request: cap, greedy decoding, fixed seed, thinking off.

        Pass them unchanged to ChatClient.ahead_prefill() so the ahead body
        equals the real one.
        """
        return {"max_tokens": self.max_tokens, "temperature": 0, "seed": self.seed,
                "chat_template_kwargs": {"enable_thinking": False}}

    @staticmethod
    def user_content(user_text: str, context_block: str = "") -> str:
        """The final user message's content: the wrapped context block first (when given), then the text."""
        if not context_block:
            return user_text
        block = context_block if context_block.endswith("\n") else context_block + "\n"
        return f"{CONTEXT_OPEN}\n{block}{CONTEXT_CLOSE}\n\n{user_text}"

    def build_messages(self, history, user_text, context_block="") -> list:
        """The full message list for a request: system prompt, history, then the user message.

        The only place a prompt is assembled.  The history is deep-copied, so
        later changes to the caller's list cannot reach a message list already
        built.  Raises ValueError on malformed input.
        """
        # -- validate ------------------------------------------------------------
        if history is None:
            history = []
        if not isinstance(history, list):
            raise ValueError("history: a list of chat messages")
        for i, m in enumerate(history):
            if not isinstance(m, dict) or m.get("role") not in _HISTORY_ROLES:
                raise ValueError(f"history[{i}]: expected a message with role user, assistant or tool")
        if not isinstance(user_text, str):
            raise ValueError("user_text: a string")
        if context_block is None:
            context_block = ""
        if not isinstance(context_block, str):
            raise ValueError("context_block: a string")
        # -- assemble ------------------------------------------------------------
        messages = [{"role": "system", "content": self.system_prompt}]
        messages.extend(copy.deepcopy(history))
        messages.append({"role": "user", "content": self.user_content(user_text, context_block)})
        return messages

    # =======================================================================
    # The turn
    # =======================================================================

    def run_turn(self, history, user_text, context_block="", t_enter: float | None = None) -> TurnResult:
        """Run one user turn to its answer (or the round-trip limit); never raises.

        ``t_enter`` is the clock time of the user's enter (on this agent's
        clock, which is the client's); ttft_ms and wall_ms are measured from
        it.  None takes the time of this call.
        """
        if t_enter is None:
            t_enter = self.clock()
        out = TurnResult(t_enter=t_enter)
        # -- the opening message list --------------------------------------------
        try:
            messages = self.build_messages(history, user_text, context_block)
        except ValueError as e:
            out.error, out.stop = f"bad turn input: {e}", "error"
            out.history = copy.deepcopy(history) if isinstance(history, list) else []
            self._finish(out)
            return out
        out.user_message = messages[-1]["content"]
        new_messages = [copy.deepcopy(messages[-1])]
        params = self.request_params()
        max_tokens = params.pop("max_tokens")
        self.toolbox.begin_turn()
        # -- files whose full content a context block of this session already holds ----------
        # (this turn's block and every earlier turn's, from the history); a whole-file read of
        # one that is unchanged on disk is answered with a pointer, not the content again
        loaded = loaded_files(messages)

        # -- request, run tools, repeat -------------------------------------------
        for rt in range(self.max_round_trips):
            try:
                result = self.client.chat(messages, tools=self.tools, max_tokens=max_tokens, **params)
            except Exception as e:  # a client is expected to report, not raise; be safe anyway
                out.error, out.stop = f"client.chat raised {type(e).__name__}: {e}", "error"
                break
            out.chat_results.append(result)
            if getattr(result, "error", None):
                out.error, out.stop = f"request {rt + 1}: {result.error}", "error"
                break
            content = getattr(result, "content", "") or ""
            calls = list(getattr(result, "tool_calls", None) or [])
            # -- no tool call: this is the answer ------------------------------------
            if not calls:
                out.answer = content
                reply = {"role": "assistant", "content": content}
                messages.append(reply)
                new_messages.append(copy.deepcopy(reply))
                out.stop = "answer"
                break
            # -- tool calls: record the assistant message, run each call, append results --
            normalised = [self._normalise_call(c, rt, i) for i, c in enumerate(calls)]
            reply = {"role": "assistant", "content": content,
                     "tool_calls": [{"id": c["id"], "type": "function",
                                     "function": {"name": c["name"], "arguments": c["arguments"]}}
                                    for c in normalised]}
            messages.append(reply)
            new_messages.append(copy.deepcopy(reply))
            for c in normalised:
                text = self._execute(c, rt, out, loaded)
                tool_msg = {"role": "tool", "tool_call_id": c["id"], "content": text}
                messages.append(tool_msg)
                new_messages.append(copy.deepcopy(tool_msg))
            out.answer = content
            if rt == self.max_round_trips - 1:
                out.stop = "round_trip_limit"

        # -- the updated history: what came in plus everything this turn added ------------
        out.history = copy.deepcopy(history) + new_messages
        self._finish(out)
        return out

    def _finish(self, out: TurnResult) -> None:
        """Stamp the end of the turn and derive ttft_ms and wall_ms from the enter time."""
        out.t_end = self.clock()
        out.wall_ms = (out.t_end - out.t_enter) * 1000.0
        first = out.chat_results[0] if out.chat_results else None
        t_first = getattr(first, "t_first", None) if first is not None else None
        out.ttft_ms = (t_first - out.t_enter) * 1000.0 if isinstance(t_first, (int, float)) else None

    @staticmethod
    def _normalise_call(call, rt: int, i: int) -> dict:
        """{"id", "name", "arguments" (JSON text), "args" (dict)} from a streamed tool call of any shape."""
        call = call if isinstance(call, dict) else {}
        fn = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = fn.get("name") if isinstance(fn.get("name"), str) else ""
        raw = fn.get("arguments")
        # -- arguments arrive as JSON text; keep the text for the history, parse it for the tool --
        if isinstance(raw, dict):
            args, text = raw, json.dumps(raw, ensure_ascii=False)
        elif isinstance(raw, str):
            text = raw
            try:
                parsed = json.loads(raw) if raw.strip() else {}
                args = parsed if isinstance(parsed, dict) else {"_raw": raw}
            except ValueError:
                args = {"_raw": raw}
        else:
            args, text = {}, "{}"
        # -- a missing id gets a deterministic one so results pair with their call ---
        cid = call.get("id") if isinstance(call.get("id"), str) and call.get("id") else f"call_{rt}_{i}"
        return {"id": cid, "name": name, "arguments": text, "args": args}

    def _execute(self, c: dict, rt: int, out: TurnResult, loaded: dict | None = None) -> str:
        """Run one tool call (or answer it from a context block or the cache) and record it; returns the text.

        ``loaded``: {path: sha256} of the files fully in a context block of the
        session (loaded_files()).  A whole-file ``read`` of one of them that is
        unchanged on disk gets the toolbox's one-line pointer instead of the
        content; it is recorded as cached and counted in context_pointer_hits.
        """
        name, args = c["name"], c["args"]
        # unparsable arguments go to the toolbox as the raw text, which reports the JSON error
        call_args = args["_raw"] if set(args) == {"_raw"} else args
        t0 = self.clock()
        cached, saved, key = False, None, None
        text = None
        pointer = False
        # -- a read of a file already in the context block: a pointer, not the file again ------
        if name == "read" and loaded and callable(getattr(self.toolbox, "context_pointer", None)):
            try:
                note = self.toolbox.context_pointer(call_args, loaded)
            except Exception:
                note = None
            if isinstance(note, str) and note:
                # The pointer is charged like any read result.  Only a pointer the model actually
                # receives counts as a hit; a budget refusal is recorded as the plain error it is.
                text = self.toolbox.charge(note)
                if not is_error(text):
                    cached = pointer = True
                    out.context_pointer_hits += 1
        # -- a read tool may be answered from the speculative cache -----------------------
        if text is None and self.tool_cache is not None and name in READ_TOOLS:
            key = self.toolbox.key(name, call_args)
            entry = None
            try:
                entry = self.tool_cache.get(key)
            except Exception:
                entry = None
            hit = self._cached_text(entry)
            if hit is not None:
                text = self.toolbox.charge(hit[0])
                cached = True
                out.cache_hits += 1
            else:
                out.cache_misses += 1
        if text is None:
            text = self.toolbox.call(name, call_args)
        t1 = self.clock()
        ms = (t1 - t0) * 1000.0
        if cached and not pointer:
            # A cache hit saved the original execution time; a pointer has no execution to compare with.
            saved = hit[1] - ms if hit[1] is not None else None
            if saved is not None:
                out.saved_ms += saved
        if not isinstance(text, str):
            text = f"{ERROR_PREFIX}the tool returned no text"
        out.tool_calls.append({"tool": name, "args": args, "cached": cached, "ms": ms, "saved_ms": saved,
                               "key": key, "id": c["id"], "round_trip": rt, "t_start": t0, "t_end": t1,
                               "result_bytes": len(text.encode("utf-8")), "error": is_error(text),
                               "context_pointer": pointer})
        return text

    @staticmethod
    def _cached_text(entry):
        """(result text, original ms or None) from a cache entry, or None when it is not usable."""
        if isinstance(entry, str):
            return entry, None
        if isinstance(entry, dict) and isinstance(entry.get("result"), str):
            ms = entry.get("ms")
            ok = isinstance(ms, (int, float)) and not isinstance(ms, bool) and ms >= 0
            return entry["result"], float(ms) if ok else None
        return None
