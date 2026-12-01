# Sixth probe, unmodified engine: what one agent tool round trip costs, and how
# much of the prompt is reused across the round trip and across turns.
import json
import os
import subprocess
import sys
import time
import http.client
import pathlib

HOST, PORT = "127.0.0.1", 8090
ENGINE = pathlib.Path("L:/models/basalt-baseline")
HERE = pathlib.Path(__file__).resolve().parent
CUDA = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
RUN = sys.argv[1] if len(sys.argv) > 1 else "t0"


def call(method, path, body=None, session=None, timeout=600):
    # One plain HTTP call; returns (status, parsed json or text, seconds).
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    headers = {"Content-Type": "application/json"}
    if session:
        headers["x-session-id"] = session
    data = json.dumps(body).encode("utf-8") if body is not None else None
    t0 = time.perf_counter()
    conn.request(method, path, body=data, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", "replace")
    dt = time.perf_counter() - t0
    conn.close()
    try:
        return resp.status, json.loads(raw), dt
    except Exception:
        return resp.status, raw, dt


def start():
    # One cold server on the default single-slot config.
    env = dict(os.environ)
    env["PATH"] = CUDA + r"\bin\x64;" + CUDA + r"\bin;" + env.get("PATH", "")
    log = open(HERE / "server-probe6.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(ENGINE / "bin" / "basalt.exe"), "serve", "--config", str(HERE / "cfg-p1.json"), "--python", sys.executable],
        cwd=str(ENGINE), env=env, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 300:
        if proc.poll() is not None:
            raise RuntimeError("server exited early")
        try:
            st, h, _ = call("GET", "/health", timeout=3)
            if isinstance(h, dict) and h.get("loaded") is True:
                return proc
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("load timeout")


def stop(proc):
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    time.sleep(4)


def newest_row():
    _, m, _ = call("GET", "/metrics")
    rows = m.get("requests") or []
    return max(rows, key=lambda r: r.get("time", 0)) if rows else {}


KEYS = ("prompt_tokens", "reused", "output_tokens", "prompt_ms", "ttft_s", "decode_tok_s", "hit_rate", "finish")

TOOLS = [
    {"type": "function", "function": {
        "name": "read", "description": "Read a file from the workspace and return its text.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Path relative to the workspace root."}},
                       "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "grep", "description": "Search the workspace for a regular expression and return matching lines.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "glob": {"type": "string"}},
                       "required": ["pattern"]}}},
]

SYSTEM = ("You are a coding assistant working in a local workspace. Use the tools to read files before answering "
          "questions about them. Answer briefly once you have what you need.\n\n"
          + (ENGINE / "docs" / "running.md").read_text(encoding="utf-8")[:9000])

FILE_PATH = "src/program/serve/prefix_anchor.hpp"
FILE_TEXT = (ENGINE / FILE_PATH).read_text(encoding="utf-8", errors="replace")


def chat(session, messages, max_tokens, thinking, tools=True):
    body = {"model": "flash-next", "temperature": 0, "seed": 1, "max_tokens": max_tokens, "messages": messages,
            "chat_template_kwargs": {"enable_thinking": thinking}}
    if tools:
        body["tools"] = TOOLS
    st, out, dt = call("POST", "/v1/chat/completions", body, session=session)
    msg = ((out.get("choices") or [{}])[0].get("message") or {}) if isinstance(out, dict) else {}
    r = newest_row()
    return st, msg, dt, {k: r.get(k) for k in KEYS}


def show(tag, dt, row, msg):
    calls = [(c.get("function") or {}).get("name") + ":" + (c.get("function") or {}).get("arguments", "")[:60] for c in (msg.get("tool_calls") or [])]
    text = (msg.get("content") or "")[:70].replace("\n", " ")
    line = "   [%s] wall_s=%.3f %s calls=%s text=%r" % (tag, dt, json.dumps(row), calls, text)
    print(line.encode("ascii", "replace").decode("ascii"))
    sys.stdout.flush()


def session_run(tag, thinking, inject):
    # One two-turn session. With inject=True the file is already in the first
    # user message, standing in for a correct prediction made ahead of time.
    sess = "agent-%s-%s" % (RUN, tag)
    q1 = "In %s, what does slot_cover return when the prompt is a prefix of what the slot holds? One sentence." % FILE_PATH
    user1 = q1
    if inject:
        user1 = "<workspace_context>\n<file path=\"%s\">\n%s\n</file>\n</workspace_context>\n\n%s" % (FILE_PATH, FILE_TEXT, q1)
    msgs = [{"role": "system", "content": "Tag %s.\n%s" % (sess, SYSTEM)}, {"role": "user", "content": user1}]
    t_turn = time.perf_counter()
    rows = []
    for hop in range(4):
        st, msg, dt, row = chat(sess, msgs, 400, thinking)
        rows.append(row)
        show("%s turn1 req%d" % (tag, hop + 1), dt, row, msg)
        calls = msg.get("tool_calls") or []
        # Pass the assistant message back exactly as received.
        back = {"role": "assistant", "content": msg.get("content") or ""}
        if calls:
            back["tool_calls"] = calls
        if msg.get("reasoning_content"):
            back["reasoning_content"] = msg.get("reasoning_content")
        msgs.append(back)
        if not calls:
            break
        for c in calls:
            name = (c.get("function") or {}).get("name")
            try:
                args = json.loads((c.get("function") or {}).get("arguments") or "{}")
            except Exception:
                args = {}
            if name == "read":
                p = ENGINE / str(args.get("path", ""))
                result = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else "error: no such file"
            else:
                result = "%s:1: (stub grep result for the probe)" % FILE_PATH
            msgs.append({"role": "tool", "tool_call_id": c.get("id"), "content": result})
    wall1 = time.perf_counter() - t_turn
    # Second user turn: how much of the first turn is reused?
    msgs.append({"role": "user", "content": "And what is kRespellMax set to in that file?"})
    st, msg, dt, row = chat(sess, msgs, 200, thinking)
    show("%s turn2 req1" % tag, dt, row, msg)
    return {"tag": tag, "thinking": thinking, "inject": inject, "turn1_wall_s": round(wall1, 3),
            "turn1_requests": rows, "turn2_first": row}


cfg = {"version": 2,
       "models": [{"model": "L:/models/Qwen3.8-FN-Uncensored-NVFP4-DQ6_K.basalt", "alias": "flash-next", "gpu": "1",
                   "max-context": 65536, "kv": "int8"}],
       "engine": {"resident-experts": True, "vram-reserve-mib": 768, "ram-reserve-mib": 4096},
       "server": {"host": HOST, "port": PORT}}
(HERE / "cfg-p1.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")

proc = start()
out = []
try:
    print("file tokens are roughly %d chars / 3.5 = %d" % (len(FILE_TEXT), len(FILE_TEXT) // 3.5))
    session_run("warmup", False, False)
    for rep in range(3):
        for tag, thinking, inject in (("tool", False, False), ("inject", False, True), ("tool-think", True, False)):
            out.append(session_run("%s-%d" % (tag, rep), thinking, inject))
    (HERE / "probe6.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("=== summary: first-turn wall seconds")
    for kind in ("tool", "inject", "tool-think"):
        rs = [x for x in out if x["tag"].rsplit("-", 1)[0] == kind]
        print("   %-11s wall=%s requests=%s turn2_reused=%s of %s" % (
            kind, [x["turn1_wall_s"] for x in rs], [len(x["turn1_requests"]) for x in rs],
            [x["turn2_first"].get("reused") for x in rs], [x["turn2_first"].get("prompt_tokens") for x in rs]))
finally:
    stop(proc)
