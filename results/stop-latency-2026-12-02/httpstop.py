#!/usr/bin/env python3
"""What a client that hangs up costs the next request, through the real server (HTTP), not the engine's pipe.

    python httpstop.py --out http-after.json [--engine-dir L:/models/basalt-speculative] [--reps 3]

The benchmark's prediction config cancels a predictor request by closing its connection, then sends the real
request at once. Here, per trial:

    1. a chat request settles the conversation (a long system prompt and a short user message)
    2. the "predictor": the same system prompt and a user message E tokens longer, streamed; its connection is
       closed D ms after it was sent, as the harness closes one (shutdown, then close)
    3. the "real" request, sent the moment the connection is closed: the system prompt and a short user message

Measured: from the close to the real request's first streamed token. `control` rows send the real request with no
predictor before it. One cold server on the H1 profile, one card; greedy, a fixed seed.
"""
from __future__ import annotations

import argparse
import http.client
import json
import socket
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "harness"))
from specbench.launcher import Server  # noqa: E402

WORKSPACES = REPO / "fixtures" / "workspaces"
CHARS_PER_TOKEN = 3.6
EXTRA_TOKENS = (500, 1000, 4000)
DELAYS_MS = (40, 300)


def say(*parts) -> None:
    print(" ".join(str(p) for p in parts).encode("ascii", "replace").decode("ascii"), flush=True)


def corpus() -> str:
    parts = []
    for ws in sorted(p.name for p in WORKSPACES.iterdir() if p.is_dir()):
        for f in sorted((WORKSPACES / ws / "tree").rglob("*")):
            if f.is_file() and f.suffix in (".md", ".cpp", ".hpp", ".rs", ".py") and f.stat().st_size < 12000:
                parts.append(f"## {ws}/{f.name}\n" + f.read_text(encoding="utf-8", errors="replace"))
    return "\n\n".join(parts)


class Stream:
    """One streamed chat request on its own connection; `first_s` is when its first token came."""

    def __init__(self, host: str, port: int, model: str, system: str, user: str, max_tokens: int):
        self.body = json.dumps({"model": model, "stream": True, "temperature": 0, "seed": 1, "max_tokens": max_tokens,
                                "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": user}]}).encode("utf-8")
        self.conn = http.client.HTTPConnection(host, port, timeout=300)
        self.first_s = None
        self.error = None
        self.sock = None
        self.done = threading.Event()

    def send(self) -> float:
        self.conn.request("POST", "/v1/chat/completions", body=self.body,
                          headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        # kept here: once the reply's headers are read, http.client hands the socket to the response and the
        # connection object no longer has it, so a hang-up through the connection would close nothing
        self.sock = self.conn.sock
        return time.perf_counter()

    def read(self) -> None:
        """Read the stream to its end; a closed connection ends it quietly."""
        try:
            resp = self.conn.getresponse()
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                delta = (json.loads(line[5:]).get("choices") or [{}])[0].get("delta") or {}
                if self.first_s is None and (delta.get("content") or delta.get("reasoning_content")
                                             or delta.get("reasoning")):
                    self.first_s = time.perf_counter()
        except (OSError, ValueError, http.client.HTTPException) as e:
            self.error = repr(e)
        finally:
            self.done.set()

    def hang_up(self) -> float:
        """Leave as the harness's cancelled stream does: both directions shut, then closed."""
        sock = self.sock
        t = time.perf_counter()
        try:
            if sock is not None:
                sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.conn.close()
        return t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine-dir", default=r"L:\models\basalt-speculative")
    ap.add_argument("--config", default=str(REPO / "configs" / "hw" / "H1.json"))
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    port, model = int(cfg["server"]["port"]), cfg["models"][0]["alias"]

    text = corpus()
    sys_chars = int(3500 * CHARS_PER_TOKEN)
    system = "You are a coding assistant. Project notes follow.\n\n" + text[:sys_chars]
    rest = text[sys_chars:]
    out = {"args": vars(args), "rows": [], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    seq = 0

    def real(label: str) -> Stream:
        nonlocal seq
        seq += 1
        return Stream("127.0.0.1", port, model, system, f"Why is the debounce test flaky? ({label} {seq})", 16)

    def run(s: Stream) -> float:
        t0 = s.send()
        s.read()
        return t0

    with Server(args.engine_dir, args.config, port, HERE / "logs") as server:
        say(f"server up on {server.base_url}")
        for _ in range(2):                      # warm-up: the system prompt is read and checkpointed
            run(real("warm"))
        for rep in range(1, args.reps + 1):
            c = real("control")
            t0 = run(c)
            row = {"rep": rep, "kind": "control", "first_ms": (c.first_s - t0) * 1000.0 if c.first_s else None}
            out["rows"].append(row)
            say(f"[{rep}] control: first token {row['first_ms']:.0f} ms")
            for extra in EXTRA_TOKENS:
                for d in DELAYS_MS:
                    run(real("settle"))
                    seq += 1
                    more = rest[: int(extra * CHARS_PER_TOKEN)]
                    pred = Stream("127.0.0.1", port, model, system,
                                  f"Why is the debounce test flaky? (predictor {seq})\n\nContext:\n{more}", 128)
                    pred.send()
                    reader = threading.Thread(target=pred.read, daemon=True)
                    reader.start()
                    time.sleep(d / 1000.0)
                    r = real("real")
                    t_close = pred.hang_up()
                    r.send()
                    r.read()
                    pred.done.wait(30)
                    row = {"rep": rep, "kind": "stopped", "extra_target": extra, "delay_ms": d,
                           "pred_first_before_close": pred.first_s is not None and pred.first_s < t_close,
                           "enter_ms": (r.first_s - t_close) * 1000.0 if r.first_s else None, "error": r.error}
                    out["rows"].append(row)
                    say(f"[{rep}] +{extra} tokens, hang-up at {d} ms: the real request's first token "
                        f"{row['enter_ms'] if row['enter_ms'] is None else round(row['enter_ms'])} ms after it"
                        + (" (the predictor had answered already)" if row["pred_first_before_close"] else ""))
            Path(args.out).write_text(json.dumps(out, indent=1))
    out["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
    Path(args.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
