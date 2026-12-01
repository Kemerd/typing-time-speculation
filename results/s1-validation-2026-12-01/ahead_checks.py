#!/usr/bin/env python3
"""Real-server checks of POST /v1/ahead/prefill (cases a-h), against a cold server on port 8091.

    python ahead_checks.py --engine L:\\models\\basalt-speculative --out raw-before.json [--cases abcdefgh] [--reps 3]

Starts `<engine>\\bin\\basalt.exe serve --config <config> --python <this python>` with the CUDA 13.5 folders first on
PATH, waits for /health to say loaded, runs the cases, writes every raw record to --out, and stops the whole process
tree (unload, then taskkill /T) before it exits, checking the port is closed. stdlib only; ASCII console output.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = 8091
CUDA = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
MODEL = "flash-next"
SYSTEM_TOKENS = 5500
PASTE_TOKENS = 6000
INSTRUCTION = "Summarise the pasted text above in three short bullet points for a new contributor."
INSTRUCTION_CUT = "Summarise the pasted text above in three short bullet points for a new contrib"
REWRITTEN = "List the five most important names defined in the pasted text, one per line, with no commentary."
TYPED = ("Could you look at the pasted notes and explain, in plain words and without jargon, why the server "
         "might read the chat ahead while someone is still typing, what it saves, what it costs, and when to skip "
         "it entirely")
LOG_LOCK = threading.Lock()


def say(*parts) -> None:
    """ASCII-only console line (the console is cp1252)."""
    text = " ".join(str(p) for p in parts)
    with LOG_LOCK:
        print(text.encode("ascii", "replace").decode("ascii"), flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------------------------------------------------
def http_json(method: str, path: str, body=None, session: str | None = None, timeout: float = 600.0):
    """One request; (status, parsed JSON or text, client seconds)."""
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    headers = {"Content-Type": "application/json"}
    if session:
        headers["x-session-id"] = session
    data = json.dumps(body).encode("utf-8") if body is not None else None
    t0 = time.perf_counter()
    try:
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        dt = time.perf_counter() - t0
        try:
            return resp.status, json.loads(raw.decode("utf-8")), dt
        except ValueError:
            return resp.status, raw.decode("utf-8", "replace"), dt
    finally:
        conn.close()


def chat_body(messages, max_tokens: int, stream: bool) -> dict:
    return {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "seed": 1,
            "stream": stream, "chat_template_kwargs": {"enable_thinking": False}}


def ahead(messages, session: str) -> dict:
    """POST /v1/ahead/prefill; the reply plus the client's time."""
    t_send = time.perf_counter()
    status, reply, dt = http_json("POST", "/v1/ahead/prefill", chat_body(messages, 16, False), session)
    return {"http": status, "reply": reply, "client_s": round(dt, 4), "t_send": t_send}


def ahead_on_socket(messages, session: str):
    """POST /v1/ahead/prefill on a raw socket the caller closes to hang up (a client aborting its call on send)."""
    body = json.dumps(chat_body(messages, 16, False)).encode("utf-8")
    s = socket.create_connection(("127.0.0.1", PORT))
    t_send = time.perf_counter()
    s.sendall(("POST /v1/ahead/prefill HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
               f"x-session-id: {session}\r\nContent-Length: {len(body)}\r\n\r\n").encode("ascii") + body)
    return s, t_send


def chat(messages, session: str, max_tokens: int = 16, t_ref: float | None = None) -> dict:
    """A streamed chat request: client time to the first generated text and to the end, plus the reply text."""
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=900)
    body = json.dumps(chat_body(messages, max_tokens, True)).encode("utf-8")
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body=body,
                 headers={"Content-Type": "application/json", "x-session-id": session})
    resp = conn.getresponse()
    first, text, usage = None, [], None
    if resp.status != 200:
        raw = resp.read().decode("utf-8", "replace")
        conn.close()
        return {"http": resp.status, "error": raw, "t_send": t0}
    while True:
        line = resp.readline()
        if not line:
            break
        line = line.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            obj = json.loads(payload)
        except ValueError:
            continue
        if obj.get("usage"):
            usage = obj["usage"]
        for ch in obj.get("choices") or []:
            d = ch.get("delta") or {}
            piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
            if piece:
                if first is None:
                    first = time.perf_counter()
                text.append(piece)
    end = time.perf_counter()
    conn.close()
    return {"http": 200, "t_send": t0, "client_ttft_s": round(first - t0, 4) if first else None,
            "client_total_s": round(end - t0, 4), "text": "".join(text), "usage": usage,
            "metrics": newest_row()}


def newest_row() -> dict | None:
    """The newest per-request row of GET /metrics (by its "time" field)."""
    for _ in range(20):
        status, m, _ = http_json("GET", "/metrics")
        rows = (m or {}).get("requests") if isinstance(m, dict) else None
        if rows:
            row = max(rows, key=lambda r: r.get("time") or 0)
            return {k: row.get(k) for k in ("time", "prompt_tokens", "reused", "prompt_ms", "ttft_s",
                                             "decode_tok_s", "hit_rate", "finish", "completion_tokens")}
        time.sleep(0.1)
    return None


def count_tokens(text: str) -> int:
    status, r, _ = http_json("POST", "/tokenize", {"content": text, "parse_special": False})
    return len(r["tokens"])


# ----------------------------------------------------------------------------------------------------------------------
# Server lifetime
# ----------------------------------------------------------------------------------------------------------------------
def port_open() -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def write_config(path: Path) -> None:
    cfg = {"version": 2,
           "models": [{"model": "L:/models/Qwen3.8-FN-Uncensored-NVFP4-DQ6_K.basalt", "alias": MODEL, "gpu": "1",
                       "max-context": 65536, "kv": "int8"}],
           "engine": {"resident-experts": True, "vram-reserve-mib": 768, "ram-reserve-mib": 4096},
           "server": {"host": "127.0.0.1", "port": PORT, "totals-file": "none"}}
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def start_server(engine: Path, config: Path, log: Path) -> subprocess.Popen:
    if port_open():
        raise RuntimeError(f"port {PORT} is already in use")
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([CUDA + r"\bin\x64", CUDA + r"\bin", env.get("PATH", "")])
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [str(engine / "bin" / "basalt.exe"), "serve", "--config", str(config), "--python", sys.executable]
    say("start:", " ".join(cmd))
    fh = open(log, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env,
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    t0 = time.perf_counter()
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}; see {log}")
        if time.perf_counter() - t0 > 600:
            raise RuntimeError("server not loaded after 600 s")
        try:
            status, h, _ = http_json("GET", "/health", timeout=5)
            if status == 200 and isinstance(h, dict) and h.get("loaded"):
                break
        except OSError:
            pass
        time.sleep(1.0)
    say(f"loaded after {time.perf_counter() - t0:.1f} s")
    return proc


def stop_server(proc: subprocess.Popen) -> None:
    try:
        http_json("POST", "/unload", {}, timeout=60)
    except Exception as e:                       # the kill below ends it anyway
        say("unload failed:", repr(e))
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        say("launcher still alive after taskkill")
    end = time.time() + 30
    while port_open() and time.time() < end:
        time.sleep(0.5)
    say("port", PORT, "open" if port_open() else "closed")


# ----------------------------------------------------------------------------------------------------------------------
# Texts
# ----------------------------------------------------------------------------------------------------------------------
def fit_lines(lines: list[str], target: int) -> str:
    """The longest start of `lines` whose text is at most `target` tokens (binary search over /tokenize)."""
    lo, hi = 1, len(lines)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_tokens("".join(lines[:mid])) <= target:
            lo = mid
        else:
            hi = mid - 1
    return "".join(lines[:lo])


def build_texts(engine: Path) -> dict:
    docs = engine / "docs"
    sys_lines = (docs / "running.md").read_text(encoding="utf-8").splitlines(keepends=True) + \
        (docs / "configuration" / "index.md").read_text(encoding="utf-8").splitlines(keepends=True)
    paste_lines = (docs / "architecture" / "batching.md").read_text(encoding="utf-8").splitlines(keepends=True) + \
        (docs / "architecture" / "multi-gpu.md").read_text(encoding="utf-8").splitlines(keepends=True)
    code = (engine / "serve" / "service.py").read_text(encoding="utf-8").splitlines(keepends=True)
    # the paste with literal control-token text: the module head (REASONING_CLOSE's "</think>") on, then the image
    # pad note ("<|vision_start|>")
    code_lines = code[30:]
    system_body = fit_lines(sys_lines, SYSTEM_TOKENS)
    paste = fit_lines(paste_lines, PASTE_TOKENS)
    tail = "".join(code[1470:1480])
    code_paste = fit_lines(code_lines, PASTE_TOKENS - count_tokens(tail)) + tail
    out = {"system_body": system_body, "paste": paste, "code_paste": code_paste}
    out["counts"] = {k: count_tokens(v) for k, v in out.items()}
    out["code_literals"] = [s for s in ("</think>", "<|vision_start|>", "<think>", "<|im_end|>") if s in code_paste]
    return out


def system(tag: str, body: str) -> dict:
    return {"role": "system", "content": f"Run tag {tag}. You are a careful assistant for an inference engine "
                                         f"project. Reference material follows.\n\n{body}"}


def user(text: str) -> dict:
    return {"role": "user", "content": text}


# ----------------------------------------------------------------------------------------------------------------------
# Cases
# ----------------------------------------------------------------------------------------------------------------------
class Runner:
    def __init__(self, texts: dict, reps: int, prefix: str):
        self.t, self.reps, self.prefix = texts, reps, prefix
        self.n = 0

    def tag(self, case: str, rep: int) -> str:
        self.n += 1
        return f"{self.prefix}-{case}{rep}-{self.n}-{time.time_ns() % 1000000007}"

    def msg(self, tag, body):
        return [system(tag, self.t["system_body"]), user(body)]

    def paste_then_instruct(self, case: str, paste: str) -> list[dict]:
        """(a)/(b): baseline, then ahead (cut mid-word near the end of the instruction) and the real request."""
        out = []
        full, draft = paste + "\n\n" + INSTRUCTION, paste + "\n\n" + INSTRUCTION_CUT
        for rep in range(self.reps):
            tag = self.tag(case + "base", rep)
            base = chat(self.msg(tag, full), tag)
            tag = self.tag(case + "ahead", rep)
            a = ahead(self.msg(tag, draft), tag)
            real = chat(self.msg(tag, full), tag)
            rec = {"case": case, "rep": rep, "baseline": base, "ahead": a, "real": real}
            say(f"[{case}] rep {rep}: base reused={base['metrics']['reused']} prompt_ms={base['metrics']['prompt_ms']}"
                f" ttft={base['client_ttft_s']} | ahead {a['reply']} | real reused={real['metrics']['reused']} "
                f"prompt_ms={real['metrics']['prompt_ms']} ttft={real['client_ttft_s']}")
            out.append(rec)
        return out

    def case_a(self):
        return self.paste_then_instruct("a", self.t["paste"])

    def case_b(self):
        return self.paste_then_instruct("b", self.t["code_paste"])

    def case_c(self):
        out = []
        paste = self.t["paste"]
        draft, rewritten = paste + "\n\n" + INSTRUCTION_CUT, paste + "\n\n" + REWRITTEN
        for rep in range(self.reps):
            tag = self.tag("c", rep)
            a = ahead(self.msg(tag, draft), tag)
            real = chat(self.msg(tag, rewritten), tag)
            # control: the same system prompt read first (an empty draft), then the rewritten message alone
            tag2 = self.tag("cctl", rep)
            a2 = ahead(self.msg(tag2, ""), tag2)
            ctl = chat(self.msg(tag2, rewritten), tag2)
            say(f"[c] rep {rep}: ahead {a['reply']} | real reused={real['metrics']['reused']} prompt_ms="
                f"{real['metrics']['prompt_ms']} ttft={real['client_ttft_s']} | ctl reused={ctl['metrics']['reused']}"
                f" prompt_ms={ctl['metrics']['prompt_ms']} ttft={ctl['client_ttft_s']}")
            out.append({"case": "c", "rep": rep, "ahead": a, "real": real, "control_ahead": a2, "control": ctl})
        return out

    def case_d(self):
        out = []
        words = TYPED.split()
        assert len(words) == 40, len(words)
        for rep in range(self.reps):
            tag = self.tag("d", rep)
            calls = []
            for k in range(4, 40, 4):
                nxt = words[k]
                draft = " ".join(words[:k]) + " " + nxt[:max(1, len(nxt) // 2)]
                calls.append({"words": k, "draft_tail": draft[-24:], **ahead(self.msg(tag, draft), tag)})
            real = chat(self.msg(tag, TYPED + "?"), tag)
            ok, prev_end = True, None
            for c in calls:
                r = c["reply"]
                if prev_end is not None:
                    c["extends_previous"] = r["reused_tokens"] >= prev_end
                    ok = ok and c["extends_previous"]
                prev_end = r["reused_tokens"] + r["read_tokens"]
            say(f"[d] rep {rep}: " + " ".join(f"{c['reply']['reused_tokens']}+{c['reply']['read_tokens']}"
                                               f"/{c['reply']['ms']}ms" for c in calls)
                + f" | real reused={real['metrics']['reused']} prompt_ms={real['metrics']['prompt_ms']} all_extend={ok}")
            out.append({"case": "d", "rep": rep, "calls": calls, "real": real, "all_extend": ok})
        return out

    def case_e(self):
        out = []
        draft = self.t["paste"] + "\n\n" + INSTRUCTION_CUT
        for rep in range(self.reps):
            tag = self.tag("e", rep)
            a1 = ahead(self.msg(tag, draft), tag)
            a2 = ahead(self.msg(tag, draft), tag)
            say(f"[e] rep {rep}: first {a1['reply']} | second {a2['reply']}")
            out.append({"case": "e", "rep": rep, "first": a1, "second": a2})
        return out

    def case_f(self):
        out = []
        for rep in range(self.reps):
            tag = self.tag("f", rep)
            a = ahead(self.msg(tag, ""), tag)
            space = None
            if a["http"] != 200 or a["reply"].get("status") not in ("done",):
                space = ahead(self.msg(tag, " "), tag)
            real = chat(self.msg(tag, INSTRUCTION.replace("pasted text above", "reference material")), tag)
            say(f"[f] rep {rep}: empty {a['http']} {a['reply']} | space {space and space['reply']} | real reused="
                f"{real['metrics']['reused']} prompt_ms={real['metrics']['prompt_ms']} ttft={real['client_ttft_s']}")
            out.append({"case": "f", "rep": rep, "empty": a, "space": space, "real": real})
        return out

    def case_g(self):
        out = []
        paste = self.t["paste"]
        d = paste + "\n\nSummarise the pasted text above in thr"
        d2 = d + "ee short bullet points for a new contri"
        final = d2 + "butor."
        for rep in range(self.reps):
            tag = self.tag("g", rep)
            a1 = ahead(self.msg(tag, d), tag)
            side = chat(self.msg(tag, d + " Before that, say in one sentence what the text is about."), tag, 64)
            a2 = ahead(self.msg(tag, d2), tag)
            real = chat(self.msg(tag, final), tag)
            say(f"[g] rep {rep}: D {a1['reply']} | side reused={side['metrics']['reused']} prompt_ms="
                f"{side['metrics']['prompt_ms']} gen={(side.get('usage') or {}).get('completion_tokens')} | D2 {a2['reply']} | "
                f"real reused={real['metrics']['reused']} prompt_ms={real['metrics']['prompt_ms']}")
            out.append({"case": "g", "rep": rep, "draft": a1, "side": side, "draft2": a2, "real": real})
        return out

    def case_h(self):
        out = []
        paste = self.t["paste"]
        for kind in ("extends", "diverges", "hangup"):
            for rep in range(self.reps):
                tag = self.tag("h" + kind[0], rep)
                if kind == "hangup":
                    # extends, but the ahead call's client hangs up 0.25 s after the real request is sent
                    sock, t_ahead = ahead_on_socket(self.msg(tag, paste), tag)
                    time.sleep(0.05)
                    got = {}
                    rt = threading.Thread(target=lambda: got.update(chat(self.msg(tag, paste + "\n\n" + INSTRUCTION),
                                                                         tag)))
                    rt.start()
                    time.sleep(0.25)
                    sock.close()
                    t_close = time.perf_counter()
                    rt.join()
                    real = got
                    gap = round(real["t_send"] - t_ahead, 4)
                    say(f"[h-{kind}] rep {rep}: gap={gap}s closed_after_real={t_close - real['t_send']:.3f}s | real "
                        f"reused={real['metrics']['reused']} prompt_ms={real['metrics']['prompt_ms']} "
                        f"ttft={real['client_ttft_s']} total={real['client_total_s']}")
                    out.append({"case": "h", "kind": kind, "rep": rep, "ahead": {"t_send": t_ahead, "reply": None},
                                "closed_after_real_s": round(t_close - real["t_send"], 4), "real": real, "gap_s": gap})
                    continue
                holder = {}
                th = threading.Thread(target=lambda: holder.update(ahead(self.msg(tag, paste), tag)))
                th.start()
                time.sleep(0.05)
                if kind == "extends":
                    real = chat(self.msg(tag, paste + "\n\n" + INSTRUCTION), tag)
                else:
                    real = chat(self.msg(tag, "Note: " + paste + "\n\n" + INSTRUCTION), tag)
                th.join()
                gap = round(real["t_send"] - holder["t_send"], 4)
                say(f"[h-{kind}] rep {rep}: gap={gap}s ahead {holder['reply']} | real reused="
                    f"{real['metrics']['reused']} prompt_ms={real['metrics']['prompt_ms']} "
                    f"ttft={real['client_ttft_s']} total={real['client_total_s']}")
                out.append({"case": "h", "kind": kind, "rep": rep, "ahead": holder, "real": real, "gap_s": gap})
        return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=r"L:\models\basalt-speculative")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="abcdefgh")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--prefix", default="s1")
    args = ap.parse_args()
    engine = Path(args.engine)
    config = HERE / "server-config.json"
    write_config(config)
    commit = subprocess.run(["git", "-C", str(engine), "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name,power.limit,clocks.max.sm", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    record = {"engine": str(engine), "commit": commit, "gpus": smi, "config": json.loads(config.read_text()),
              "started": time.strftime("%Y-%m-%d %H:%M:%S"), "cases": {}}
    log = HERE / (Path(args.out).stem + "-server.log")
    proc = start_server(engine, config, log)
    out_path = HERE / args.out
    try:
        texts = build_texts(engine)
        record["texts"] = {"counts": texts["counts"], "code_literals": texts["code_literals"]}
        say("texts:", texts["counts"], "literals:", texts["code_literals"])
        runner = Runner(texts, args.reps, args.prefix)
        for c in args.cases:
            try:
                record["cases"][c] = getattr(runner, "case_" + c)()
            except Exception as e:                # one case failing does not lose the others
                record["cases"][c] = {"error": repr(e)}
                say(f"[{c}] FAILED: {e!r}")
            out_path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    finally:
        stop_server(proc)
        record["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        out_path.write_text(json.dumps(record, indent=1), encoding="utf-8")
        say("wrote", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
