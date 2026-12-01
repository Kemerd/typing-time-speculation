# Fifth probe, unmodified engine, one slot with the conversation cache on:
#  (1) cost of reading N more tokens onto a warm conversation (prefill curve);
#  (2) whether a throwaway read of related material changes the next turn's
#      expert hit rate and decode speed.
import json
import os
import subprocess
import sys
import time
import http.client
import pathlib

from jinja2.sandbox import ImmutableSandboxedEnvironment

HOST, PORT = "127.0.0.1", 8090
ENGINE = pathlib.Path("L:/models/basalt-baseline")
HERE = pathlib.Path(__file__).resolve().parent
CUDA = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
RUN = sys.argv[1] if len(sys.argv) > 1 else "z0"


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
    # One cold server on the cache-on config written by the fourth probe.
    env = dict(os.environ)
    env["PATH"] = CUDA + r"\bin\x64;" + CUDA + r"\bin;" + env.get("PATH", "")
    log = open(HERE / "server-probe5.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(ENGINE / "bin" / "basalt.exe"), "serve", "--config", str(HERE / "cfg-p1cache.json"), "--python", sys.executable],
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
    # End the launcher and everything under it.
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    time.sleep(4)


def newest_row():
    # Newest per-request row, whichever way the server orders its list.
    _, m, _ = call("GET", "/metrics")
    rows = m.get("requests") or []
    return max(rows, key=lambda r: r.get("time", 0)) if rows else {}


KEYS = ("prompt_tokens", "reused", "output_tokens", "prompt_ms", "ttft_s", "decode_tok_s", "hit_rate", "pcie_share", "draft_len")


def row(tag, st, out, dt, show=True):
    r = newest_row()
    keep = {k: r.get(k) for k in KEYS}
    if show:
        err = "" if st == 200 else " ERR=" + str(out)[:140]
        print("   [%s] wall_s=%.3f %s%s" % (tag, dt, json.dumps(keep), err))
        sys.stdout.flush()
    return keep


def clean(text):
    # Keep the client render token-identical to the server's: no control-token text.
    for bad in ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|endoftext|>"):
        text = text.replace(bad, "")
    return text


docs = ENGINE / "docs"
prose = clean("".join((docs / n).read_text(encoding="utf-8") for n in ("running.md", "building.md", "platforms.md", "community.md")))
cpp_files = [
    "src/program/serve/request_restore.cpp", "src/program/serve/commands.cpp", "src/program/serve/protocol.cpp",
    "src/program/serve/request_prefill.cpp", "src/program/serve/request_finish.cpp",
]
cpp = clean("\n\n".join("// file: %s\n" % n + (ENGINE / n).read_text(encoding="utf-8", errors="replace") for n in cpp_files))
words = prose.split(" ")
print("material: prose words=%d cpp chars=%d" % (len(words), len(cpp)))

proc = start()
try:
    _, props, _ = call("GET", "/props")
    tmpl = props["chat_template"]
    jenv = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

    def _raise(msg):
        raise RuntimeError(msg)

    jenv.globals["raise_exception"] = _raise

    def render_prefix(messages, tail):
        # Render with the server's template and cut right after the given tail text.
        r = jenv.from_string(tmpl).render(messages=messages, tools=None, add_generation_prompt=False)
        return r[:r.rfind(tail) + len(tail)]

    def raw(session, prompt, max_tokens):
        return call("POST", "/v1/completions",
                    {"model": "flash-next", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "seed": 1},
                    session=session)

    def chat(session, messages, max_tokens):
        return call("POST", "/v1/chat/completions",
                    {"model": "flash-next", "temperature": 0, "seed": 1, "max_tokens": max_tokens,
                     "messages": messages, "chat_template_kwargs": {"enable_thinking": False}},
                    session=session)

    # ---- (1) prefill curve: grow one conversation by N words at a time.
    print("=== prefill curve (raw reads extending a conversation)")
    out_curve = []
    base_words = min(6000, len(words) - 2300)
    for rep in range(3):
        sysmsg = "Curve %s rep %d.\nNotes follow." % (RUN, rep)

        def prefix_for(nwords):
            body = " ".join(words[:nwords])
            return render_prefix([{"role": "system", "content": sysmsg}, {"role": "user", "content": body}], body[-60:])

        sess = "curve-%s-%d" % (RUN, rep)
        st, out, dt = raw(sess, prefix_for(base_words), 1)
        row("rep%d base" % rep, st, out, dt)
        at = base_words
        for add in (6, 24, 48, 96, 400, 1600):
            at += add
            st, out, dt = raw(sess, prefix_for(at), 1)
            r = row("rep%d +%d words" % (rep, add), st, out, dt, show=False)
            new = (r.get("prompt_tokens") or 0) - (r.get("reused") or 0)
            out_curve.append({"rep": rep, "add_words": add, "new_tokens": new, "prompt_ms": r.get("prompt_ms"), "wall_s": round(dt, 4)})
            print("   rep%d +%5d words: new_tokens=%5d prompt_ms=%s wall_ms=%.1f" % (rep, add, new, r.get("prompt_ms"), dt * 1000))
            sys.stdout.flush()

    # ---- (2) warm effect on a decode-heavy C++ turn.
    print("=== warm effect (decode-heavy C++ turn after different preceding work)")
    question = ("Write a complete C++20 function that parses one line of a text protocol into a command name "
                "and integer arguments, with error handling. Code only.")

    def neutral(tag):
        # Push placement toward prose so every arm starts from the same kind of state.
        m = [{"role": "system", "content": "Neutral %s." % tag},
             {"role": "user", "content": "Write a calm 200-word paragraph about a walk along a river in autumn."}]
        st, out, dt = chat("neutral-" + tag, m, 220)
        return row(tag + " neutral", st, out, dt, show=False)

    def measure(tag):
        m = [{"role": "system", "content": "Measure %s.\nYou are a careful C++ engineer." % tag},
             {"role": "user", "content": question}]
        st, out, dt = chat("measure-" + tag, m, 320)
        return row(tag + " measured turn", st, out, dt)

    def warm(tag, text, max_tokens):
        st, out, dt = raw("warm-" + tag, "Warm %s\n" % tag + text, max_tokens)
        row(tag + " warm read", st, out, dt, show=False)
        return dt

    arms = {
        "none": None,
        "cpp_read+32": (cpp[:36000], 32),
        "cpp_read+160": (cpp[:36000], 160),
        "prose_read+160": (prose[:36000], 160),
    }
    out_warm = []
    order = list(arms)
    for rep in range(3):
        k = rep % len(order)
        seq = order[k:] + order[:k]
        for arm in seq:
            tag = "%s-%s-%d" % (RUN, arm, rep)
            neutral(tag)
            wdt = 0.0
            if arms[arm]:
                wdt = warm(tag, arms[arm][0], arms[arm][1])
            r = measure(tag)
            rec = {"rep": rep, "arm": arm, "warm_wall_s": round(wdt, 3)}
            rec.update(r)
            out_warm.append(rec)
    (HERE / "probe5.json").write_text(json.dumps({"curve": out_curve, "warm": out_warm}, indent=1), encoding="utf-8")
    print("=== summary: decode tok/s and hit rate by arm")
    for arm in arms:
        rs = [x for x in out_warm if x["arm"] == arm]
        print("   %-16s tok/s=%s hit=%s ttft=%s warm_s=%s" % (
            arm, [x["decode_tok_s"] for x in rs], [x["hit_rate"] for x in rs],
            [x["ttft_s"] for x in rs], [x["warm_wall_s"] for x in rs]))
finally:
    stop(proc)
