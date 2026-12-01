# Second probe: is the locally rendered prefix token-identical to the server's
# own rendering, and does a zero-token raw read leave a reusable live prefix?
import json, sys, time, http.client, pathlib
from jinja2.sandbox import ImmutableSandboxedEnvironment

HOST, PORT = "127.0.0.1", 8090
RUN = sys.argv[1] if len(sys.argv) > 1 else "x0"
ENGINE = pathlib.Path("L:/models/basalt-speculative")

def call(method, path, body=None, session=None, timeout=600):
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

def newest_row():
    # Find the newest request row whichever way the list is ordered.
    _, m, _ = call("GET", "/metrics")
    rows = m.get("requests") or []
    return max(rows, key=lambda r: r.get("time", 0)) if rows else {}

def brief(tag, st, out, dt):
    usage = out.get("usage") if isinstance(out, dict) else out
    r = newest_row()
    keep = {k: r.get(k) for k in ("id", "path", "prompt_tokens", "reused", "output_tokens", "prompt_ms", "ttft_s", "decode_tok_s", "hit_rate", "finish")}
    print(f"[{tag}] http={st} wall_s={dt:.3f} usage={json.dumps(usage)[:220]}")
    print(f"    row={json.dumps(keep)}")
    sys.stdout.flush()

docs = (ENGINE / "docs" / "running.md").read_text(encoding="utf-8")
paste = (ENGINE / "serve" / "service.py").read_text(encoding="utf-8")[:20000]
full = "Summarise in two sentences what the run method in this file does."
draft = "Summarise in two sentences what the run method in this"

def system(tag):
    return f"Probe tag {tag}-{RUN}.\nYou are a helpful assistant. Reference notes follow.\n\n{docs}"

def msgs(tag, user):
    return [{"role": "system", "content": system(tag)}, {"role": "user", "content": user}]

def chat(tag, user, max_tokens=24):
    body = {"model": "flash-next", "temperature": 0, "seed": 1, "max_tokens": max_tokens, "messages": msgs(tag, user)}
    return call("POST", "/v1/chat/completions", body, session=f"probe-{tag}-{RUN}")

_, props, _ = call("GET", "/props")
tmpl = props["chat_template"]

def render(messages, gen):
    # Try the same environment settings the server uses.
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(RuntimeError(m))
    return env.from_string(tmpl).render(messages=messages, tools=None, add_generation_prompt=gen)

def ntok(text):
    st, out, _ = call("POST", "/tokenize", {"content": text})
    if isinstance(out, dict):
        toks = out.get("tokens")
        return len(toks) if isinstance(toks, list) else out
    return f"http {st}: {str(out)[:120]}"

# A. Token-count identity of local rendering against the server's.
m_full = msgs("tokcheck", paste + "\n\n" + full)
loc = render(m_full, True)
print("local render tail:", repr(loc[-60:]))
print("local tokens (with generation prompt):", ntok(loc))
st, out, dt = chat("tokcheck", paste + "\n\n" + full, max_tokens=1)
brief("server render of same messages", st, out, dt)

# B. Zero-token raw read of the draft prefix, then the real request.
def raw_then_real(tag, max_tokens):
    r = render(msgs(tag, paste + "\n\n" + draft), False)
    cut = r.rfind(draft) + len(draft)
    prefix = r[:cut]
    print(f"--- {tag}: prefix tokens (local count) = {ntok(prefix)}")
    body = {"model": "flash-next", "prompt": prefix, "max_tokens": max_tokens, "temperature": 0, "seed": 1}
    st, out, dt = call("POST", "/v1/completions", body, session=f"probe-{tag}-{RUN}")
    brief(f"{tag} raw draft max_tokens={max_tokens}", st, out, dt)
    if isinstance(out, dict) and "choices" in out:
        print("    raw text:", repr((out["choices"][0].get("text") or "")[:60]), "finish:", out["choices"][0].get("finish_reason"))
    st, out, dt = chat(tag, paste + "\n\n" + full)
    brief(f"{tag} real", st, out, dt)

raw_then_real("raw0", 0)
raw_then_real("raw1", 1)

# C. Same idea but with the draft ending on a whole word plus trailing space
#    removed, sent twice in a row to see whether an identical re-read is free.
r = render(msgs("twice", paste + "\n\n" + draft), False)
prefix = r[:r.rfind(draft) + len(draft)]
for i in (1, 2):
    st, out, dt = call("POST", "/v1/completions", {"model": "flash-next", "prompt": prefix, "max_tokens": 1, "temperature": 0, "seed": 1}, session=f"probe-twice-{RUN}")
    brief(f"twice raw #{i}", st, out, dt)
