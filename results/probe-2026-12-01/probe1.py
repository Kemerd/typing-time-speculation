# First probe of the live baseline server: does a prompt read ahead of time get
# reused by the real request, with no engine change at all?
import json, sys, time, http.client, pathlib

HOST, PORT = "127.0.0.1", 8090
RUN = sys.argv[1] if len(sys.argv) > 1 else "r0"
ENGINE = pathlib.Path("L:/models/basalt-speculative")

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

def last_row():
    # Newest per-request row the server keeps.
    st, m, _ = call("GET", "/metrics")
    rows = m.get("requests") or []
    return rows[-1] if rows else {}

def show(tag, st, out, dt):
    usage = out.get("usage") if isinstance(out, dict) else None
    print(f"[{tag}] http={st} wall_s={dt:.3f} usage={json.dumps(usage)}")
    print(f"[{tag}] row={json.dumps(last_row())[:900]}")
    sys.stdout.flush()

# Text material: a system prompt of a few thousand tokens and a paste of ~20 KB.
docs = (ENGINE / "docs" / "running.md").read_text(encoding="utf-8")
paste = (ENGINE / "serve" / "service.py").read_text(encoding="utf-8")[:20000]
instr_full = "Summarise in two sentences what the run method in this file does."
instr_draft = "Summarise in two sentences what the run"

def system(tag):
    # A unique first line per test so no test can reuse another's prefix.
    return f"Probe tag {tag}.\nYou are a helpful assistant. Reference notes follow.\n\n{docs}"

def chat(tag, user, max_tokens=24):
    body = {"model": "flash-next", "temperature": 0, "seed": 1, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system(tag)},
                         {"role": "user", "content": user}]}
    return call("POST", "/v1/chat/completions", body, session="probe-" + tag)

st, props, _ = call("GET", "/props")
tmpl = props.get("chat_template", "") if isinstance(props, dict) else ""
print("props keys:", sorted(props.keys()) if isinstance(props, dict) else props)
print("template chars:", len(tmpl))

# 1. Baseline: one request reads system + paste + instruction.
st, out, dt = chat("base1", paste + "\n\n" + instr_full)
show("baseline cold-ish", st, out, dt)
msg = ((out.get("choices") or [{}])[0].get("message") or {}) if isinstance(out, dict) else {}
print("answer keys:", sorted(msg.keys()), "| content:", repr((msg.get("content") or "")[:120]), "| reasoning:", repr((msg.get("reasoning_content") or "")[:120]))

# 2. Second baseline with a different tag: same sizes, experts now warm.
st, out, dt = chat("base2", paste + "\n\n" + instr_full)
show("baseline warm", st, out, dt)

# 3. Naive typeahead with the chat endpoint: send the draft with max_tokens=1,
#    then the full message on the same session.
st, out, dt = chat("naive", paste + "\n\n" + instr_draft, max_tokens=1)
show("naive draft (max_tokens=1)", st, out, dt)
st, out, dt = chat("naive", paste + "\n\n" + instr_full)
show("naive real", st, out, dt)

# 4. Raw-prompt typeahead: render the chat template ourselves, cut it at the end
#    of the draft, and send it to /v1/completions with max_tokens=1.
try:
    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    def raise_exception(msg):
        raise RuntimeError(msg)
    env.globals["raise_exception"] = raise_exception
    t = env.from_string(tmpl)
    msgs = [{"role": "system", "content": system("raw")},
            {"role": "user", "content": paste + "\n\n" + instr_draft}]
    rendered = t.render(messages=msgs, tools=None, add_generation_prompt=False)
    cut = rendered.rfind(instr_draft) + len(instr_draft)
    prefix = rendered[:cut]
    print("rendered tail repr:", repr(rendered[cut - 40:cut + 40]))
    body = {"model": "flash-next", "prompt": prefix, "max_tokens": 1, "temperature": 0, "seed": 1}
    st, out, dt = call("POST", "/v1/completions", body, session="probe-raw")
    show("raw draft (max_tokens=1)", st, out, dt)
    st, out, dt = chat("raw", paste + "\n\n" + instr_full)
    show("raw real", st, out, dt)
except Exception as e:
    print("raw path failed:", repr(e))

# 5. What the slot view says afterwards.
st, slots, _ = call("GET", "/slots")
print("slots:", json.dumps(slots)[:700])
