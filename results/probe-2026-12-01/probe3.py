# Third probe: the gain available from reading a draft ahead of time, measured
# on the unmodified engine with a client-rendered prefix. The paste holds no
# control-token text, so the client render is token-identical to the server's.
import json, sys, time, http.client, pathlib
from jinja2.sandbox import ImmutableSandboxedEnvironment

HOST, PORT = "127.0.0.1", 8090
RUN = sys.argv[1] if len(sys.argv) > 1 else "y0"
ENGINE = pathlib.Path("L:/models/basalt-baseline")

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

def wait_loaded():
    # Block until the server reports the model loaded.
    t0 = time.time()
    while time.time() - t0 < 300:
        try:
            st, h, _ = call("GET", "/health", timeout=3)
            if isinstance(h, dict) and h.get("loaded") is True:
                return round(time.time() - t0, 1)
        except Exception:
            pass
        time.sleep(1)
    raise SystemExit("server did not load")

def newest_row():
    _, m, _ = call("GET", "/metrics")
    rows = m.get("requests") or []
    return max(rows, key=lambda r: r.get("time", 0)) if rows else {}

def brief(tag, st, out, dt):
    r = newest_row()
    keep = {k: r.get(k) for k in ("prompt_tokens", "reused", "output_tokens", "prompt_ms", "ttft_s", "decode_tok_s", "hit_rate", "pcie_share")}
    print(f"[{tag}] http={st} wall_s={dt:.3f} row={json.dumps(keep)}")
    sys.stdout.flush()
    return keep

print("load wait s:", wait_loaded())
_, props, _ = call("GET", "/props")
tmpl = props["chat_template"]

def render(messages, gen):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(RuntimeError(m))
    return env.from_string(tmpl).render(messages=messages, tools=None, add_generation_prompt=gen)

# Plain prose material with no control-token text in it.
docs_dir = ENGINE / "docs"
sys_text = (docs_dir / "running.md").read_text(encoding="utf-8")
paste = ((docs_dir / "configuration" / "index.md").read_text(encoding="utf-8")
         + (docs_dir / "configuration" / "gpus.md").read_text(encoding="utf-8"))[:20000]
for bad in ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>"):
    assert bad not in paste and bad not in sys_text, bad

full = "List the three settings from this text that most affect memory use, one line each."
draft_word_cut = "List the three settings from this text that most affect memory"

def system(tag):
    return f"Probe tag {tag}-{RUN}.\nYou are a helpful assistant. Reference notes follow.\n\n{sys_text}"

def msgs(tag, user):
    return [{"role": "system", "content": system(tag)}, {"role": "user", "content": user}]

def chat(tag, user, max_tokens=48):
    body = {"model": "flash-next", "temperature": 0, "seed": 1, "max_tokens": max_tokens,
            "messages": msgs(tag, user), "chat_template_kwargs": {"enable_thinking": False}}
    return call("POST", "/v1/chat/completions", body, session=f"probe-{tag}-{RUN}")

def raw(tag, prefix):
    body = {"model": "flash-next", "prompt": prefix, "max_tokens": 1, "temperature": 0, "seed": 1}
    return call("POST", "/v1/completions", body, session=f"probe-{tag}-{RUN}")

results = {}
for rep in range(3):
    # Baseline: everything read at enter.
    st, out, dt = chat(f"base{rep}", paste + "\n\n" + full)
    results.setdefault("baseline", []).append(brief(f"baseline rep{rep}", st, out, dt))
    if rep == 0 and isinstance(out, dict):
        print("   answer:", repr(((out.get("choices") or [{}])[0].get("message") or {}).get("content", "")[:200]))

    # Ahead: the draft prefix (paste + most of the instruction) is read first.
    tag = f"ahead{rep}"
    r = render(msgs(tag, paste + "\n\n" + draft_word_cut), False)
    prefix = r[:r.rfind(draft_word_cut) + len(draft_word_cut)]
    st, out, dt = raw(tag, prefix)
    results.setdefault("ahead_read", []).append(brief(f"ahead read rep{rep}", st, out, dt))
    st, out, dt = chat(tag, paste + "\n\n" + full)
    results.setdefault("ahead_real", []).append(brief(f"ahead real rep{rep}", st, out, dt))

    # Edited: the user rewrites the instruction after the draft was read.
    tag = f"edit{rep}"
    r = render(msgs(tag, paste + "\n\n" + draft_word_cut), False)
    prefix = r[:r.rfind(draft_word_cut) + len(draft_word_cut)]
    st, out, dt = raw(tag, prefix)
    st, out, dt = chat(tag, paste + "\n\nIgnore that. " + full)
    results.setdefault("edited_real", []).append(brief(f"edited real rep{rep}", st, out, dt))

print(json.dumps({k: [x.get("ttft_s") for x in v] for k, v in results.items()}))
pathlib.Path("probe3.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
