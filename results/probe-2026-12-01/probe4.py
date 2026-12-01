# Fourth probe: what a side conversation (a speculator) costs the main
# conversation, under three server configurations, on the unmodified engine.
import json, os, subprocess, sys, time, http.client, pathlib

HOST, PORT = "127.0.0.1", 8090
ENGINE = pathlib.Path("L:/models/basalt-baseline")
HERE = pathlib.Path(__file__).resolve().parent
CUDA = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"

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

def start(name, model_extra, engine_extra):
    # Write a config for this variant and start one cold server on it.
    cfg = {"version": 2,
           "models": [dict({"model": "L:/models/Qwen3.8-FN-Uncensored-NVFP4-DQ6_K.basalt", "alias": "flash-next",
                            "gpu": "1", "max-context": 65536, "kv": "int8"}, **model_extra)],
           "engine": dict({"resident-experts": True, "vram-reserve-mib": 768, "ram-reserve-mib": 4096}, **engine_extra),
           "server": {"host": HOST, "port": PORT}}
    path = HERE / f"cfg-{name}.json"
    path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    env = dict(os.environ)
    env["PATH"] = CUDA + r"\bin\x64;" + CUDA + r"\bin;" + env.get("PATH", "")
    log = open(HERE / f"server-{name}.log", "w", encoding="utf-8")
    proc = subprocess.Popen([str(ENGINE / "bin" / "basalt.exe"), "serve", "--config", str(path), "--python", sys.executable],
                            cwd=str(ENGINE), env=env, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 300:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early, see server-{name}.log")
        try:
            st, h, _ = call("GET", "/health", timeout=3)
            if isinstance(h, dict) and h.get("loaded") is True:
                return proc, round(time.time() - t0, 1)
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("load timeout")

def stop(proc):
    # End the launcher and everything under it, then wait for the port to close.
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    for _ in range(60):
        try:
            call("GET", "/health", timeout=1)
            time.sleep(0.5)
        except Exception:
            break
    time.sleep(3)

def newest_row():
    _, m, _ = call("GET", "/metrics")
    rows = m.get("requests") or []
    return max(rows, key=lambda r: r.get("time", 0)) if rows else {}

def brief(tag, st, out, dt):
    r = newest_row()
    keep = {k: r.get(k) for k in ("slot", "prompt_tokens", "reused", "output_tokens", "prompt_ms", "ttft_s", "decode_tok_s", "hit_rate")}
    err = "" if st == 200 else f" ERR={str(out)[:160]}"
    print(f"   [{tag}] http={st} wall_s={dt:.3f} row={json.dumps(keep)}{err}")
    sys.stdout.flush()
    return keep

docs = ENGINE / "docs"
sys_text = (docs / "running.md").read_text(encoding="utf-8")
paste = ((docs / "configuration" / "index.md").read_text(encoding="utf-8") + (docs / "configuration" / "gpus.md").read_text(encoding="utf-8"))[:20000]
spec_sys = ("You are reading an unfinished draft that a user is still typing. Do not answer it. "
            "Reply with one JSON object naming the files and searches the finished request will most likely need.\n\n"
            + (docs / "building.md").read_text(encoding="utf-8")[:5000])

def chat(session, messages, max_tokens):
    body = {"model": "flash-next", "temperature": 0, "seed": 1, "max_tokens": max_tokens,
            "messages": messages, "chat_template_kwargs": {"enable_thinking": False}}
    st, out, dt = call("POST", "/v1/chat/completions", body, session=session)
    text = ((out.get("choices") or [{}])[0].get("message") or {}).get("content", "") if isinstance(out, dict) else ""
    return st, out, dt, text

def scenario(variant, tag, with_side):
    # Main turn 1, optionally a side conversation, then main turn 2.
    main = [{"role": "system", "content": f"Probe {variant} {tag}.\nYou are a helpful assistant. Notes follow.\n\n{sys_text}"},
            {"role": "user", "content": paste + "\n\nList the three settings that most affect memory use, one line each."}]
    st, out, dt, text = chat(f"main-{variant}-{tag}", main, 48)
    brief(f"{tag} main turn 1", st, out, dt)
    if with_side:
        side = [{"role": "system", "content": f"Side {variant} {tag}.\n{spec_sys}"},
                {"role": "user", "content": "Draft so far: now explain how the peer card changes"}]
        st, out, dt, _ = chat(f"side-{variant}-{tag}", side, 96)
        brief(f"{tag} side request", st, out, dt)
    main2 = main + [{"role": "assistant", "content": text}, {"role": "user", "content": "Now explain how the peer card changes that."}]
    st, out, dt, _ = chat(f"main-{variant}-{tag}", main2, 48)
    return brief(f"{tag} main turn 2", st, out, dt)

VARIANTS = [
    ("p1", {}, {}),
    ("p1cache", {}, {"conversation-cache-mib": 8192}),
    ("p2", {"parallel": 2}, {}),
]
only = sys.argv[1:] or [v[0] for v in VARIANTS]
summary = {}
for name, model_extra, engine_extra in VARIANTS:
    if name not in only:
        continue
    print(f"=== variant {name}")
    try:
        proc, load_s = start(name, model_extra, engine_extra)
    except Exception as e:
        print("   start failed:", e)
        continue
    print(f"   loaded in {load_s}s")
    try:
        lines = [l for l in open(HERE / f"server-{name}.log", encoding="utf-8", errors="replace") if "kv " in l or "placed" in l or "shrinking" in l or "slots" in l]
        print(("   " + "   ".join(lines[-6:]).rstrip()).encode("ascii", "replace").decode("ascii"))
        # A throwaway turn first so both arms below run on a warm engine.
        scenario(name, "warmup", False)
        ctl = [scenario(name, f"ctl{i}", False) for i in range(2)]
        sid = [scenario(name, f"side{i}", True) for i in range(2)]
        summary[name] = {"load_s": load_s, "control_turn2": ctl, "after_side_turn2": sid}
    finally:
        stop(proc)
(HERE / "probe4.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(json.dumps({k: {"ctl_ttft": [x.get("ttft_s") for x in v["control_turn2"]], "side_ttft": [x.get("ttft_s") for x in v["after_side_turn2"]],
                      "ctl_reused": [x.get("reused") for x in v["control_turn2"]], "side_reused": [x.get("reused") for x in v["after_side_turn2"]]} for k, v in summary.items()}, indent=1))
