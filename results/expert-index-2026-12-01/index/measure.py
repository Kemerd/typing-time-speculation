#!/usr/bin/env python3
"""The expert index through the real server (basalt-speculative), on the RTX 5090 (CUDA device 1), port 8090.

    python measure.py index    --out index.json       # build the index of the cpp and book fixtures, then again
    python measure.py switch   --out switch.json      # (d): off, root lookup, per-file lookup after each switch
    python measure.py open     --out open.json        # a session-open announce, then a few seconds, then the request
    python measure.py identity --out identity.json    # greedy output, key off, against the upstream tree

Every server is a fresh `basalt serve` with the H1 config (max-context 65536, resident experts, vram-reserve 768,
ram-reserve 4096, conversation cache 8192 MiB, kv int8, MTP on), never an expert profile of the user's and never
expert-profile-save. The index arms use `expert-index` set to work/idx, which each pass first restores from
work/idx-built (the indexer's result, built once by `index`), so every pass starts from the same index and learns
only from its own requests. The request sequence is the ceiling experiment's: cpp and book alternating
(c1 b1 c2 b2 c3 b3 c4 b4 c5), one file per request, greedy (temperature 0, seed 1), thinking off, 256 tokens.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, r"L:\models\basalt-spec-decode\harness")
from specbench.client import ChatClient  # noqa: E402
from specbench.launcher import Server  # noqa: E402

WORKTREE = Path(r"L:\models\basalt-speculative")
BASELINE = Path(r"L:\models\basalt-baseline")
WS = Path(r"L:\models\basalt-spec-decode\fixtures\workspaces")
H1 = Path(r"L:\models\basalt-spec-decode\results\20261201T181109Z-night-h1\server-configs\H1-cache.json")
PORT = 8090
BASE = f"http://127.0.0.1:{PORT}"
MODEL = "flash-next"
WORK = HERE / "work"
IDX, SNAP = WORK / "idx", WORK / "idx-built"
ROOTS = {"cpp": WS / "cpp" / "tree", "book": WS / "book" / "tree"}
CPP = ["src/watcher.cpp", "src/glob.cpp", "src/debouncer.cpp", "src/platform/win32_backend.cpp", "src/event.cpp"]
BOOK = ["chapters/ch01.md", "chapters/ch03.md", "chapters/ch05.md", "chapters/ch07.md"]
ASK = {"cpp": "Explain what this file does, then suggest three concrete improvements, each with a short code sketch.",
       "book": "Continue this chapter with the next scene, about four paragraphs, in the same voice and tense."}
TYPE_S = 2.0                   # the pause between a draft and its request (the user typing)
OPEN_WAIT_S = 3.0              # the pause between a session's announce and its first request


def say(*parts) -> None:
    print(" ".join(str(p) for p in parts).encode("ascii", "replace").decode("ascii"), flush=True)


def sequence() -> list[tuple[str, str, str]]:
    seq = []
    for i in range(len(CPP)):
        seq.append((f"c{i + 1}", "cpp", CPP[i]))
        if i < len(BOOK):
            seq.append((f"b{i + 1}", "book", BOOK[i]))
    return seq


def message(ws: str, rel: str) -> str:
    text = (ROOTS[ws] / rel).read_text(encoding="utf-8", errors="replace")
    return f"This is `{rel}` from my project:\n\n```\n{text}\n```\n\n{ASK[ws]}"


def draft(rel: str) -> str:
    """What the user has typed a few seconds before sending: the opening that names the file."""
    return f"This is `{rel}` from my proj"


# ---- GPU discipline ----

def gpu_busy() -> list[str]:
    q = ("Get-CimInstance Win32_Process | Where-Object { ($_.CommandLine -match 'specbench[.]abbench') -or "
         "($_.Name -eq 'basalt.exe') } | ForEach-Object { \"$($_.ProcessId) $($_.Name)\" }")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output=True, text=True)
    return [x for x in r.stdout.splitlines() if x.strip()]


def wait_gpu_free(max_min: int = 60) -> None:
    for i in range(max_min + 1):
        busy = gpu_busy()
        if not busy:
            return
        say(f"GPU busy ({busy}); waiting ({i} min)")
        time.sleep(60)
    raise RuntimeError("the GPU stayed busy for an hour")


def gpu_facts(device: int = 1) -> dict:
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,power.limit", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    for line in r.stdout.splitlines():
        i, used, limit = [x.strip() for x in line.split(",")]
        if int(i) == device:
            return {"vram_used_mib": float(used), "power_limit_w": float(limit)}
    return {}


# ---- server and requests ----

def config(name: str, index: bool = False, files: bool = False, pinned: bool = False) -> Path:
    cfg = json.loads(H1.read_text(encoding="utf-8"))
    if index:
        cfg["models"][0]["expert-index"] = str(IDX)
    if files:
        cfg["server"]["expert-index-files"] = True
    if pinned:
        cfg["engine"]["adapt-swaps"] = 0
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / f"config-{name}.json"
    path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return path


def start(tree: Path, cfg: Path) -> Server:
    wait_gpu_free()
    srv = Server(tree, cfg, PORT, HERE / "logs")
    load_s = srv.start()
    say(f"server up in {load_s:.0f} s ({cfg.name}, {tree.name}), {gpu_facts()}")
    return srv


def stop(srv: Server) -> None:
    srv.stop()
    say(f"server stopped, {gpu_facts()}")


def call(method: str, path: str, body: dict | None = None, project: str | None = None, timeout: float = 600) -> tuple:
    headers = {"Content-Type": "application/json"}
    if project:
        headers["x-basalt-project"] = project
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers=headers, method=method)
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}"), (time.perf_counter() - t) * 1000.0
    except urllib.error.HTTPError as e:
        with e:
            return e.code, json.loads(e.read() or b"{}"), (time.perf_counter() - t) * 1000.0


class ProjectClient(ChatClient):
    """The harness client with the project header on every request."""

    def __init__(self, project: str | None):
        super().__init__(BASE, MODEL, "s1")
        self.project = project

    def _headers(self, session_id, stream):
        h = super()._headers(session_id, stream)
        if self.project:
            h["x-basalt-project"] = self.project
        return h


def first_n_tok_s(token_ms: list, chunk_tokens: list, n: int = 64) -> float | None:
    """Tokens after the first chunk up to the chunk that reaches n, over the time between those chunks."""
    if not token_ms or not chunk_tokens:
        return None
    total = 0
    for i, k in enumerate(chunk_tokens):
        total += k
        if total >= n and i > 0:
            dt = token_ms[i] - token_ms[0]
            return (total - chunk_tokens[0]) * 1000.0 / dt if dt > 0 else None
    return None


def request(ws: str, rel: str, project: bool) -> dict:
    c = ProjectClient(str(ROOTS[ws]) if project else None)
    r = c.chat([{"role": "user", "content": message(ws, rel)}], max_tokens=256, temperature=0, seed=1,
               enable_thinking=False)
    if r.error:
        raise RuntimeError(f"{ws}/{rel}: {r.error}")
    ct = c.count_chunk_tokens(r)
    rec = r.request_record()
    rec.pop("token_ms", None)
    row = r.server_row or {}
    rec.update(first64_tok_s=first_n_tok_s(r.token_ms, ct), finish=r.finish_reason,
               text_sha=hashlib.sha256(r.content.encode("utf-8")).hexdigest()[:16], text=r.content,
               server_ttft_s=row.get("ttft_s"), placement=row.get("placement"),
               drafts_offered=row.get("drafts_offered"), drafts_accepted=row.get("drafts_accepted"))
    return rec


def line(rec: dict) -> str:
    def f(v, spec):
        return format(v, spec) if isinstance(v, (int, float)) else "-"
    return (f"hit {f(rec.get('hit_rate'), '.3f')} tok/s64 {f(rec.get('first64_tok_s'), '.1f')} "
            f"tok/s {f(rec.get('decode_tok_s'), '.1f')} ttft {f(rec.get('ttft_ms'), '.0f')} ms "
            f"gen {rec.get('completion_tokens')}")


def restore_index() -> None:
    shutil.rmtree(IDX, ignore_errors=True)
    shutil.copytree(SNAP, IDX)


# ---- phases ----

def phase_index(out: dict, path: Path) -> None:
    shutil.rmtree(IDX, ignore_errors=True)
    IDX.mkdir(parents=True)
    srv = start(WORKTREE, config("index", index=True))
    out["gpu"] = gpu_facts()
    try:
        for attempt in ("first", "again"):
            for ws in ("cpp", "book"):
                t = time.perf_counter()
                r = subprocess.run([sys.executable, "-m", "serve.index", str(ROOTS[ws]), "--url", BASE],
                                   cwd=str(WORKTREE), capture_output=True, text=True, timeout=3600)
                wall = time.perf_counter() - t
                q = "/v1/project/index?path=" + urllib.parse.quote(str(ROOTS[ws]))
                status = call("GET", q)[1]
                rec = {"ws": ws, "pass": attempt, "wall_s": wall, "rc": r.returncode, "cli": r.stdout, "status": status}
                out["runs"].append(rec)
                say(f"[index {attempt}] {ws}: rc {r.returncode} {wall:.1f} s | {r.stdout.strip().splitlines()[-2:]}")
                path.write_text(json.dumps(out, indent=1), encoding="utf-8")
        out["v1_status"] = call("GET", "/v1/status")[1].get("expert_index")
    finally:
        stop(srv)
    out["files_on_disk"] = {str(p.relative_to(IDX)): p.stat().st_size for p in IDX.rglob("*") if p.is_file()}
    shutil.rmtree(SNAP, ignore_errors=True)
    shutil.copytree(IDX, SNAP)


def phase_switch(out: dict, path: Path, reps: int) -> None:
    order = ["off", "root", "file"]
    plan = []
    for rep in range(reps):
        plan += [(a, rep + 1) for a in (order if rep % 2 == 0 else order[::-1])]
    out["plan"] = plan
    for arm, rep in plan:
        if arm != "off":
            restore_index()
        srv = start(WORKTREE, config(arm, index=arm != "off", files=arm == "file"))
        out.setdefault("gpu", gpu_facts())
        try:
            for name, ws, rel in sequence():
                head = str(ROOTS[ws])
                st, d, d_ms = call("POST", "/v1/ahead/prefill",
                                   {"model": MODEL, "enable_thinking": False,
                                    "messages": [{"role": "user", "content": draft(rel)}]}, project=head)
                time.sleep(TYPE_S)
                rec = request(ws, rel, project=True)
                rec.update(arm=arm, rep=rep, name=name, ws=ws, file=rel, draft=d, draft_ms=d_ms)
                out["runs"].append(rec)
                pl = d.get("placement") or {}
                say(f"[{arm} {rep}] {name} {line(rec)}" + (f" | {pl.get('status')} moved {pl.get('moved')} "
                                                            f"{pl.get('ms') or 0:.0f} ms" if pl else ""))
                path.write_text(json.dumps(out, indent=1), encoding="utf-8")
        finally:
            stop(srv)


def phase_open(out: dict, path: Path, reps: int) -> None:
    plan = []
    for rep in range(reps):
        plan += [(m, rep + 1) for m in (("announce", "none") if rep % 2 == 0 else ("none", "announce"))]
    out["plan"] = plan
    for mode, rep in plan:
        restore_index()
        srv = start(WORKTREE, config("open", index=True))
        out.setdefault("gpu", gpu_facts())
        try:
            for name, ws, rel in sequence():
                head = str(ROOTS[ws])
                ann = call("POST", "/v1/project/open", {"path": head}) if mode == "announce" else None
                time.sleep(OPEN_WAIT_S)
                rec = request(ws, rel, project=True)
                rec.update(mode=mode, rep=rep, name=name, ws=ws, file=rel,
                           announce=ann[1] if ann else None, announce_ms=ann[2] if ann else None)
                out["runs"].append(rec)
                a = ann[1] if ann else {}
                say(f"[{mode} {rep}] {name} {line(rec)}" + (f" | {a.get('status')} moved {a.get('moved')} "
                                                             f"{a.get('ms') or 0:.0f} ms" if a else ""))
                path.write_text(json.dumps(out, indent=1), encoding="utf-8")
        finally:
            stop(srv)


def phase_identity(out: dict, path: Path) -> None:
    cfg = config("identity", pinned=True)
    texts = {}
    for label, tree in (("upstream", BASELINE), ("new", WORKTREE)):
        srv = start(tree, cfg)
        out.setdefault("gpu", gpu_facts())
        try:
            for name, ws, rel in sequence()[:3]:
                rec = request(ws, rel, project=True)       # the header is sent to both and must change nothing
                texts.setdefault(name, {})[label] = rec["text"]
                out["runs"].append({"tree": label, "name": name, **{k: rec[k] for k in
                                    ("completion_tokens", "text_sha", "hit_rate", "decode_tok_s")}})
                say(f"[{label}] {name} {line(rec)} sha {rec['text_sha']}")
        finally:
            stop(srv)
    out["identical"] = {n: t["upstream"] == t["new"] for n, t in texts.items()}
    out["texts"] = texts
    say(f"identical: {out['identical']}")
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("index", "switch", "open", "identity"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    path = HERE / a.out
    out = {"phase": a.phase, "args": vars(a), "sequence": sequence(), "type_s": TYPE_S, "open_wait_s": OPEN_WAIT_S,
           "runs": [], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    {"index": lambda: phase_index(out, path), "switch": lambda: phase_switch(out, path, a.reps),
     "open": lambda: phase_open(out, path, a.reps), "identity": lambda: phase_identity(out, path)}[a.phase]()
    out["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
