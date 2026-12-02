"""Drive one `basalt --serve` engine over its pipes for the stop-latency measurements (no HTTP server).

The engine runs with the H1 server's engine flags (max-context 65536, resident experts, vram-reserve 768, ram-reserve
4096, kv int8) on CUDA device 1, plus --expert-index DIR. Prompts are rendered with the Flash-Next chat template,
thinking off, and sent as GENT (the engine tokenizes). Every request is greedy (temperature 0) with a fixed seed.
"""
from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

WORKTREE = Path(r"L:\models\basalt-speculative")
sys.path.insert(0, str(WORKTREE))
from serve.engine.process import read_route, write_want   # noqa: E402,F401  (the real reader and writer)

ENGINE = str(WORKTREE / "bin" / "basalt.exe")
MODEL = r"L:\models\Qwen3.8-FN-Uncensored-NVFP4-DQ6_K.basalt"
FLAGS = ["--serve", "--model", MODEL, "--max-context", "65536", "--resident-experts", "--vram-reserve-mib", "768",
         "--ram-reserve-mib", "4096", "--kv", "int8", "--gpu", "1"]
WORKSPACES = Path(r"L:\models\basalt-spec-decode\fixtures\workspaces")


def say(*parts) -> None:
    print(" ".join(str(p) for p in parts).encode("ascii", "replace").decode("ascii"), flush=True)


def chat(user: str, system: str | None = None) -> str:
    """The Flash-Next template's text for one user turn, thinking off."""
    head = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    return f"{head}<|im_start|>user\n{user.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def file_prompt(ws: str, rel: str, ask: str) -> str:
    text = (WORKSPACES / ws / "tree" / rel).read_text(encoding="utf-8", errors="replace")
    return chat(f"This is `{rel}` from my project:\n\n```\n{text}\n```\n\n{ask}")


class Engine:
    def __init__(self, index_dir: Path | None, log_path: Path, extra: list[str] | None = None,
                 engine: str = ENGINE):
        # index_dir None: the engine runs without --expert-index, as the benchmark's base profile does
        index = []
        if index_dir is not None:
            index_dir.mkdir(parents=True, exist_ok=True)
            index = ["--expert-index", str(index_dir)]
        self.log = open(log_path, "w", encoding="utf-8")
        cmd = [engine, *FLAGS, *index, *(extra or [])]
        self.log.write("# " + " ".join(cmd) + "\n")
        self.log.flush()
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, bufsize=0)
        self.info = []
        self.t_load0 = time.perf_counter()
        while True:
            line = self.readline()
            if line is None:
                raise RuntimeError(f"engine exited before READY (see {log_path})")
            if line.startswith("INFO "):
                self.info.append(line)
            if line.startswith("READY"):
                break
        self.load_s = time.perf_counter() - self.t_load0

    def readline(self) -> str | None:
        raw = self.p.stdout.readline()
        if not raw:
            return None
        return raw.decode("utf-8", "replace").rstrip("\r\n")

    def send(self, line: str, payload: bytes | None = None) -> float:
        data = line.encode("utf-8") + b"\n" + (payload or b"")
        t = time.perf_counter()
        self.p.stdin.write(data)
        self.p.stdin.flush()
        return t

    def gent(self, text: str, max_new: int, keys: str = "", stop_after_tokens: int | None = None) -> dict:
        """One GENT to DONE: token ids with their arrival times, the DONE fields."""
        body = text.encode("utf-8")
        t0 = self.send(f"GENT {max_new} temperature=0 seed=1 {keys} {len(body)}".replace("  ", " "), body)
        return self.collect(t0, stop_after_tokens)

    def collect(self, t0: float, stop_after_tokens: int | None = None) -> dict:
        out = {"tokens": [], "t": [], "t_send": t0}
        while True:
            line = self.readline()
            if line is None:
                raise RuntimeError("engine exited")
            f = line.split()
            if not f:
                continue
            if f[0] == "ERR":
                raise RuntimeError(line)
            if f[0] == "T":
                out["tokens"].append(int(f[1]))
                out["t"].append(time.perf_counter() - t0)
                if stop_after_tokens is not None and len(out["tokens"]) == stop_after_tokens:
                    self.send("STOP")
            elif f[0] == "PT":
                out["prompt_tokens"] = int(f[1])
            elif f[0] == "DONE":
                out.update(generated=int(f[1]), prompt=int(f[2]), prompt_ms=float(f[3]), decode_ms=float(f[4]),
                           finish=f[5], drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]),
                           hits=int(f[9]), lookups=int(f[10]), read=int(f[14]), offloaded=int(f[15]),
                           windows=int(f[16]))
                return out

    def place(self, name: str, settings: str = "", then: str | None = None,
              then_payload: bytes | None = None) -> dict:
        t0 = self.send(f"PLACE {name} {settings}".strip())
        t_then = self.send(then, then_payload) if then is not None else None
        while True:
            line = self.readline()
            if line is None:
                raise RuntimeError("engine exited")
            if line.startswith("ERR"):
                raise RuntimeError(line)
            if line.startswith("PLACE "):
                facts = {"wall_ms": (time.perf_counter() - t0) * 1000.0, "t_then": t_then}
                for kv in line.split()[2:]:
                    k, _, v = kv.partition("=")
                    facts[k] = float(v) if "." in v else int(v)
                return facts

    def stop(self) -> None:
        try:
            self.send("QUIT")
            self.p.wait(timeout=120)
        except Exception:
            self.p.kill()
            self.p.wait(timeout=30)
        finally:
            self.log.close()


def hit_rate(r: dict) -> float:
    return r["hits"] / r["lookups"] if r.get("lookups") else float("nan")


def first_n_tok_s(r: dict, n: int = 64) -> float | None:
    """Tokens 2..n over the time between token 1 and token n (decode only, no prompt)."""
    if len(r["t"]) < n:
        return None
    dt = r["t"][n - 1] - r["t"][0]
    return (n - 1) / dt if dt > 0 else None


def whole_tok_s(r: dict) -> float:
    return 1000.0 * r["generated"] / r["decode_ms"] if r.get("decode_ms") else float("nan")


def gpu_check() -> list[str]:
    """Other GPU work this measurement must not overlap: an abbench run or any basalt.exe."""
    # (the bracketed dot: this query's own command line must not match itself)
    q = ("Get-CimInstance Win32_Process | Where-Object { ($_.CommandLine -match 'specbench[.]abbench') -or "
         "($_.Name -eq 'basalt.exe') } | ForEach-Object { \"$($_.ProcessId) $($_.Name)\" }")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output=True, text=True)
    return [x for x in r.stdout.splitlines() if x.strip()]


def wait_gpu_free(max_min: int = 60) -> None:
    for i in range(max_min + 1):
        busy = gpu_check()
        if not busy:
            return
        say(f"GPU busy ({busy}); waiting ({i} min)")
        time.sleep(60)
    raise RuntimeError("the GPU stayed busy for an hour")


def vram_used_gib(device: int = 1) -> float:
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    for line in r.stdout.splitlines():
        i, used = [x.strip() for x in line.split(",")]
        if int(i) == device:
            return int(used) / 1024.0
    return float("nan")
