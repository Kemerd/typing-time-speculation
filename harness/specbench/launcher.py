"""One cold Basalt server per use: start it, wait until the model is loaded, stop it completely.

Real mode runs the engine's own launcher exactly as a user would:

    <engine>\\bin\\basalt.exe serve --config <cfg> --python <sys.executable> --port <port>

``basalt serve`` starts the Python server (``python -m serve.server``), which
starts the resident engine child (``basalt --serve``), so a running server is a
tree of three processes.  The CUDA 13.5 runtime folders are put at the front
of PATH for that tree only.  Mock mode runs ``python -m serve.server
--mock-engine`` from the engine tree instead: same HTTP surface, no GPU.

start() returns the seconds from spawn until /health reports the model loaded.
stop() ends the whole tree (polite first, forced for whatever is left), then
confirms the port is closed and, for real runs, that the GPU memory the engine
held is back (nvidia-smi), before it returns.  Both stdout and stderr of the
tree go to one log file in ``log_dir``.
"""
from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from specbench import hygiene
from specbench.client import ChatClient, ClientError

# The CUDA runtime the engine was built against, prepended to PATH for the server tree only.
CUDA_BIN_DIRS = (r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64",
                 r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin")

# Engine memory still on a card after stop() beyond this much over the pre-start figure is a leak.
GPU_RELEASE_TOLERANCE_MIB = 1024.0


class LauncherError(RuntimeError):
    """The server could not be started, did not become ready, or did not stop cleanly."""


def _port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.5) -> bool:
    """True when something accepts TCP connections on host:port."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def config_gpus(config: dict) -> list[int]:
    """The nvidia-smi indices a version-2 server config uses (first model entry, else top-level engine).

    Unset means GPU 0 alone, as the server's own default.  ``"all"`` cannot be
    resolved without asking the driver and is refused here: benchmark configs
    name their cards.
    """
    if not isinstance(config, dict):
        raise LauncherError("config: expected a JSON object")
    models = config.get("models")
    entry = models[0] if isinstance(models, list) and models and isinstance(models[0], dict) else {}
    engine = config.get("engine") if isinstance(config.get("engine"), dict) else {}
    value = entry.get("gpu", engine.get("gpu", "0"))
    if isinstance(value, list):
        items = value
    elif isinstance(value, (int, str)) and not isinstance(value, bool):
        items = str(value).split(",")
    else:
        raise LauncherError(f"config: gpu must be a string like \"1\" or \"1,0\", not {value!r}")
    try:
        gpus = [int(str(x).strip()) for x in items]
    except ValueError:
        raise LauncherError(f"config: gpu {value!r} is not a list of GPU indices") from None
    if not gpus or len(set(gpus)) != len(gpus) or any(g < 0 for g in gpus):
        raise LauncherError(f"config: gpu {value!r} must name distinct non-negative indices")
    return gpus


class Server:
    """One cold server process tree; use once (start, measure, stop) or as a context manager."""

    def __init__(self, engine_dir, config_path, port: int, log_dir, mock: bool = False,
                 mock_scripts: list | None = None, load_timeout_s: float | None = None,
                 stop_timeout_s: float | None = None, python: str | None = None):
        # -- engine tree -------------------------------------------------------
        self.engine_dir = Path(engine_dir).resolve() if engine_dir else None
        if self.engine_dir is None or not self.engine_dir.is_dir():
            raise LauncherError(f"engine_dir does not exist: {engine_dir!r}")
        if not (self.engine_dir / "serve" / "server.py").is_file():
            raise LauncherError(f"{self.engine_dir} has no serve/server.py: not a Basalt engine tree")
        self.mock = bool(mock)
        self.python = python or sys.executable
        # -- port ----------------------------------------------------------------
        if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
            raise LauncherError(f"port: an integer 1..65535, not {port!r}")
        self.port = port
        # -- config (real mode) --------------------------------------------------
        self.config_path = Path(config_path).resolve() if config_path else None
        self.config: dict | None = None
        self.gpus: list[int] = []
        if not self.mock:
            exe = self.engine_dir / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")
            if not exe.is_file():
                raise LauncherError(f"engine binary not found: {exe} (build the engine first)")
            self.exe = exe
            if self.config_path is None or not self.config_path.is_file():
                raise LauncherError(f"config file not found: {config_path!r}")
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    self.config = json.load(f)
            except (OSError, ValueError) as e:
                raise LauncherError(f"{self.config_path}: cannot read JSON ({e})") from None
            self.gpus = config_gpus(self.config)
        # -- mock scripts ------------------------------------------------------------
        if mock_scripts is not None:
            if not isinstance(mock_scripts, list) or not all(isinstance(s, str) and s for s in mock_scripts):
                raise LauncherError("mock_scripts: a list of non-empty strings")
            if not self.mock:
                raise LauncherError("mock_scripts only apply in mock mode")
        self.mock_scripts = list(mock_scripts or [])
        # -- timeouts and logs ---------------------------------------------------------
        self.load_timeout_s = float(load_timeout_s) if load_timeout_s else (60.0 if self.mock else 1800.0)
        self.stop_timeout_s = float(stop_timeout_s) if stop_timeout_s else (15.0 if self.mock else 90.0)
        if not log_dir:
            raise LauncherError("log_dir is required")
        self.log_dir = Path(log_dir)
        self.log_path: Path | None = None
        # -- live state ------------------------------------------------------------------
        self.proc: subprocess.Popen | None = None
        self._log = None
        self._tree: set[int] = set()
        self._tree_wall = 0.0
        self._gpu_baseline: dict[int, float] = {}
        self.load_s: float | None = None

    @property
    def base_url(self) -> str:
        """http://127.0.0.1:<port>, the address every client of this server uses."""
        return f"http://127.0.0.1:{self.port}"

    # =======================================================================
    # Start
    # =======================================================================

    def command(self) -> list[str]:
        """The exact command line this server is started with."""
        if self.mock:
            cmd = [self.python, "-m", "serve.server", "--mock-engine", "--port", str(self.port)]
            for s in self.mock_scripts:
                cmd += ["--script", s]
            return cmd
        return [str(self.exe), "serve", "--config", str(self.config_path), "--python", self.python,
                "--port", str(self.port)]

    def _env(self) -> dict:
        """The child environment: ours, plus the CUDA folders on PATH (real runs) and UTF-8 stdio."""
        env = dict(os.environ)
        if not self.mock:
            env["PATH"] = os.pathsep.join(list(CUDA_BIN_DIRS) + [env.get("PATH", "")])
        # The server's stdout is a log file: make Python write it as UTF-8 so a
        # non-ASCII status line cannot crash it on a cp1252 console code page.
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        return env

    def start(self) -> float:
        """Spawn the server and block until /health says the model is loaded; returns those seconds.

        Whatever ends the wait early (a LauncherError, Ctrl+C, any exception)
        stops the tree before it propagates: the tree runs in its own process
        group, so it never sees the console's Ctrl+C and would otherwise keep
        the model loaded on the GPU after the caller is gone.
        """
        # A second start() on a running Server must not stop the first one: refuse before the guard.
        if self.proc is not None:
            raise LauncherError("this Server is already running; use a new Server for a new cold start")
        try:
            return self._start()
        except BaseException:
            try:
                self.stop()
            except LauncherError:
                pass                                       # the original exception is the one to report
            raise

    def _start(self) -> float:
        """start() without the cleanup guard: spawn, then wait for the model."""
        if _port_open(self.port):
            raise LauncherError(f"port {self.port} is already in use (a server left running?)")
        # -- remember what the GPUs held before the engine came -----------------
        if not self.mock:
            rows = hygiene.query_gpus()
            if rows is None:
                raise LauncherError("nvidia-smi cannot be run, so GPU memory release cannot be checked")
            by_index = {r["index"]: r for r in rows}
            for g in self.gpus:
                if g not in by_index or not isinstance(by_index[g].get("memory_used_mib"), float):
                    raise LauncherError(f"GPU {g} from the config is not reported by nvidia-smi")
                self._gpu_baseline[g] = by_index[g]["memory_used_mib"]
        # -- log file --------------------------------------------------------------
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.log_path = self.log_dir / f"server-{'mock' if self.mock else 'real'}-{self.port}-{stamp}.log"
        self._log = open(self.log_path, "ab")
        self._log.write(("# " + " ".join(self.command()) + "\n").encode("utf-8", errors="replace"))
        self._log.flush()
        # -- spawn in its own process group so stop() can signal the whole tree ----
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        t0 = time.perf_counter()
        try:
            self.proc = subprocess.Popen(self.command(), cwd=str(self.engine_dir), env=self._env(),
                                         stdin=subprocess.DEVNULL, stdout=self._log, stderr=subprocess.STDOUT,
                                         **kwargs)
        except OSError as e:
            self._close_log()
            raise LauncherError(f"cannot start the server: {e}") from None
        # -- wait for the model --------------------------------------------------------
        probe = ChatClient(self.base_url, "health-probe", None, connect_timeout=2.0, read_timeout=5.0)
        poll = 0.1 if self.mock else 1.0
        last = None
        while True:
            rc = self.proc.poll()
            if rc is None:
                self._snapshot_tree()                         # keep the tree known even if the root dies later
            else:
                tail = self.log_tail()
                problems = self._cleanup_after_failed_start()
                extra = f" (cleanup: {'; '.join(problems)})" if problems else ""
                raise LauncherError(f"the server exited with code {rc} before it was ready{extra}; log "
                                    f"{self.log_path}:\n{tail}")
            try:
                h = probe.health()
                last = h
                if h.get("loaded") is True and not h.get("loading"):
                    break
            except ClientError:
                pass                                          # not listening yet
            if time.perf_counter() - t0 > self.load_timeout_s:
                detail = f"last /health: {json.dumps(last)}" if last else "it never answered /health"
                try:
                    self.stop()
                except LauncherError as e:
                    detail += f"; stopping it also failed: {e}"
                raise LauncherError(f"the model did not load within {self.load_timeout_s:.0f} s ({detail}); "
                                    f"log {self.log_path}")
            time.sleep(poll)
        self.load_s = time.perf_counter() - t0
        self._snapshot_tree()
        return self.load_s

    def _snapshot_tree(self) -> None:
        """Remember the server's process tree (launcher, Python server, engine child)."""
        if self.proc is None:
            return
        self._tree |= hygiene.process_tree(self.proc.pid)
        self._tree_wall = time.time()

    def _cleanup_after_failed_start(self) -> list[str]:
        """Kill whatever is left of a tree whose root already exited; returns the problems left over.

        The last snapshot can be up to one poll old, so a child spawned since
        (the engine) would be missed: the tree is snapshotted again first (on
        Windows an orphan keeps its dead parent's pid as its parent pid), and
        on POSIX the whole process group the root led is killed as well.  Then
        the same checks as stop(): the port must close and, for real runs, the
        GPU memory must come back, so the next cold start finds a free card.
        """
        problems: list[str] = []
        if self.proc is not None:
            if os.name == "nt":
                # Popen still holds the root's handle, so its pid cannot have been reused yet.
                self._snapshot_tree()
            else:
                # A reaped root's pid may be reused, but a group id is not while any member lives.
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except (OSError, ValueError):
                    pass                                   # the group is already gone
        for pid in list(self._tree):
            if self._still_ours(pid):
                hygiene.kill_pid(pid)
        survivors = self._wait_dead(10.0)
        if survivors:
            problems.append(f"processes still alive after a forced kill: {survivors}")
        self.proc = None
        self._close_log()
        # -- the port must close and the engine's VRAM must be back, as after stop() ----------
        deadline = time.perf_counter() + 30.0
        while _port_open(self.port):
            if time.perf_counter() >= deadline:
                problems.append(f"port {self.port} is still open 30 s after the server exited")
                break
            time.sleep(0.2)
        if not self.mock:
            problem = self._wait_gpu_released(120.0)
            if problem:
                problems.append(problem)
        return problems

    def log_tail(self, lines: int = 40) -> str:
        """The last ``lines`` lines of the server log as ASCII-safe text."""
        if self.log_path is None or not self.log_path.exists():
            return ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - 16384))
                text = f.read().decode("utf-8", errors="replace")
        except OSError:
            return ""
        tail = "\n".join(text.splitlines()[-lines:])
        return tail.encode("ascii", errors="replace").decode("ascii")

    # =======================================================================
    # Stop
    # =======================================================================

    def _still_ours(self, pid: int) -> bool:
        """True when ``pid`` is alive and was created before the tree snapshot (not a reused pid)."""
        if not hygiene.pid_alive(pid):
            return False
        created = hygiene.process_started(pid)
        return created is None or not self._tree_wall or created <= self._tree_wall + 1.0

    def _alive(self) -> list[int]:
        """The tree's processes that are still running."""
        return [p for p in sorted(self._tree) if self._still_ours(p)]

    def _unload(self) -> None:
        """Ask the server to unload the model, so the engine QUITs and frees the cards itself."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        try:
            conn.request("POST", "/unload", body=b"{}", headers={"Content-Type": "application/json"})
            conn.getresponse().read()
        except (OSError, http.client.HTTPException):
            pass                                           # best effort: the signals below still end it
        finally:
            conn.close()

    def _signal_tree(self) -> None:
        """Polite stop: Ctrl+Break to the process group (Windows) or SIGTERM to the session (POSIX)."""
        if self.proc is None or self.proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                self.proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                os.killpg(self.proc.pid, signal.SIGTERM)
        except (OSError, ValueError):
            pass                                           # no shared console, or already gone

    def _wait_dead(self, timeout: float) -> list[int]:
        """Wait up to ``timeout`` seconds for the tree to exit; returns the survivors."""
        deadline = time.perf_counter() + timeout
        while True:
            alive = self._alive()
            if not alive or time.perf_counter() >= deadline:
                return alive
            time.sleep(0.2)

    def stop(self) -> None:
        """End the whole process tree, then confirm the port is closed (and, for real runs, the VRAM freed).

        Raises LauncherError when the tree survives a forced kill, the port stays
        open, or the engine's GPU memory is not given back within two minutes.
        """
        if self.proc is None:
            return
        problems: list[str] = []
        if self.proc.poll() is None:
            self._snapshot_tree()
        # -- polite: unload (real), then signal the group -------------------------
        if not self.mock and self.proc.poll() is None:
            self._unload()
        self._signal_tree()
        survivors = self._wait_dead(self.stop_timeout_s)
        # -- forced: whatever is left ----------------------------------------------
        if survivors:
            for pid in survivors:
                hygiene.kill_pid(pid)
            survivors = self._wait_dead(10.0)
            if survivors:
                problems.append(f"processes still alive after a forced kill: {survivors}")
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            problems.append(f"launcher process {self.proc.pid} did not exit")
        self._close_log()
        # -- the port must be closed ------------------------------------------------
        deadline = time.perf_counter() + 30.0
        while _port_open(self.port):
            if time.perf_counter() >= deadline:
                problems.append(f"port {self.port} is still open 30 s after the server stopped")
                break
            time.sleep(0.2)
        # -- the engine's VRAM must be back (real runs) ----------------------------------
        if not self.mock:
            problem = self._wait_gpu_released(120.0)
            if problem:
                problems.append(problem)
        self.proc = None
        if problems:
            raise LauncherError("; ".join(problems))

    def _wait_gpu_released(self, timeout: float) -> str | None:
        """Poll nvidia-smi until no tree process is on a GPU and memory is back near the baseline."""
        deadline = time.perf_counter() + timeout
        while True:
            rows = hygiene.query_gpus()
            apps = hygiene.query_compute_apps()
            if rows is None or apps is None:
                problem = "nvidia-smi cannot be run, so the GPU memory release cannot be confirmed"
            else:
                by_index = {r["index"]: r for r in rows}
                left = [a for a in apps if a["pid"] in self._tree]
                high = []
                for g, base in self._gpu_baseline.items():
                    used = by_index.get(g, {}).get("memory_used_mib")
                    if isinstance(used, float) and used > base + GPU_RELEASE_TOLERANCE_MIB:
                        high.append(f"GPU {g} at {used:.0f} MiB (was {base:.0f} before start)")
                if not left and not high:
                    return None
                problem = "GPU memory not released: " + "; ".join(
                    [f"pid {a['pid']} still listed" for a in left] + high)
            if time.perf_counter() >= deadline:
                return problem
            time.sleep(1.0)

    def _close_log(self) -> None:
        if self._log is not None:
            try:
                self._log.close()
            except OSError:
                pass
            self._log = None

    def __enter__(self) -> "Server":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
