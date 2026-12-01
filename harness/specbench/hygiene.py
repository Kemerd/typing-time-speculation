"""Benchmark hygiene: preflight, the GPU lock, the power sampler and keep-awake.

A number from this harness is only worth something if the box was quiet while
it was taken.  This module makes that checkable:

    preflight(gpus)   inspects the GPUs, processes, RAM and temperatures and
                      raises PreflightError (with every reason) when the box
                      is not quiet; the report dict goes into the manifest
    GpuLock           one exclusive lock file guarding the GPUs, with stale
                      lock detection by checking the holder's pid
    PowerSampler      a background nvidia-smi sampler writing power.csv every
                      500 ms, plus energy_between(t0, t1) in joules
    KeepAwake         stops Windows sleeping during a run (no-op elsewhere)

It also holds the small OS helpers the launcher shares: process listing and
trees, pid liveness, killing a pid, and the nvidia-smi queries.  Everything is
standard library; the Windows parts use ctypes.
"""
from __future__ import annotations

import csv
import ctypes
import json
import os
import platform
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

from specbench import WORK_DIR

IS_WINDOWS = os.name == "nt"

# Default location of the GPU lock (docs/CONTRACT.md, "GPU discipline").
DEFAULT_LOCK_PATH = WORK_DIR / "gpu.lock"

# Processes that must not run during a measurement.  Backblaze's uploader and
# file lister hammer the NVMe RAID the model pack is read from; another Basalt
# engine competes for the GPUs.  Matched case-insensitively on the executable
# name with any ".exe" suffix removed, by prefix (bztransmit64 is bztransmit).
NOISY_PROCESS_PREFIXES = ("bztransmit", "bzfilelist")
ENGINE_PROCESS_NAMES = ("basalt", "basalt-bench", "basalt-probe", "basalt-vision")

# Preflight thresholds (overridable per call).
MAIN_VRAM_LIMIT_MIB = 3 * 1024          # desktop + browsers sit near 1.5 GiB; an engine is far above 3 GiB
MIN_AVAILABLE_RAM_GIB = 110.0           # the expert tiers of the 131.7 GB pack need most of the 160 GB box
MAX_IDLE_TEMP_C = 70.0                  # a card this hot at idle is still heat-soaked from earlier work

NVIDIA_SMI = "nvidia-smi"


class PreflightError(RuntimeError):
    """The box is not quiet enough to measure on.  ``reasons`` lists why, ``report`` holds the full facts."""

    def __init__(self, reasons: list[str], report: dict):
        self.reasons = list(reasons)
        self.report = report
        super().__init__("preflight refused: " + "; ".join(self.reasons))


class GpuLockError(RuntimeError):
    """The GPU lock is held by a live process, or could not be taken."""


# ===========================================================================
# Command runner
# ===========================================================================

Runner = Callable[[list], "str | None"]


def run_command(args: list, timeout: float = 20.0) -> str | None:
    """Run a command and return its stdout as text, or None when it cannot run or fails.

    Output is decoded as UTF-8 with replacement so a stray byte in a process
    name never raises.  A non-zero exit, a missing executable and a timeout all
    come back as None: callers treat "no answer" as one case and report it.
    """
    if not args or not all(isinstance(a, str) for a in args):
        return None
    try:
        cp = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                            timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if cp.returncode != 0:
        return None
    return cp.stdout.decode("utf-8", errors="replace")


# ===========================================================================
# nvidia-smi queries
# ===========================================================================

def _smi_value(text: str):
    """One nvidia-smi CSV field: None for N/A-style values, a float when numeric, else the stripped text."""
    s = text.strip()
    if not s or s.strip("[]").lower() in ("n/a", "not supported", "unknown error", "insufficient permissions"):
        return None
    try:
        return float(s)
    except ValueError:
        return s


GPU_QUERY_FIELDS = (
    ("index", "index"), ("uuid", "uuid"), ("name", "name"), ("memory.total", "memory_total_mib"),
    ("memory.used", "memory_used_mib"), ("temperature.gpu", "temp_c"), ("power.draw", "power_draw_w"),
    ("power.limit", "power_limit_w"), ("power.default_limit", "default_power_limit_w"),
    ("driver_version", "driver"), ("pcie.link.gen.current", "pcie_gen"), ("pcie.link.gen.max", "pcie_gen_max"),
    ("pcie.link.width.current", "pcie_width"), ("pcie.link.width.max", "pcie_width_max"),
    ("utilization.gpu", "util_pct"),
)


def parse_gpu_csv(text: str) -> list[dict]:
    """Parse ``--query-gpu`` output in GPU_QUERY_FIELDS order (csv, noheader, nounits) into dicts."""
    out: list[dict] = []
    if not isinstance(text, str):
        return out
    for row in csv.reader(line for line in text.splitlines() if line.strip()):
        if len(row) != len(GPU_QUERY_FIELDS):
            continue                                       # a warning line, not a GPU row
        rec = {key: _smi_value(v) for (_, key), v in zip(GPU_QUERY_FIELDS, row)}
        if not isinstance(rec["index"], float):
            continue
        rec["index"] = int(rec["index"])
        # Text-valued fields must stay text even when they look numeric.
        rec["uuid"] = row[1].strip()
        rec["name"] = row[2].strip()
        rec["driver"] = row[9].strip()
        out.append(rec)
    return out


def query_gpus(runner: Runner | None = None) -> list[dict] | None:
    """Every GPU's facts from nvidia-smi, or None when nvidia-smi cannot be run."""
    run = runner or run_command
    text = run([NVIDIA_SMI, "--query-gpu=" + ",".join(f for f, _ in GPU_QUERY_FIELDS),
                "--format=csv,noheader,nounits"])
    if text is None:
        return None
    return parse_gpu_csv(text)


def parse_compute_apps(text: str) -> list[dict]:
    """Parse ``--query-compute-apps=gpu_uuid,pid,process_name,used_memory`` output.

    ``used_mib`` is None when the driver reports no figure; on Windows (WDDM)
    every desktop process shows up this way and is not compute load.
    """
    out: list[dict] = []
    if not isinstance(text, str):
        return out
    for row in csv.reader(line for line in text.splitlines() if line.strip()):
        if len(row) != 4:
            continue
        try:
            pid = int(row[1].strip())
        except ValueError:
            continue
        used = _smi_value(row[3])
        out.append({"gpu_uuid": row[0].strip(), "pid": pid, "name": row[2].strip(),
                    "used_mib": used if isinstance(used, float) else None})
    return out


def query_compute_apps(runner: Runner | None = None) -> list[dict] | None:
    """Every process nvidia-smi lists on any GPU, or None when nvidia-smi cannot be run."""
    run = runner or run_command
    text = run([NVIDIA_SMI, "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader,nounits"])
    if text is None:
        return None
    return parse_compute_apps(text)


def gpu_facts(gpus: Iterable[int], runner: Runner | None = None) -> list[dict]:
    """The manifest's per-GPU facts (index, name, VRAM, power limit, driver, PCIe link) for ``gpus``."""
    want = [int(g) for g in gpus]
    rows = query_gpus(runner) or []
    by_index = {r["index"]: r for r in rows}
    out = []
    for g in want:
        r = by_index.get(g)
        if r is None:
            out.append({"index": g, "name": None, "vram_mib": None, "power_limit_w": None,
                        "default_power_limit_w": None, "driver": None, "pcie_gen": None, "pcie_gen_max": None,
                        "pcie_width": None, "pcie_width_max": None})
            continue
        out.append({"index": g, "name": r["name"], "vram_mib": r["memory_total_mib"],
                    "power_limit_w": r["power_limit_w"], "default_power_limit_w": r["default_power_limit_w"],
                    "driver": r["driver"], "pcie_gen": r["pcie_gen"], "pcie_gen_max": r["pcie_gen_max"],
                    "pcie_width": r["pcie_width"], "pcie_width_max": r["pcie_width_max"]})
    return out


# ===========================================================================
# Process helpers (Toolhelp32 on Windows, /proc elsewhere)
# ===========================================================================

if IS_WINDOWS:
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _PROCESSENTRY32W(ctypes.Structure):
        """Toolhelp32 process record (PROCESSENTRY32W)."""
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
                    ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", wintypes.LONG),
                    ("dwFlags", wintypes.DWORD), ("szExeFile", wintypes.WCHAR * 260)]

    _TH32CS_SNAPPROCESS = 0x00000002
    _INVALID_HANDLE = ctypes.c_void_p(-1).value
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _PROCESS_TERMINATE = 0x0001
    _STILL_ACTIVE = 259

    _kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    _kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    _kernel32.Process32FirstW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESSENTRY32W)]
    _kernel32.Process32FirstW.restype = wintypes.BOOL
    _kernel32.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESSENTRY32W)]
    _kernel32.Process32NextW.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenProcess.restype = ctypes.c_void_p
    _kernel32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
    _kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    _kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, wintypes.UINT]
    _kernel32.TerminateProcess.restype = wintypes.BOOL
    _kernel32.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    _kernel32.GetProcessTimes.restype = wintypes.BOOL
    _kernel32.SetThreadExecutionState.argtypes = [wintypes.DWORD]
    _kernel32.SetThreadExecutionState.restype = wintypes.DWORD

    class _MEMORYSTATUSEX(ctypes.Structure):
        """GlobalMemoryStatusEx record."""
        _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    _kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
    _kernel32.GlobalMemoryStatusEx.restype = wintypes.BOOL


def list_processes() -> list[tuple[int, int, str]]:
    """Every process as (pid, parent pid, executable name); empty list when it cannot be read."""
    out: list[tuple[int, int, str]] = []
    if IS_WINDOWS:
        snap = _kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
        if not snap or snap == _INVALID_HANDLE:
            return out
        try:
            entry = _PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            ok = _kernel32.Process32FirstW(snap, ctypes.byref(entry))
            while ok:
                out.append((int(entry.th32ProcessID), int(entry.th32ParentProcessID), entry.szExeFile))
                ok = _kernel32.Process32NextW(snap, ctypes.byref(entry))
        finally:
            _kernel32.CloseHandle(snap)
        return out
    # Linux and friends: /proc/<pid>/stat holds "pid (comm) state ppid ...".
    proc = Path("/proc")
    if not proc.is_dir():
        return out
    for d in proc.iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lp, rp = stat.find("("), stat.rfind(")")
        if lp < 0 or rp < 0:
            continue
        fields = stat[rp + 2:].split()
        if len(fields) < 2:
            continue
        try:
            out.append((int(d.name), int(fields[1]), stat[lp + 1:rp]))
        except ValueError:
            continue
    return out


def process_tree(root_pid: int, procs: list | None = None) -> set[int]:
    """``root_pid`` and every descendant found in one process snapshot."""
    if not isinstance(root_pid, int) or root_pid <= 0:
        return set()
    table = procs if procs is not None else list_processes()
    children: dict[int, list[int]] = {}
    for pid, ppid, _ in table:
        if pid != ppid:                                    # pid 0 lists itself as its own parent
            children.setdefault(ppid, []).append(pid)
    tree, todo = {root_pid}, [root_pid]
    while todo:
        for c in children.get(todo.pop(), []):
            if c not in tree:
                tree.add(c)
                todo.append(c)
    return tree


def pid_alive(pid) -> bool:
    """True when a process with this pid exists and has not exited."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    if IS_WINDOWS:
        h = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not h:
            # Access denied still means the process exists; anything else means it does not.
            return ctypes.get_last_error() == 5
        try:
            code = wintypes.DWORD()
            if not _kernel32.GetExitCodeProcess(h, ctypes.byref(code)):
                return True
            return code.value == _STILL_ACTIVE
        finally:
            _kernel32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def process_started(pid: int) -> float | None:
    """The process's creation time as a Unix timestamp, or None when it cannot be read.

    Used to detect pid reuse: a live process created after a lock was written
    cannot be the lock's holder.
    """
    if not isinstance(pid, int) or pid <= 0:
        return None
    if IS_WINDOWS:
        h = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not h:
            return None
        try:
            c, e, k, u = (wintypes.FILETIME() for _ in range(4))
            if not _kernel32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u)):
                return None
            ticks = (c.dwHighDateTime << 32) | c.dwLowDateTime      # 100 ns since 1601-01-01
            return ticks / 1e7 - 11644473600.0
        finally:
            _kernel32.CloseHandle(h)
    try:
        # /proc/<pid>/stat field 22 is the start time in clock ticks since boot.
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        ticks = int(stat[stat.rfind(")") + 2:].split()[19])
        hz = os.sysconf("SC_CLK_TCK")
        with open("/proc/uptime", "r", encoding="utf-8") as f:
            uptime = float(f.read().split()[0])
        return time.time() - uptime + ticks / hz
    except (OSError, ValueError, IndexError):
        return None


def kill_pid(pid: int) -> bool:
    """Force-end one process (TerminateProcess / SIGKILL); True when the call was accepted."""
    if not isinstance(pid, int) or pid <= 0 or pid == os.getpid():
        return False
    if IS_WINDOWS:
        h = _kernel32.OpenProcess(_PROCESS_TERMINATE, False, pid)
        if not h:
            return False
        try:
            return bool(_kernel32.TerminateProcess(h, 1))
        finally:
            _kernel32.CloseHandle(h)
    try:
        os.kill(pid, signal.SIGKILL)
        return True
    except OSError:
        return False


def _base_name(name: str) -> str:
    """Executable name lowercased without a trailing .exe."""
    n = (name or "").strip().lower()
    return n[:-4] if n.endswith(".exe") else n


# ===========================================================================
# Host facts
# ===========================================================================

def memory_status() -> dict:
    """{"total_gib", "available_gib"} of physical RAM; values None when unreadable."""
    if IS_WINDOWS:
        st = _MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if _kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return {"total_gib": round(st.ullTotalPhys / 2**30, 2), "available_gib": round(st.ullAvailPhys / 2**30, 2)}
        return {"total_gib": None, "available_gib": None}
    try:
        info = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                k, _, v = line.partition(":")
                info[k.strip()] = int(v.split()[0]) * 1024
        return {"total_gib": round(info["MemTotal"] / 2**30, 2),
                "available_gib": round(info.get("MemAvailable", info.get("MemFree", 0)) / 2**30, 2)}
    except (OSError, KeyError, ValueError, IndexError):
        return {"total_gib": None, "available_gib": None}


def _cpu_name() -> str:
    """The CPU's marketing name where the OS exposes it, else platform.processor()."""
    if IS_WINDOWS:
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    else:
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def host_facts() -> dict:
    """The manifest's host block: OS, CPU, core count, RAM and the Python version (no host or user names)."""
    mem = memory_status()
    return {"os": platform.platform(), "cpu": _cpu_name(), "cpu_count": os.cpu_count(),
            "ram_gib": mem["total_gib"], "python": platform.python_version()}


# ===========================================================================
# Preflight
# ===========================================================================

def preflight(gpus, runner: Runner | None = None, procs: list | None = None, memory: dict | None = None,
              max_main_vram_mib: float = MAIN_VRAM_LIMIT_MIB, min_available_ram_gib: float = MIN_AVAILABLE_RAM_GIB,
              max_temp_c: float = MAX_IDLE_TEMP_C) -> dict:
    """Inspect the box and judge whether it is quiet enough to measure on.

    ``gpus`` lists the nvidia-smi indices the run uses, main card first.  The
    report holds every fact gathered (GPU rows, compute processes, noisy
    processes, RAM) and the verdict; PreflightError carries all reasons at
    once so one look fixes everything.  Judged:

      * a compute process using memory on any of the GPUs (entries with no
        memory figure are the desktop compositor and friends on WDDM, ignored)
      * VRAM in use on the main card above ``max_main_vram_mib``
      * backup / indexer processes (bztransmit, bzfilelist) or another Basalt
        engine running
      * available RAM below ``min_available_ram_gib``
      * a GPU hotter than ``max_temp_c``

    Reported but not judged: power limits, driver, PCIe link (they are facts
    of the setup, recorded so every number carries them).

    ``runner``, ``procs`` and ``memory`` replace the live queries in tests.
    """
    reasons: list[str] = []
    # -- input checks --------------------------------------------------------
    if isinstance(gpus, (int, str)):
        gpus = [gpus]
    try:
        want = [int(g) for g in gpus]
    except (TypeError, ValueError):
        raise PreflightError([f"gpus must be a list of GPU indices, not {gpus!r}"], {}) from None
    if not want or any(g < 0 for g in want) or len(set(want)) != len(want):
        raise PreflightError([f"gpus must be distinct non-negative indices, not {gpus!r}"], {})

    report: dict = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "gpus_requested": want,
                    "gpus": [], "compute_apps": [], "noisy_processes": [], "ram": {}, "ok": False, "reasons": reasons}

    # -- GPU rows ------------------------------------------------------------
    rows = query_gpus(runner)
    if rows is None:
        reasons.append("nvidia-smi could not be run, so the GPUs cannot be checked")
        rows = []
    by_index = {r["index"]: r for r in rows}
    by_uuid = {r["uuid"]: r["index"] for r in rows}
    for g in want:
        r = by_index.get(g)
        if r is None:
            if rows:
                reasons.append(f"GPU {g} does not exist (nvidia-smi lists {sorted(by_index)})")
            continue
        report["gpus"].append(r)
        t = r.get("temp_c")
        if isinstance(t, float) and t > max_temp_c:
            reasons.append(f"GPU {g} is at {t:.0f} C, above {max_temp_c:.0f} C (let it cool)")
    main = by_index.get(want[0])
    if main is not None:
        used = main.get("memory_used_mib")
        if isinstance(used, float) and used > max_main_vram_mib:
            reasons.append(f"main GPU {want[0]} has {used:.0f} MiB in use, above {max_main_vram_mib:.0f} MiB")

    # -- compute processes on the GPUs ----------------------------------------
    apps = query_compute_apps(runner) if rows else None
    for a in apps or []:
        idx = by_uuid.get(a["gpu_uuid"])
        if idx not in want:
            continue
        rec = dict(a, gpu=idx)
        report["compute_apps"].append(rec)
        if a["used_mib"] and a["pid"] != os.getpid():
            reasons.append(f"process {a['pid']} ({os.path.basename(a['name'])}) uses {a['used_mib']:.0f} MiB "
                           f"on GPU {idx}")

    # -- noisy processes -------------------------------------------------------
    table = procs if procs is not None else list_processes()
    for pid, _ppid, name in table:
        base = _base_name(name)
        if any(base.startswith(p) for p in NOISY_PROCESS_PREFIXES):
            report["noisy_processes"].append({"pid": pid, "name": name, "why": "backup or indexer"})
            reasons.append(f"backup/indexer process running: {name} (pid {pid})")
        elif base in ENGINE_PROCESS_NAMES:
            report["noisy_processes"].append({"pid": pid, "name": name, "why": "another Basalt process"})
            reasons.append(f"another Basalt process is running: {name} (pid {pid})")

    # -- RAM ------------------------------------------------------------------
    mem = memory if memory is not None else memory_status()
    report["ram"] = dict(mem)
    avail = mem.get("available_gib")
    if avail is None:
        reasons.append("available RAM could not be read")
    elif avail < min_available_ram_gib:
        reasons.append(f"only {avail:.1f} GiB RAM available, below {min_available_ram_gib:.1f} GiB")

    report["ok"] = not reasons
    if reasons:
        raise PreflightError(reasons, report)
    return report


# ===========================================================================
# GPU lock
# ===========================================================================

def _own_exe_name() -> str:
    """This process's executable name as list_processes() reports it (so the two compare like for like)."""
    me = os.getpid()
    for pid, _ppid, name in list_processes():
        if pid == me and name:
            return name
    return Path(sys.executable).name


class GpuLock:
    """An exclusive lock file guarding the GPUs, held for the whole of a run.

    The lock's JSON {"pid", "started", "started_unix", "label", "exe"} is
    written and synced to a private temp file first and then published with
    os.link(), which fails if the lock already exists: the lock file is never
    visible empty or half written, so no competitor can mistake a lock being
    taken for a stale one.  A lock left by a process that died is stale: its
    pid is not alive, or a live process with that pid was created after the
    lock was written (pid reuse), or, when that process's creation time cannot
    be read (another user's process), it runs a different executable than the
    holder did.  A stale lock is moved aside atomically, re-read to make sure
    it is still the same stale holder, then removed and the lock retried.  The
    lock is not re-entrant: taking it twice in one process is an error.
    """

    def __init__(self, path: str | os.PathLike | None = None, label: str = ""):
        self.path = Path(path) if path is not None else DEFAULT_LOCK_PATH
        self.label = str(label or "")[:120]
        self.held = False
        self.info: dict | None = None

    # -- holder inspection -----------------------------------------------------
    def read_holder(self) -> dict | None:
        """The current lock file's JSON, {} when it exists but is unreadable, None when there is none."""
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            return {}

    @staticmethod
    def holder_alive(holder: dict | None) -> bool:
        """True when the holder's pid is a live process that existed when the lock was written."""
        if not holder:
            return False
        pid = holder.get("pid")
        if not isinstance(pid, int) or isinstance(pid, bool) or not pid_alive(pid):
            return False
        started = holder.get("started_unix")
        created = process_started(pid)
        if isinstance(started, (int, float)) and created is not None and created > float(started) + 2.0:
            return False                                   # the pid was reused by a newer process
        if created is None:
            # The creation time cannot be read (no access to that process): compare the program instead.
            exe = holder.get("exe")
            if isinstance(exe, str) and exe:
                current = {p: n for p, _pp, n in list_processes()}.get(pid)
                if current is not None and _base_name(current) != _base_name(exe):
                    return False                           # the pid now belongs to another program
        return True

    # -- acquire / release -----------------------------------------------------------
    def acquire(self) -> "GpuLock":
        """Take the lock or raise GpuLockError naming the live holder."""
        if self.held:
            raise GpuLockError(f"{self.path}: already held by this GpuLock")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        exe = _own_exe_name()
        try:
            for _attempt in range(5):
                # -- the complete lock, written and synced where nobody looks for it ------------
                now = time.time()
                info = {"pid": os.getpid(), "started": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                        "started_unix": now, "label": self.label, "exe": exe}
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(info, f)
                    f.flush()
                    os.fsync(f.fileno())
                # -- published in one step: a link to an existing name fails ----------------------
                try:
                    os.link(tmp, self.path)
                except FileExistsError:
                    holder = self.read_holder()
                    if holder is None:
                        continue                           # released between our link and read: retry
                    if self.holder_alive(holder):
                        who = "this process" if holder.get("pid") == os.getpid() else f"pid {holder.get('pid')}"
                        raise GpuLockError(f"the GPUs are locked by {who} since {holder.get('started')} "
                                           f"({holder.get('label') or 'no label'}); lock file {self.path}") from None
                    self._clear_stale(holder)
                    continue
                except OSError as e:
                    raise GpuLockError(f"{self.path}: cannot publish the lock file ({e}); the lock needs a file "
                                       f"system with hard links") from None
                self.info = info
                self.held = True
                return self
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise GpuLockError(f"{self.path}: could not take the lock (another process keeps racing for it)")

    def _clear_stale(self, holder: dict) -> None:
        """Move a stale lock aside and delete it, without ever deleting a fresh lock someone just took."""
        aside = self.path.with_name(f"{self.path.name}.stale.{os.getpid()}")
        try:
            os.replace(self.path, aside)
        except FileNotFoundError:
            return                                         # someone else cleared it first
        except OSError:
            return
        try:
            with open(aside, "r", encoding="utf-8") as f:
                moved = json.load(f)
        except (OSError, ValueError):
            moved = {}
        if isinstance(moved, dict) and moved and moved != holder and self.holder_alive(moved):
            # We moved a fresh, live lock: put it back if the slot is still free.
            try:
                if not self.path.exists():
                    os.replace(aside, self.path)
                    return
            except OSError:
                pass
        try:
            os.remove(aside)
        except OSError:
            pass

    def release(self) -> None:
        """Remove the lock file if (and only if) it is still ours."""
        if not self.held:
            return
        holder = self.read_holder()
        if holder and self.info and holder.get("pid") == self.info["pid"] \
                and holder.get("started_unix") == self.info["started_unix"]:
            try:
                os.remove(self.path)
            except OSError:
                pass
        self.held = False

    def __enter__(self) -> "GpuLock":
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()


# ===========================================================================
# Power sampler
# ===========================================================================

POWER_QUERY = "timestamp,index,power.draw,temperature.gpu,utilization.gpu,memory.used"


class PowerSampler:
    """Background nvidia-smi sampler writing ``power.csv`` (t_ms,gpu,power_w,temp_c,util_pct,mem_mib).

    One long-lived ``nvidia-smi --loop-ms=500`` process feeds a reader thread;
    no process is spawned per sample.  Each row carries nvidia-smi's own
    timestamp, which is converted onto this process's monotonic clock (the
    same clock the client stamps requests with), so pipe buffering in
    nvidia-smi cannot smear the sample times.  ``t_ms`` in the CSV is ms since
    the sampler started (``origin``).

    ``command`` replaces the nvidia-smi invocation (tests feed canned rows);
    ``clock`` is the monotonic clock in seconds (time.perf_counter by default).
    """

    HEADER = ("t_ms", "gpu", "power_w", "temp_c", "util_pct", "mem_mib")

    def __init__(self, path: str | os.PathLike, gpus, interval_ms: int = 500, command: list | None = None,
                 clock: Callable[[], float] = time.perf_counter):
        if isinstance(gpus, (int, str)):
            gpus = [gpus]
        self.gpus = [int(g) for g in gpus]
        if not self.gpus:
            raise ValueError("PowerSampler: at least one GPU index is needed")
        if not isinstance(interval_ms, int) or interval_ms < 50:
            raise ValueError(f"PowerSampler: interval_ms must be an integer >= 50, not {interval_ms!r}")
        self.path = Path(path)
        self.interval_ms = interval_ms
        self.clock = clock
        self.command = command or [NVIDIA_SMI, f"--query-gpu={POWER_QUERY}", "--format=csv,noheader,nounits",
                                   f"--loop-ms={interval_ms}", "-i", ",".join(str(g) for g in self.gpus)]
        self.origin: float | None = None                   # clock value at t_ms = 0
        self._wall_offset = 0.0                            # wall time minus clock time, for timestamp mapping
        self._samples: list[tuple[float, int, float]] = []  # (clock seconds, gpu, watts)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._file = None
        self._writer = None
        self.rows_written = 0
        self.rows_skipped = 0
        self.error: str | None = None

    # -- lifecycle -------------------------------------------------------------
    def start(self) -> "PowerSampler":
        """Open power.csv, start nvidia-smi and the reader thread."""
        if self._proc is not None:
            raise RuntimeError("PowerSampler already started")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.origin = self.clock()
        self._wall_offset = time.time() - self.origin
        self._file = open(self.path, "w", encoding="utf-8", newline="")
        self._writer = csv.writer(self._file, lineterminator="\n")
        self._writer.writerow(self.HEADER)
        self._file.flush()
        try:
            self._proc = subprocess.Popen(self.command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                          stdin=subprocess.DEVNULL)
        except OSError as e:
            self._file.close()
            self._file = None
            raise RuntimeError(f"PowerSampler: cannot start {self.command[0]}: {e}") from None
        self._thread = threading.Thread(target=self._read, name="power-sampler", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop nvidia-smi, wait for the reader and close the CSV."""
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                except OSError:
                    pass
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        # The reader has finished with the pipe; close it so no handle leaks.
        if proc is not None and proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        if self._file is not None:
            with self._lock:
                self._file.close()
                self._file = None

    def __enter__(self) -> "PowerSampler":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- reading -----------------------------------------------------------------
    def _to_clock(self, stamp: str, arrived: float) -> float:
        """Map nvidia-smi's local timestamp onto the monotonic clock; fall back to the arrival time."""
        try:
            wall = datetime.strptime(stamp.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
        except ValueError:
            return arrived
        t = wall - self._wall_offset
        # A mapped time far from the arrival time means the clock mapping is off; trust the arrival.
        return t if abs(t - arrived) < 10.0 else arrived

    def parse_line(self, line: str, arrived: float) -> tuple | None:
        """One CSV row of the loop output as (clock_s, gpu, power_w, temp_c, util_pct, mem_mib), or None."""
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 6:
            return None
        vals = [_smi_value(p) for p in parts[1:]]
        if not all(isinstance(v, float) for v in vals):
            return None
        gpu, power, temp, util, mem = vals
        return (self._to_clock(parts[0], arrived), int(gpu), power, temp, util, mem)

    def _read(self) -> None:
        """Reader thread: parse each line, keep it for energy, append it to the CSV."""
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for raw in proc.stdout:
                arrived = self.clock()
                row = self.parse_line(raw.decode("utf-8", errors="replace"), arrived)
                if row is None:
                    self.rows_skipped += 1
                    continue
                self.add_sample(*row)
        except (OSError, ValueError) as e:
            self.error = f"reader stopped: {e}"

    def add_sample(self, t: float, gpu: int, power_w: float, temp_c: float = 0.0, util_pct: float = 0.0,
                   mem_mib: float = 0.0) -> None:
        """Record one sample at clock time ``t`` (seconds) and write it to the CSV when open."""
        with self._lock:
            self._samples.append((float(t), int(gpu), float(power_w)))
            if self._writer is not None and self._file is not None:
                origin = self.origin if self.origin is not None else 0.0
                self._writer.writerow([f"{(t - origin) * 1000.0:.1f}", int(gpu), f"{power_w:.2f}", f"{temp_c:.1f}",
                                       f"{util_pct:.0f}", f"{mem_mib:.0f}"])
                self._file.flush()
                self.rows_written += 1

    # -- energy ------------------------------------------------------------------
    def energy_between(self, t0: float, t1: float, gpus=None) -> float | None:
        """Energy in joules drawn between clock times t0 and t1 (seconds), summed over ``gpus``.

        Trapezoid rule over the samples, with the power linearly interpolated at
        t0 and t1.  An edge up to two sampling intervals past the nearest sample
        is held flat at that sample (the turn often ends between two samples);
        an interval that is not covered that closely gives None, never a guess.
        """
        if not isinstance(t0, (int, float)) or not isinstance(t1, (int, float)) or t1 < t0:
            return None
        want = self.gpus if gpus is None else [int(g) for g in ([gpus] if isinstance(gpus, int) else gpus)]
        slack = 2.0 * self.interval_ms / 1000.0
        with self._lock:
            samples = list(self._samples)
        total = 0.0
        for g in want:
            pts = sorted((t, w) for t, gg, w in samples if gg == g)
            if not pts or pts[0][0] > t0 + slack or pts[-1][0] < t1 - slack:
                return None
            total += _integrate(pts, float(t0), float(t1))
        return total


def _power_at(pts: list, t: float) -> float:
    """Power at time t: linear between samples, flat beyond the ends."""
    if t <= pts[0][0]:
        return pts[0][1]
    if t >= pts[-1][0]:
        return pts[-1][1]
    for (ta, wa), (tb, wb) in zip(pts, pts[1:]):
        if ta <= t <= tb:
            return wa if tb == ta else wa + (wb - wa) * (t - ta) / (tb - ta)
    return pts[-1][1]


def _integrate(pts: list, t0: float, t1: float) -> float:
    """Trapezoid integral of power over [t0, t1] using the samples inside plus interpolated edges."""
    if t1 <= t0:
        return 0.0
    xs = [(t0, _power_at(pts, t0))] + [(t, w) for t, w in pts if t0 < t < t1] + [(t1, _power_at(pts, t1))]
    return sum((tb - ta) * (wa + wb) / 2.0 for (ta, wa), (tb, wb) in zip(xs, xs[1:]))


# ===========================================================================
# Keep awake
# ===========================================================================

class KeepAwake:
    """Keep the machine from sleeping for the life of the context (Windows SetThreadExecutionState).

    The state belongs to the calling thread, so enter and exit from the thread
    that runs the benchmark.  Elsewhere it is a no-op; ``active`` says whether
    the request was accepted.
    """

    _ES_CONTINUOUS = 0x80000000
    _ES_SYSTEM_REQUIRED = 0x00000001

    def __init__(self):
        self.active = False

    def __enter__(self) -> "KeepAwake":
        if IS_WINDOWS:
            prev = _kernel32.SetThreadExecutionState(self._ES_CONTINUOUS | self._ES_SYSTEM_REQUIRED)
            self.active = prev != 0
        return self

    def __exit__(self, *exc) -> None:
        if IS_WINDOWS and self.active:
            _kernel32.SetThreadExecutionState(self._ES_CONTINUOUS)
        self.active = False

