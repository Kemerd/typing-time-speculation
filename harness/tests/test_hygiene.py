"""Hygiene: nvidia-smi parsing, preflight verdicts, the GPU lock, the power sampler, process helpers."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from specbench import WORK_DIR, hygiene, results

UUID_MAIN = "GPU-57f37b19-83f5-2513-c922-20a85ff5c489"
UUID_PEER = "GPU-2281f9df-3348-496a-3904-6833046b659a"


def gpu_rows(main_used: float = 1541, main_temp: float = 41.0) -> str:
    """Canned --query-gpu output for the two cards (fields in GPU_QUERY_FIELDS order)."""
    return (f"0, {UUID_PEER}, NVIDIA GeForce RTX 5060 Ti, 16311, 0, 36.4, 3.66, 180.00, 180.00, 621.40, 1, 5, 8, 16, 0\n"
            f"1, {UUID_MAIN}, NVIDIA GeForce RTX 5090, 32607, {main_used}, {main_temp}, 51.87, 575.00, 575.00, "
            f"621.40, 5, 5, 8, 16, 0\n")


def apps_rows(extra: str = "") -> str:
    """Canned --query-compute-apps output: desktop processes with no memory figure, plus ``extra``."""
    return (f"{UUID_MAIN}, 2416, C:\\Windows\\System32\\dwm.exe, [N/A]\n"
            f"{UUID_MAIN}, 20700, C:\\Windows\\explorer.exe, [N/A]\n" + extra)


def runner_for(gpu_text: str, apps_text: str):
    """A fake command runner answering the two nvidia-smi queries preflight makes."""
    def run(args):
        joined = " ".join(args)
        if "--query-gpu" in joined:
            return gpu_text
        if "--query-compute-apps" in joined:
            return apps_text
        return None
    return run


QUIET_RAM = {"total_gib": 159.7, "available_gib": 131.0}
QUIET_PROCS = [(4, 0, "System"), (2416, 600, "dwm.exe"), (20700, 600, "explorer.exe")]


class ParseTests(unittest.TestCase):
    def test_gpu_rows(self):
        rows = hygiene.parse_gpu_csv(gpu_rows() + "some warning line\n")
        self.assertEqual([r["index"] for r in rows], [0, 1])
        main = rows[1]
        self.assertEqual(main["name"], "NVIDIA GeForce RTX 5090")
        self.assertEqual(main["driver"], "621.40")
        self.assertEqual(main["memory_used_mib"], 1541.0)
        self.assertEqual(main["power_limit_w"], 575.0)
        self.assertEqual((main["pcie_gen"], main["pcie_width"], main["pcie_width_max"]), (5.0, 8.0, 16.0))

    def test_compute_apps(self):
        apps = hygiene.parse_compute_apps(apps_rows(f"{UUID_MAIN}, 999, C:\\x\\engine.exe, 20480\n"))
        self.assertEqual(len(apps), 3)
        self.assertIsNone(apps[0]["used_mib"])
        self.assertEqual(apps[2], {"gpu_uuid": UUID_MAIN, "pid": 999, "name": "C:\\x\\engine.exe", "used_mib": 20480.0})


class PreflightTests(unittest.TestCase):
    def test_quiet_box_passes(self):
        rep = hygiene.preflight([1, 0], runner=runner_for(gpu_rows(), apps_rows()), procs=QUIET_PROCS,
                                memory=QUIET_RAM)
        self.assertTrue(rep["ok"])
        self.assertEqual([g["index"] for g in rep["gpus"]], [1, 0])
        # the compositor entries are reported but not judged
        self.assertEqual(len(rep["compute_apps"]), 2)

    def test_busy_box_lists_every_reason(self):
        run = runner_for(gpu_rows(main_used=9000, main_temp=82),
                         apps_rows(f"{UUID_PEER}, 777, C:\\other\\trainer.exe, 4096\n"))
        procs = QUIET_PROCS + [(31, 4, "bztransmit64.exe"), (32, 4, "bzfilelist.exe"), (33, 4, "basalt.exe")]
        with self.assertRaises(hygiene.PreflightError) as cm:
            hygiene.preflight([1, 0], runner=run, procs=procs, memory={"total_gib": 159.7, "available_gib": 40.0})
        text = " | ".join(cm.exception.reasons)
        for fragment in ("82 C", "9000 MiB", "process 777 (trainer.exe) uses 4096 MiB on GPU 0", "bztransmit64.exe",
                         "bzfilelist.exe", "another Basalt process", "40.0 GiB"):
            self.assertIn(fragment, text)
        self.assertFalse(cm.exception.report["ok"])

    def test_process_on_an_unused_gpu_is_ignored(self):
        run = runner_for(gpu_rows(), apps_rows(f"{UUID_PEER}, 777, C:\\other\\trainer.exe, 4096\n"))
        rep = hygiene.preflight([1], runner=run, procs=QUIET_PROCS, memory=QUIET_RAM)
        self.assertTrue(rep["ok"])

    def test_missing_gpu_and_missing_tool(self):
        with self.assertRaises(hygiene.PreflightError) as cm:
            hygiene.preflight([3], runner=runner_for(gpu_rows(), apps_rows()), procs=QUIET_PROCS, memory=QUIET_RAM)
        self.assertIn("GPU 3 does not exist", cm.exception.reasons[0])
        with self.assertRaises(hygiene.PreflightError) as cm:
            hygiene.preflight([1], runner=lambda a: None, procs=QUIET_PROCS, memory=QUIET_RAM)
        self.assertIn("nvidia-smi could not be run", cm.exception.reasons[0])
        with self.assertRaises(hygiene.PreflightError):
            hygiene.preflight([1, 1], runner=runner_for(gpu_rows(), apps_rows()), procs=QUIET_PROCS,
                              memory=QUIET_RAM)


class LockTests(unittest.TestCase):
    def setUp(self):
        (WORK_DIR / "test-tmp").mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="lock-", dir=WORK_DIR / "test-tmp"))
        self.path = self.tmp / "gpu.lock"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def dead_pid(self) -> int:
        """The pid of a process that has already exited."""
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        time.sleep(0.05)
        return p.pid

    def test_exclusive_and_released(self):
        with hygiene.GpuLock(self.path, label="test") as lock:
            held = json.loads(self.path.read_text(encoding="utf-8"))
            self.assertEqual(held["pid"], os.getpid())
            self.assertEqual(held["label"], "test")
            with self.assertRaises(hygiene.GpuLockError):
                hygiene.GpuLock(self.path).acquire()       # same process, second lock: refused
            self.assertTrue(lock.held)
        self.assertFalse(self.path.exists())

    def test_live_holder_in_another_process_blocks(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            self.path.write_text(json.dumps({"pid": child.pid, "started": "now", "started_unix": time.time() + 5,
                                             "label": "other run"}), encoding="utf-8")
            with self.assertRaises(hygiene.GpuLockError) as cm:
                hygiene.GpuLock(self.path).acquire()
            self.assertIn(f"pid {child.pid}", str(cm.exception))
        finally:
            child.kill()
            child.wait()
        # once the holder is gone the same lock file is stale and gets taken over
        lock = hygiene.GpuLock(self.path).acquire()
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["pid"], os.getpid())
        lock.release()

    def test_stale_and_garbled_locks_are_replaced(self):
        self.path.write_text(json.dumps({"pid": self.dead_pid(), "started": "then", "started_unix": time.time()}),
                             encoding="utf-8")
        lock = hygiene.GpuLock(self.path).acquire()
        lock.release()
        self.path.write_text("{garbage", encoding="utf-8")
        lock = hygiene.GpuLock(self.path).acquire()
        self.assertTrue(lock.held)
        lock.release()
        self.assertEqual(list(self.tmp.iterdir()), [])     # no stale leftovers

    def test_reused_pid_is_stale(self):
        # A live pid whose process started after the lock was written is not the holder.
        self.path.write_text(json.dumps({"pid": os.getpid(), "started": "long ago", "started_unix": 1000.0}),
                             encoding="utf-8")
        if hygiene.process_started(os.getpid()) is None:
            self.skipTest("process start times are not readable here")
        lock = hygiene.GpuLock(self.path).acquire()
        lock.release()

    def test_lock_file_never_appears_half_written(self):
        # While the lock's JSON is being written, the lock path must not exist yet: a competitor that
        # found an empty or partial file there would read no holder and clear it as stale.
        seen = []
        real_dump = hygiene.json.dump

        def watching_dump(obj, f, *a, **kw):
            seen.append(self.path.exists())
            return real_dump(obj, f, *a, **kw)

        hygiene.json.dump = watching_dump
        try:
            lock = hygiene.GpuLock(self.path, label="t").acquire()
        finally:
            hygiene.json.dump = real_dump
        self.assertEqual(seen, [False])
        held = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual((held["pid"], held["label"]), (os.getpid(), "t"))
        self.assertTrue(held["exe"])
        lock.release()
        self.assertEqual(list(self.tmp.iterdir()), [])     # no temp file left behind

    def test_reused_pid_is_stale_when_the_start_time_is_unreadable(self):
        # Another user's process: no creation time, but a different program than the one that locked.
        info = {"pid": os.getpid(), "started": "then", "started_unix": time.time(), "exe": "someone-else.exe"}
        real = hygiene.process_started
        hygiene.process_started = lambda pid: None
        try:
            self.assertFalse(hygiene.GpuLock(self.path).holder_alive(info))
            # The same program (or no exe recorded, an older lock) still counts as the live holder.
            mine = hygiene._own_exe_name()
            self.assertTrue(hygiene.GpuLock(self.path).holder_alive(dict(info, exe=mine)))
            self.assertTrue(hygiene.GpuLock(self.path).holder_alive({k: v for k, v in info.items() if k != "exe"}))
        finally:
            hygiene.process_started = real

    def test_release_leaves_a_foreign_lock(self):
        lock = hygiene.GpuLock(self.path).acquire()
        self.path.write_text(json.dumps({"pid": 1, "started_unix": 1.0}), encoding="utf-8")
        lock.release()
        self.assertTrue(self.path.exists())


class PowerTests(unittest.TestCase):
    def setUp(self):
        (WORK_DIR / "test-tmp").mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="power-", dir=WORK_DIR / "test-tmp"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_energy_trapezoid(self):
        s = hygiene.PowerSampler(self.tmp / "p.csv", [1, 0])
        for k in range(5):                                  # samples at 0, 0.5, ..., 2.0 s
            s.add_sample(k * 0.5, 1, 100.0)                 # a flat 100 W
            s.add_sample(k * 0.5, 0, 10.0 * k)              # a ramp 0 -> 40 W
        self.assertAlmostEqual(s.energy_between(0.0, 2.0, gpus=[1]), 200.0)
        self.assertAlmostEqual(s.energy_between(0.0, 2.0, gpus=[0]), 40.0)
        self.assertAlmostEqual(s.energy_between(0.25, 0.75, gpus=[0]), 5.0)   # interpolated edges
        self.assertAlmostEqual(s.energy_between(0.0, 2.0), 240.0)
        self.assertAlmostEqual(s.energy_between(1.9, 2.6, gpus=[1]), 70.0)    # held flat within two intervals
        self.assertIsNone(s.energy_between(0.0, 5.0))                         # not covered
        self.assertIsNone(s.energy_between(2.0, 1.0))

    def test_sampler_process_writes_csv(self):
        # A stand-in for nvidia-smi --loop-ms: three rows per card with real timestamps.
        script = ("import time, datetime, sys\n"
                  "for i in range(3):\n"
                  "    ts = datetime.datetime.now().strftime('%Y/%m/%d %H:%M:%S.%f')[:-3]\n"
                  "    print(f'{ts}, 1, {100+i}.00, 40.0, 5, 1541', flush=True)\n"
                  "    print(f'{ts}, 0, [N/A], 36.0, 0, 0', flush=True)\n"
                  "    time.sleep(0.1)\n")
        path = self.tmp / "power.csv"
        with hygiene.PowerSampler(path, [1, 0], interval_ms=100, command=[sys.executable, "-c", script]) as s:
            deadline = time.time() + 10
            while s.rows_written < 3 and time.time() < deadline:
                time.sleep(0.05)
        self.assertEqual(s.rows_written, 3)
        self.assertEqual(s.rows_skipped, 3)                 # the N/A rows
        rows = results.load_power(path)
        self.assertEqual([r["power_w"] for r in rows], [100.0, 101.0, 102.0])
        self.assertTrue(all(r["gpu"] == 1 and -50.0 < r["t_ms"] < 5000.0 for r in rows))

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            hygiene.PowerSampler(self.tmp / "p.csv", [])
        with self.assertRaises(ValueError):
            hygiene.PowerSampler(self.tmp / "p.csv", [1], interval_ms=5)


class ProcessTests(unittest.TestCase):
    def test_tree_alive_and_kill(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            tree = hygiene.process_tree(os.getpid())
            self.assertIn(child.pid, tree)
            self.assertTrue(hygiene.pid_alive(child.pid))
            self.assertTrue(hygiene.kill_pid(child.pid))
            child.wait(timeout=10)
            self.assertFalse(hygiene.pid_alive(child.pid))
        finally:
            if child.poll() is None:
                child.kill()
        self.assertFalse(hygiene.pid_alive(-1))
        self.assertFalse(hygiene.kill_pid(os.getpid()))     # never ourselves

    def test_host_facts_and_keep_awake(self):
        facts = hygiene.host_facts()
        for k in ("os", "cpu", "ram_gib"):
            self.assertIn(k, facts)
        with hygiene.KeepAwake() as ka:
            self.assertEqual(ka.active, os.name == "nt")
        self.assertFalse(ka.active)


if __name__ == "__main__":
    unittest.main()
