"""Launcher: hardware configs, argument checks, and a full cold start and stop of the mock server."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

from specbench import REPO_ROOT, WORK_DIR, hygiene, launcher
from specbench.client import ChatClient
from specbench.launcher import LauncherError, Server, _port_open, config_gpus

ENGINE_DIR = Path(r"L:\models\basalt-speculative")
PORT = 18101
HW_DIR = REPO_ROOT / "configs" / "hw"


def engine_available() -> bool:
    return (ENGINE_DIR / "serve" / "server.py").is_file()


class ConfigTests(unittest.TestCase):
    def test_gpu_lists(self):
        with open(HW_DIR / "H1.json", "r", encoding="utf-8") as f:
            h1 = json.load(f)
        with open(HW_DIR / "H2.json", "r", encoding="utf-8") as f:
            h2 = json.load(f)
        self.assertEqual(config_gpus(h1), [1])
        self.assertEqual(config_gpus(h2), [1, 0])
        self.assertEqual(h2["models"][0]["gpu-mode"], "peer")
        for cfg in (h1, h2):
            self.assertEqual(cfg["version"], 2)
            self.assertNotIn("expert-profile-save", cfg["engine"])
            self.assertNotIn("expert-profile-save", cfg["models"][0])
        self.assertEqual(config_gpus({"models": [{"model": "m"}]}), [0])
        with self.assertRaises(LauncherError):
            config_gpus({"models": [{"model": "m", "gpu": "1,1"}]})
        with self.assertRaises(LauncherError):
            config_gpus({"models": [{"model": "m", "gpu": "all"}]})

    @unittest.skipUnless(engine_available(), "engine tree not present")
    def test_server_accepts_the_configs(self):
        # The engine's own config loader must take both files: key names, value forms, version.
        code = ("import sys\n"
                "from serve.config import build_parser, load_config_file\n"
                "ap = build_parser()\n"
                "for path in sys.argv[1:]:\n"
                "    c = load_config_file(path, ap)\n"
                "    print(len(c.models), ' '.join(c.server_argv))\n")
        cp = subprocess.run([sys.executable, "-c", code, str(HW_DIR / "H1.json"), str(HW_DIR / "H2.json")],
                            cwd=str(ENGINE_DIR), capture_output=True, text=True, timeout=60)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        lines = cp.stdout.strip().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(all("--port 8090" in line and "--totals-file none" in line for line in lines))

    def test_argument_checks(self):
        with self.assertRaises(LauncherError):
            Server(ENGINE_DIR / "nope", None, PORT, WORK_DIR, mock=True)
        if engine_available():
            with self.assertRaises(LauncherError):
                Server(ENGINE_DIR, None, 0, WORK_DIR, mock=True)
            with self.assertRaises(LauncherError):
                Server(ENGINE_DIR, None, PORT, WORK_DIR, mock=False, mock_scripts=["x"])
            with self.assertRaises(LauncherError):
                Server(ENGINE_DIR, HW_DIR / "missing.json", PORT, WORK_DIR, mock=False)

    @unittest.skipUnless(engine_available() and (ENGINE_DIR / "bin" / "basalt.exe").is_file(), "no engine binary")
    def test_real_command_line(self):
        s = Server(ENGINE_DIR, HW_DIR / "H2.json", 8090, WORK_DIR)
        cmd = s.command()
        self.assertEqual(cmd[1:4], ["serve", "--config", str((HW_DIR / "H2.json").resolve())])
        self.assertEqual(cmd[4:6], ["--python", sys.executable])
        self.assertEqual(s.gpus, [1, 0])
        env = s._env()
        self.assertTrue(env["PATH"].startswith(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64"))


@unittest.skipUnless(engine_available(), "engine tree not present")
class FailedStartTests(unittest.TestCase):
    """What start() leaves behind when it does not finish: nothing (no process is spawned here)."""

    def setUp(self):
        (WORK_DIR / "test-tmp").mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="launcher-fail-", dir=WORK_DIR / "test-tmp"))
        self.server = Server(ENGINE_DIR, None, PORT, self.tmp, mock=True)
        self.saved = (hygiene.process_tree, hygiene.kill_pid, launcher._port_open)

    def tearDown(self):
        hygiene.process_tree, hygiene.kill_pid, launcher._port_open = self.saved
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_an_interrupted_start_stops_the_tree(self):
        stops = []

        def interrupted():
            raise KeyboardInterrupt

        def failing_stop():
            stops.append(1)
            raise LauncherError("port still open")

        self.server._start = interrupted
        self.server.stop = failing_stop
        # The interrupt propagates (not the cleanup's own error) and the tree was stopped first.
        with self.assertRaises(KeyboardInterrupt):
            self.server.start()
        self.assertEqual(stops, [1])

    def test_cleanup_after_an_early_exit_finds_children_spawned_since_the_last_snapshot(self):
        # The root (100) exited; the engine (200) was spawned after the last poll's snapshot.
        root = types.SimpleNamespace(pid=100)
        self.server.proc = root
        self.server._tree = {100}
        trees, killed = [], []
        hygiene.process_tree = lambda pid: trees.append(pid) or {100, 200}
        hygiene.kill_pid = lambda pid: killed.append(pid)
        launcher._port_open = lambda port: False
        self.server._still_ours = lambda pid: pid == 200
        self.server._wait_dead = lambda timeout: []
        problems = self.server._cleanup_after_failed_start()
        if os.name == "nt":
            self.assertEqual(trees, [100])                  # a fresh snapshot of the dead root's children
            self.assertEqual(killed, [200])
        self.assertEqual(problems, [])
        self.assertIsNone(self.server.proc)

    def test_cleanup_reports_what_it_could_not_end(self):
        self.server.proc = types.SimpleNamespace(pid=100)
        self.server._tree = {100}
        hygiene.process_tree = lambda pid: {100, 200}
        hygiene.kill_pid = lambda pid: None
        launcher._port_open = lambda port: False
        self.server._still_ours = lambda pid: True
        self.server._wait_dead = lambda timeout: [200]
        problems = self.server._cleanup_after_failed_start()
        self.assertTrue(any("200" in p for p in problems), problems)


@unittest.skipUnless(engine_available(), "engine tree not present")
class MockServerTests(unittest.TestCase):
    def setUp(self):
        (WORK_DIR / "test-tmp").mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="launcher-", dir=WORK_DIR / "test-tmp"))
        if _port_open(PORT):
            self.skipTest(f"port {PORT} is busy")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_cold_start_and_full_stop(self):
        server = Server(ENGINE_DIR, None, PORT, self.tmp, mock=True)
        try:
            seconds = server.start()
            self.assertGreater(seconds, 0.0)
            self.assertLess(seconds, 60.0)
            h = ChatClient(server.base_url, "basalt", None).health()
            self.assertTrue(h["loaded"])
            tree = set(server._tree)
            self.assertIn(server.proc.pid, tree)
            # a second server on the same port is refused before it spawns
            with self.assertRaises(LauncherError):
                Server(ENGINE_DIR, None, PORT, self.tmp, mock=True).start()
        finally:
            server.stop()
        self.assertFalse(_port_open(PORT))
        self.assertTrue(all(not hygiene.pid_alive(p) for p in tree))
        log = server.log_path.read_text(encoding="utf-8", errors="replace")
        self.assertIn("--mock-engine", log)
        server.stop()                                       # stopping twice is harmless

    def test_context_manager_with_scripts(self):
        with Server(ENGINE_DIR, None, PORT, self.tmp, mock=True, mock_scripts=["Scripted reply here."]) as server:
            r = ChatClient(server.base_url, "basalt", "launcher-test").chat(
                [{"role": "user", "content": "hi"}], max_tokens=64)
            self.assertIsNone(r.error)
            self.assertIn("Scripted reply here.", r.content + r.reasoning)
        self.assertFalse(_port_open(PORT))


if __name__ == "__main__":
    unittest.main()
