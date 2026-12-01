"""abbench: balanced order, trace seeds, the budget planner, resume, and full mock runs of smoke.json.

The planner, order and seed tests need nothing but the fixtures.  The run tests
start the engine tree's mock server on port 18104 (no GPU) and need the
speculative modules (tools, agent, speculate); they skip with the reason when
any of those is missing.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

from specbench import REPO_ROOT, WORK_DIR, results, traces, workloads
from specbench import abbench
from specbench.client import ChatResult, ClientError
from specbench.abbench import (Bench, BenchError, balanced_order, build_cells, cell_key, estimate_total_s,
                               fit_budget, refine_estimates, select_sessions, stable_int, trace_seed, turn_trace,
                               typing_seconds)
from specbench.launcher import _port_open

ENGINE_DIR = Path(r"L:\models\basalt-speculative")
PORT = 18104
MATRIX_DIR = REPO_ROOT / "configs" / "matrix"
SMOKE = MATRIX_DIR / "smoke.json"
TIME_SCALE = 0.05          # typing at 1/20 of real time keeps a smoke run to seconds


def engine_available() -> bool:
    return (ENGINE_DIR / "serve" / "server.py").is_file()


def modules_missing() -> str | None:
    """Why a mock run cannot happen yet (a missing module), or None."""
    try:
        abbench.import_spec_modules()
    except BenchError as e:
        return str(e)
    return None


def load_all() -> dict:
    """Every workspace, validated."""
    return {w: workloads.load(w) for w in workloads.WORKSPACE_IDS}


def tmp_dir(prefix: str) -> Path:
    """A fresh scratch folder under work/test-tmp."""
    base = WORK_DIR / "test-tmp"
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=base))


def write_matrix(folder: Path, name: str, **fields) -> Path:
    """A matrix file in ``folder`` (defaults: H1, B0+FULL, 1 rep, core, 1 hour)."""
    m = {"hw": ["H1"], "configs": ["B0", "FULL"], "reps": 1, "sessions": "core", "budget_hours": 1.0}
    m.update(fields)
    p = folder / f"{name}.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(m, f)
    return p


# ===========================================================================
# Order balancing
# ===========================================================================

class OrderTests(unittest.TestCase):
    CONFIGS = ["B0", "S1", "S23", "S5", "S123", "FULL"]

    def test_forward_reversed_then_seeded_shuffle(self):
        self.assertEqual(balanced_order(self.CONFIGS, 1), self.CONFIGS)
        self.assertEqual(balanced_order(self.CONFIGS, 2), self.CONFIGS[::-1])
        r3 = balanced_order(self.CONFIGS, 3, salt="H1")
        self.assertEqual(sorted(r3), sorted(self.CONFIGS))                  # a permutation
        self.assertEqual(r3, balanced_order(self.CONFIGS, 3, salt="H1"))    # reproducible
        later = [tuple(balanced_order(self.CONFIGS, r, salt="H1")) for r in range(3, 9)]
        self.assertGreater(len(set(later)), 1, "later repetitions should not all share one order")
        with self.assertRaises(ValueError):
            balanced_order(self.CONFIGS, 0)

    def test_two_repetitions_cancel_linear_drift(self):
        # A config's mean position over reps 1 and 2 is the same for every config,
        # so a drift that grows linearly with time adds the same to each.
        pos = {c: 0 for c in self.CONFIGS}
        for rep in (1, 2):
            for i, c in enumerate(balanced_order(self.CONFIGS, rep)):
                pos[c] += i
        self.assertEqual(len(set(pos.values())), 1, pos)

    def test_cells_run_hw_then_rep_then_balanced_configs(self):
        sessions = [{"workspace": "cpp", "session": "cpp-qa-1", "core": True}]
        cells = build_cells(["H1", "H2"], ["B0", "S1", "FULL"], 3, sessions)
        self.assertEqual(len(cells), 18)
        self.assertEqual([c["hw"] for c in cells], ["H1"] * 9 + ["H2"] * 9)
        self.assertEqual([c["config"] for c in cells[:6]], ["B0", "S1", "FULL", "FULL", "S1", "B0"])
        self.assertEqual([c["rep"] for c in cells[:9]], [1, 1, 1, 2, 2, 2, 3, 3, 3])
        # Each cell owns its session list (a later drop must not reach other cells).
        cells[0]["sessions"].clear()
        self.assertEqual(len(cells[1]["sessions"]), 1)


# ===========================================================================
# Trace seeds
# ===========================================================================

class SeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ws = load_all()

    def test_seed_depends_on_workspace_session_turn_only(self):
        a = trace_seed("cpp", "cpp-qa-1", 0)
        self.assertEqual(a, trace_seed("cpp", "cpp-qa-1", 0))
        self.assertNotEqual(a, trace_seed("cpp", "cpp-qa-1", 1))
        self.assertNotEqual(a, trace_seed("cpp", "cpp-qa-2", 0))
        self.assertNotEqual(a, trace_seed("pyml", "cpp-qa-1", 0))
        self.assertEqual(a, stable_int("trace|cpp|cpp-qa-1|0"))

    def test_seed_is_the_same_in_another_interpreter(self):
        # String hashing is randomised per process; the seed must not be.
        code = "from specbench.abbench import trace_seed; print(trace_seed('book', 'book-qa-1', 1))"
        env = dict(os.environ, PYTHONHASHSEED="12345")
        cp = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT / "harness"), env=env,
                            capture_output=True, text=True, timeout=60)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        self.assertEqual(int(cp.stdout.strip()), trace_seed("book", "book-qa-1", 1))

    def test_every_config_sees_the_same_trace(self):
        # Two plans with different configs and repetitions give identical typing for every turn.
        sessions = select_sessions("all", self.ws)
        t1 = typing_seconds(self.ws, sessions)
        t2 = typing_seconds(self.ws, sessions)
        self.assertEqual(t1, t2)
        for ref in sessions:
            ws = self.ws[ref["workspace"]]
            s = ws.session(ref["session"])
            for i, turn in enumerate(s["turns"]):
                ev = turn_trace(ws, s, i)
                self.assertEqual(ev, turn_trace(ws, s, i))
                paste = abbench.turn_paste_text(ws, turn)
                self.assertEqual(traces.apply_events(ev), traces.final_text(turn["user"], turn["typing"], paste))

    def test_time_scale_scales_typing_only(self):
        sessions = select_sessions(["cpp-qa-1"], self.ws)
        full = typing_seconds(self.ws, sessions, 1.0)[("cpp", "cpp-qa-1")]
        fast = typing_seconds(self.ws, sessions, 0.1)[("cpp", "cpp-qa-1")]
        for a, b in zip(full, fast):
            self.assertAlmostEqual(a * 0.1, b, places=9)


# ===========================================================================
# Budget planner
# ===========================================================================

class BudgetTests(unittest.TestCase):
    EST = {"start_s": 60.0, "turn_s": 10.0, "session_s": 0.0}

    def setUp(self):
        # Two core and two non-core sessions, every turn 20 s of typing.
        self.sessions = [{"workspace": "cpp", "session": n, "core": core}
                         for n, core in (("c1", True), ("c2", True), ("n1", False), ("n2", False))]
        self.typing = {("cpp", s["session"]): [20.0, 20.0] for s in self.sessions}
        # One cell: 60 + 4 sessions * 2 turns * 30 s = 300 s.

    def cells(self, reps: int, configs=("B0", "FULL")) -> list:
        return build_cells(["H1"], list(configs), reps, self.sessions)

    def test_fits_drops_nothing(self):
        cells = self.cells(3)
        self.assertEqual(fit_budget(cells, 6 * 300.0, self.typing, self.EST), [])
        self.assertEqual(len(cells), 6)

    def test_drops_repetitions_first_never_below_two(self):
        cells = self.cells(4)
        drops = fit_budget(cells, 4 * 300.0, self.typing, self.EST)
        self.assertEqual([(d["what"], d.get("rep")) for d in drops], [("repetition", 4), ("repetition", 3)])
        self.assertEqual(sorted({c["rep"] for c in cells}), [1, 2])
        self.assertEqual(sorted(drops[0]["cells"]), ["H1-B0-r4", "H1-FULL-r4"])
        self.assertTrue(all(len(c["sessions"]) == 4 for c in cells))

    def test_then_non_core_sessions_last_first(self):
        cells = self.cells(3)
        # 4 cells at 300 s = 1200 s are left after rep 3; one non-core session saves 4 * 60 s.
        drops = fit_budget(cells, 1000.0, self.typing, self.EST)
        self.assertEqual([(d["what"], d.get("rep"), d.get("session")) for d in drops],
                         [("repetition", 3, None), ("session", None, "n2")])
        for c in cells:
            self.assertEqual([s["session"] for s in c["sessions"]], ["c1", "c2", "n1"])
        self.assertEqual(drops[1]["cells"], ["H1-B0-r1", "H1-FULL-r1", "H1-FULL-r2", "H1-B0-r2"])
        self.assertAlmostEqual(drops[1]["estimate_after_s"], 960.0)

    def test_core_sessions_are_never_dropped(self):
        cells = self.cells(2)
        drops = fit_budget(cells, 10.0, self.typing, self.EST)
        self.assertEqual([d["what"] for d in drops], ["session", "session", "over_budget"])
        self.assertTrue(all([s["session"] for s in c["sessions"]] == ["c1", "c2"] for c in cells))
        self.assertIn("nothing more may be dropped", drops[-1]["note"])

    def test_one_repetition_matrix_keeps_its_repetition(self):
        cells = self.cells(1)
        drops = fit_budget(cells, 100.0, self.typing, self.EST)
        self.assertNotIn("repetition", [d["what"] for d in drops])
        self.assertEqual(len(cells), 2)

    def test_started_cells_are_left_alone(self):
        cells = self.cells(3)
        started = {cell_key(cells[4])}                     # a cell of repetition 3 has started
        rep = cells[4]["rep"]
        drops = fit_budget(cells, 600.0, self.typing, self.EST, started=started)
        self.assertNotIn("repetition", [d["what"] for d in drops])
        # Every cell of the started repetition keeps all its sessions, so its configs stay comparable...
        self.assertTrue(all(len(c["sessions"]) == 4 for c in cells if c["rep"] == rep))
        # ...and the other repetitions lose the non-core sessions from every config alike.
        self.assertTrue(all(len(c["sessions"]) == 2 for c in cells if c["rep"] != rep))
        self.assertEqual(drops[-1]["what"], "over_budget")

    def test_a_session_goes_from_every_config_of_a_repetition_or_from_none(self):
        # B0 of repetition 1 has started (a resumed run): FULL of repetition 1 must keep n2 as well.
        cells = self.cells(2)
        b0_r1 = next(c for c in cells if c["config"] == "B0" and c["rep"] == 1)
        # Left to run: FULL r1 and both cells of r2, 900 s; the budget forces both non-core sessions out of r2.
        drops = fit_budget(cells, 700.0, self.typing, self.EST, started={cell_key(b0_r1)})
        by_rep: dict = {}
        for c in cells:
            by_rep.setdefault(c["rep"], set()).add(tuple(s["session"] for s in c["sessions"]))
        self.assertTrue(all(len(v) == 1 for v in by_rep.values()), by_rep)
        self.assertEqual(len(next(iter(by_rep[1]))), 4)
        self.assertEqual(len(next(iter(by_rep[2]))), 2)
        self.assertEqual([d["what"] for d in drops], ["session", "session"])

    def test_estimates_are_refined_from_measured_cells(self):
        done = [{"start_s": 40.0, "turn_overheads_s": [2.0, 4.0], "session_overheads_s": [1.0]},
                {"start_s": 50.0, "turn_overheads_s": [6.0], "session_overheads_s": []}]
        est = refine_estimates(self.EST, done)
        self.assertEqual(est, {"start_s": 45.0, "turn_s": 4.0, "session_s": 1.0})
        self.assertEqual(refine_estimates(self.EST, []), self.EST)
        self.assertAlmostEqual(estimate_total_s(self.cells(1), self.typing, est), 2 * (45 + 4 * 1 + 8 * 24))

    def test_bench_logs_drops_to_console_and_manifest(self):
        if not engine_available():
            self.skipTest("engine tree not present")
        tmp = tmp_dir("abbench-budget-")
        try:
            # Six configs, three repetitions, every session, five minutes: reps and sessions must go.
            m = write_matrix(tmp, "tight", configs=["B0", "S1", "S23", "S5", "S123", "FULL"], reps=3,
                             sessions="all", budget_hours=0.5)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = Bench(m, ENGINE_DIR, tmp / "out", mock=True, dry_run=True).run()
            self.assertEqual(code, 0)
            text = out.getvalue()
            self.assertIn("budget: dropped repetition 3 of H1 (6 cells)", text)
            self.assertIn("budget: dropped non-core session", text)
            self.assertFalse((tmp / "out").exists(), "a dry run writes nothing")
            # The same plan, prepared for real, carries the drops into plan.json and the manifest.
            b = Bench(m, ENGINE_DIR, tmp / "out", mock=True)
            b.prepare()
            with open(b.run_dir / "plan.json", "r", encoding="utf-8") as f:
                plan = json.load(f)
            whats = [d["what"] for d in plan["dropped"]]
            self.assertEqual(whats[0], "repetition")
            self.assertTrue(all(w == "session" for w in whats[1:]))
            first_session = whats.index("session")
            self.assertTrue(all(w == "repetition" for w in whats[:first_session]))
            manifest = b._base_manifest()
            self.assertEqual(manifest["budget"]["dropped"], plan["dropped"])
            results.validate_manifest(manifest)
            dropped = {d["session"] for d in plan["dropped"] if d["what"] == "session"}
            for c in plan["cells"]:
                self.assertFalse(dropped & {s["session"] for s in c["sessions"]})
                self.assertTrue(all(s["core"] or s["session"] not in dropped for s in c["sessions"]))
        finally:
            workloads.remove_tree(tmp)


# ===========================================================================
# Server profiles: the effective server config of each (hw, config)
# ===========================================================================

class ServerProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tmp_dir("abbench-profile-")
        self.base_path = self.tmp / "H1.json"
        self.base = {"version": 2, "engine": {"max-context": 65536},
                     "models": [{"model": str(self.tmp / "m.basalt"), "alias": "flash-next", "gpu": "1"}]}

    def tearDown(self):
        workloads.remove_tree(self.tmp)

    def test_base_configs_start_from_the_hardware_file_itself(self):
        for cfg in ("B0", "S1", "S23", "S123"):
            path, eff, profile = abbench.write_profile_config("H1", cfg, self.base_path, self.base, self.tmp / "out")
            self.assertEqual((path, eff, profile), (self.base_path, self.base, "base"))
        self.assertFalse((self.tmp / "out").exists())

    def test_cache_configs_share_one_written_copy(self):
        out = self.tmp / "out"
        paths = set()
        for cfg in ("B0C", "S5", "FULL"):
            path, eff, profile = abbench.write_profile_config("H1", cfg, self.base_path, self.base, out)
            paths.add(path)
            self.assertEqual(profile, "cache")
            self.assertEqual(eff["engine"]["conversation-cache-mib"], 8192)
        self.assertEqual(paths, {out / "H1-cache.json"})
        with open(out / "H1-cache.json", "r", encoding="utf-8") as f:
            self.assertEqual(json.load(f), results.effective_server_config(self.base, "FULL"))
        self.assertNotIn("conversation-cache-mib", self.base["engine"])      # the hardware profile is untouched
        # Written again with the same bytes (a resumed run) leaves the file alone.
        before = (out / "H1-cache.json").stat().st_mtime_ns
        abbench.write_profile_config("H1", "FULL", self.base_path, self.base, out)
        self.assertEqual((out / "H1-cache.json").stat().st_mtime_ns, before)

    def test_an_existing_copy_with_other_bytes_is_never_overwritten(self):
        out = self.tmp / "out"
        abbench.write_profile_config("H1", "FULL", self.base_path, self.base, out)
        before = (out / "H1-cache.json").read_bytes()
        # The hardware profile changed between two invocations of one run.
        changed = json.loads(json.dumps(self.base))
        changed["engine"]["max-context"] = 32768
        with self.assertRaises(BenchError) as cm:
            abbench.write_profile_config("H1", "FULL", self.base_path, changed, out)
        self.assertIn(str(out / "H1-cache.json"), str(cm.exception))
        self.assertEqual((out / "H1-cache.json").read_bytes(), before)

    def test_a_relative_model_path_cannot_be_copied(self):
        rel = dict(self.base, models=[{"model": "m.basalt"}])
        with self.assertRaises(BenchError):
            abbench.write_profile_config("H1", "FULL", self.base_path, rel, self.tmp / "out")
        with self.assertRaises(BenchError):
            abbench.write_profile_config("H1", "S9", self.base_path, self.base, self.tmp / "out")

    def test_every_path_key_the_server_resolves_must_be_absolute(self):
        # tokenizer and image-dir, in the engine section, a model entry or the server section, under any
        # spelling the server accepts, are resolved against the copy's folder just as model is.
        model = str(self.tmp / "m.basalt")
        cases = [
            dict(self.base, engine={"max-context": 65536, "tokenizer": "tok.json"}),
            dict(self.base, engine={"max-context": 65536, "Image_Dir": "imgs"}),
            dict(self.base, models=[{"model": model, "tokenizer": "tok.json"}]),
            dict(self.base, models=[{"model": model, "--image-dir": ["imgs"]}]),
            dict(self.base, server={"image-dir": "imgs"}),
        ]
        for cfg in cases:
            with self.assertRaises(BenchError, msg=json.dumps(cfg)):
                abbench.write_profile_config("H1", "FULL", self.base_path, cfg, self.tmp / "out")
        self.assertFalse((self.tmp / "out").exists())                # nothing written for a refused copy
        # Absolute ones are fine, and the base profile (no copy) never checks.
        ok = dict(self.base, engine={"tokenizer": str(self.tmp / "tok.json")},
                  models=[{"model": model, "image-dir": str(self.tmp / "imgs")}])
        abbench.write_profile_config("H1", "FULL", self.base_path, ok, self.tmp / "out")
        abbench.write_profile_config("H1", "B0", self.base_path, cases[0], self.tmp / "out")

    def test_a_model_entry_that_overrides_the_overlay_is_refused(self):
        # A model entry's settings win over the engine section, so the overlay would not apply to it.
        model = str(self.tmp / "m.basalt")
        for key in ("conversation-cache-mib", "conversation_cache_mib"):
            cfg = dict(self.base, models=[{"model": model, key: 0}])
            with self.assertRaises(BenchError) as cm:
                abbench.write_profile_config("H1", "S5", self.base_path, cfg, self.tmp / "out")
            self.assertIn("override", str(cm.exception))
        # On the base profile there is no overlay to override.
        abbench.write_profile_config("H1", "B0", self.base_path, cfg, self.tmp / "out")

    def test_shipped_hardware_profiles_take_the_overlay(self):
        for hw in ("H1", "H2"):
            path, base = abbench.load_hw_config(hw, REPO_ROOT / "configs" / "hw")
            out = self.tmp / "out"
            cpath, eff, profile = abbench.write_profile_config(hw, "FULL", path, base, out)
            self.assertEqual(cpath, out / f"{hw}-cache.json")
            self.assertEqual({k: v for k, v in eff["engine"].items() if k != "conversation-cache-mib"},
                             base["engine"])


# ===========================================================================
# Matrix files
# ===========================================================================

class MatrixTests(unittest.TestCase):
    def test_shipped_matrices(self):
        smoke = abbench.load_matrix(SMOKE)
        self.assertEqual((smoke["hw"], smoke["configs"], smoke["reps"]), (["H1"], ["B0", "FULL"], 1))
        self.assertEqual(len(smoke["sessions"]), 1)
        h1 = abbench.load_matrix(MATRIX_DIR / "night-h1.json")
        self.assertEqual((h1["hw"], h1["configs"], h1["reps"], h1["sessions"], h1["budget_hours"]),
                         (["H1"], ["B0", "B0C", "S1", "S5", "S123", "FULL"], 2, "core", 3.7))
        h2 = abbench.load_matrix(MATRIX_DIR / "night-h2.json")
        self.assertEqual((h2["hw"], h2["configs"], h2["reps"], h2["sessions"], h2["budget_hours"]),
                         (["H2"], ["B0", "FULL"], 2, "core", 1.2))
        ws = load_all()
        self.assertEqual(len(select_sessions(smoke["sessions"], ws)), 1)
        self.assertEqual(len(select_sessions("core", ws)), 14)

    def test_bad_matrices_are_refused_with_every_reason(self):
        tmp = tmp_dir("abbench-matrix-")
        try:
            bad = write_matrix(tmp, "bad", hw=["H9"], configs=["B0", "S7"], reps=0, sessions="some",
                               budget_hours=-1)
            with self.assertRaises(BenchError) as cm:
                abbench.load_matrix(bad)
            msg = str(cm.exception)
            for part in ("H9", "S7", "reps", "sessions", "budget_hours"):
                self.assertIn(part, msg)
            with self.assertRaises(BenchError):
                select_sessions(["no-such-session"], load_all())
        finally:
            workloads.remove_tree(tmp)

    @unittest.skipUnless(engine_available(), "engine tree not present")
    def test_time_scale_is_for_mock_runs_only(self):
        with self.assertRaises(BenchError):
            Bench(SMOKE, ENGINE_DIR, WORK_DIR / "test-tmp" / "unused", mock=False, time_scale=0.5)

    @unittest.skipUnless(engine_available(), "engine tree not present")
    def test_mock_scripts_are_for_mock_runs_only(self):
        out = WORK_DIR / "test-tmp" / "unused"
        with self.assertRaises(BenchError):
            Bench(SMOKE, ENGINE_DIR, out, mock=False, mock_scripts=["reply"])
        with self.assertRaises(BenchError):
            Bench(SMOKE, ENGINE_DIR, out, mock=True, mock_scripts=["", "reply"])
        # the shipped script files read back as one text each
        script = REPO_ROOT / "configs" / "mock" / "cpp-grep-loop.txt"
        texts = abbench.read_mock_scripts([str(script)])
        self.assertEqual(len(texts), 1)
        self.assertIn("<tool_call>", texts[0])
        self.assertLess(len(texts[0].encode("utf-8")), 256)     # under the speculator's cap in mock tokens
        with self.assertRaises(BenchError):
            abbench.read_mock_scripts([str(REPO_ROOT / "configs" / "mock" / "no-such-script.txt")])


# ===========================================================================
# Resume
# ===========================================================================

@unittest.skipUnless(engine_available(), "engine tree not present")
class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tmp_dir("abbench-resume-")
        self.out = self.tmp / "out"

    def tearDown(self):
        workloads.remove_tree(self.tmp)

    def test_resume_skips_complete_cells(self):
        first = Bench(SMOKE, ENGINE_DIR, self.out, mock=True, time_scale=TIME_SCALE)
        first.prepare()
        cells = first.plan["cells"]
        self.assertEqual([cell_key(c) for c in cells], [("H1", "B0", 1), ("H1", "FULL", 1)])
        # Mark the first cell complete in the ledger, as a finished cell does.
        first._state("cell_done", hw="H1", config="B0", rep=1, status="ok", start_s=3.0, duration_s=5.0,
                     turn_overheads_s=[0.2], session_overheads_s=[0.1])
        again = Bench(SMOKE, ENGINE_DIR, self.out, mock=True, time_scale=TIME_SCALE)
        again.prepare()
        self.assertTrue(again.resumed)
        self.assertEqual(again.run_dir, first.run_dir)
        self.assertEqual(set(again.done), {("H1", "B0", 1)})
        pending = [cell_key(c) for c in again.plan["cells"] if cell_key(c) not in again.done]
        self.assertEqual(pending, [("H1", "FULL", 1)])
        # --out may also name the run folder itself.
        direct = Bench(SMOKE, ENGINE_DIR, first.run_dir, mock=True, time_scale=TIME_SCALE)
        direct.prepare()
        self.assertEqual(direct.run_dir, first.run_dir)
        # A finished run is not resumed: the same command starts a new one.
        first._state("run_done")
        fresh = Bench(SMOKE, ENGINE_DIR, self.out, mock=True, time_scale=TIME_SCALE, dry_run=True)
        fresh.prepare()
        self.assertFalse(fresh.resumed)
        # Different flags on the same run folder are refused.
        with self.assertRaises(BenchError):
            Bench(SMOKE, ENGINE_DIR, first.run_dir, mock=True, time_scale=0.5).prepare()

    # -- server profiles on resume ------------------------------------------------------------------

    def _hw_copy(self) -> Path:
        """A private configs/hw folder (H1 and H2 copied) the test may change between invocations."""
        hw = self.tmp / "hw"
        hw.mkdir(parents=True, exist_ok=True)
        for name in ("H1.json", "H2.json"):
            (hw / name).write_bytes((REPO_ROOT / "configs" / "hw" / name).read_bytes())
        return hw

    def _started_run(self, hw_dir: Path, with_profiles: bool = True) -> Bench:
        """A run with its manifest written (server profiles recorded or not) and its first cell done."""
        first = Bench(SMOKE, ENGINE_DIR, self.out, mock=True, time_scale=TIME_SCALE, hw_dir=hw_dir)
        first.prepare()
        first.manifest = first._base_manifest()
        if with_profiles:
            first.manifest["server_profiles"] = first._prepare_server_profiles()
        first._save_manifest()
        first._state("cell_done", hw="H1", config="B0", rep=1, status="ok", start_s=3.0, duration_s=5.0,
                     turn_overheads_s=[0.2], session_overheads_s=[0.1])
        return first

    def _run_quiet(self, bench: Bench) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = bench.run()
        return code, out.getvalue()

    def test_resume_with_the_same_server_profiles_goes_on(self):
        hw = self._hw_copy()
        first = self._started_run(hw)
        copy_file = first.run_dir / "server-configs" / "H1-cache.json"
        before = copy_file.stat().st_mtime_ns
        again = Bench(SMOKE, ENGINE_DIR, self.out, mock=True, time_scale=TIME_SCALE, hw_dir=hw)
        again.prepare()
        self.assertTrue(again.resumed)
        entry = again._prepare_server_profiles()
        self.assertEqual(entry, first.manifest["server_profiles"])
        self.assertEqual(copy_file.stat().st_mtime_ns, before)              # the copy is not rewritten

    def test_resume_refuses_changed_server_profiles(self):
        hw = self._hw_copy()
        first = self._started_run(hw)
        manifest_before = (first.run_dir / "manifest.json").read_bytes()
        copy_before = (first.run_dir / "server-configs" / "H1-cache.json").read_bytes()
        # The hardware profile changes between the two invocations of the run.
        cfg = json.loads((hw / "H1.json").read_text(encoding="utf-8"))
        cfg["engine"]["max-context"] = 32768
        (hw / "H1.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        code, text = self._run_quiet(Bench(SMOKE, ENGINE_DIR, self.out, mock=True, time_scale=TIME_SCALE,
                                           hw_dir=hw))
        self.assertEqual(code, 1, text)
        self.assertIn("server profile of H1/B0, H1/FULL differs", text)
        # Nothing of the run was touched: manifest and the profile copy keep their bytes.
        self.assertEqual((first.run_dir / "manifest.json").read_bytes(), manifest_before)
        self.assertEqual((first.run_dir / "server-configs" / "H1-cache.json").read_bytes(), copy_before)
        # The profile table itself changing (a cache size of 4096 instead of 8192) is refused the same way.
        (hw / "H1.json").write_bytes((REPO_ROOT / "configs" / "hw" / "H1.json").read_bytes())
        saved = dict(results.SERVER_PROFILES["cache"])
        results.SERVER_PROFILES["cache"]["conversation-cache-mib"] = 4096
        try:
            again = Bench(SMOKE, ENGINE_DIR, self.out, mock=True, time_scale=TIME_SCALE, hw_dir=hw)
            again.prepare()
            with self.assertRaises(BenchError) as cm:
                again._prepare_server_profiles()
            self.assertIn("H1/FULL", str(cm.exception))
            self.assertNotIn("H1/B0,", str(cm.exception))
        finally:
            results.SERVER_PROFILES["cache"].clear()
            results.SERVER_PROFILES["cache"].update(saved)

    def test_resume_refuses_a_run_whose_cells_ran_without_profiles(self):
        # A run started before server profiles existed: its finished cells ran on the unchanged hardware
        # config, so its remaining cache-profile cells would run on another server.
        hw = self._hw_copy()
        first = self._started_run(hw, with_profiles=False)
        code, text = self._run_quiet(Bench(SMOKE, ENGINE_DIR, self.out, mock=True, time_scale=TIME_SCALE,
                                           hw_dir=hw))
        self.assertEqual(code, 1, text)
        self.assertIn("before server profiles were recorded", text)
        self.assertFalse((first.run_dir / "server-configs").exists())
        self.assertNotIn("server_profiles", results.load_manifest(first.run_dir))

    def test_interrupted_cell_runs_again(self):
        b = Bench(SMOKE, ENGINE_DIR, self.out, mock=True, time_scale=TIME_SCALE)
        b.prepare()
        partial = b.run_dir / "partial"
        partial.mkdir()
        (partial / "H1-B0-r1.jsonl").write_text("{}\n", encoding="utf-8")
        again = Bench(SMOKE, ENGINE_DIR, self.out, mock=True, time_scale=TIME_SCALE)
        again.prepare()
        with contextlib.redirect_stdout(io.StringIO()):
            again._recover_torn_cells()
        self.assertFalse((partial / "H1-B0-r1.jsonl").exists())
        self.assertEqual(len(list(partial.glob("H1-B0-r1.aborted-*.jsonl"))), 1)
        self.assertEqual(again.done, {})


    def test_torn_cell_restores_missing_records_and_details(self):
        # A crash in the middle of the end-of-cell append: one record of two reached turns.jsonl, no details.
        b = Bench(SMOKE, ENGINE_DIR, self.out, mock=True, time_scale=TIME_SCALE)
        b.prepare()
        recs = [fake_record(b.run_id, turn=t) for t in (0, 1)]
        details = [{k: r[k] for k in ("run_id", "hw", "config", "rep", "workspace", "session", "turn")}
                   for r in recs]
        results.TurnsWriter(b.run_dir, b.run_id).append(recs[0])
        partial = b.run_dir / "partial"
        partial.mkdir()
        abbench.append_jsonl(partial / "H1-B0-r1.jsonl", {"record": recs[0], "detail": details[0]})
        abbench.append_jsonl(partial / "H1-B0-r1.jsonl", {"record": recs[1], "detail": details[1]})
        again = Bench(SMOKE, ENGINE_DIR, self.out, mock=True, time_scale=TIME_SCALE)
        again.prepare()
        with contextlib.redirect_stdout(io.StringIO()):
            again._recover_torn_cells()
        # Both records and both details are there exactly once, and the cell counts as done.
        turns = results.load_turns(b.run_dir / "turns.jsonl")
        self.assertEqual(sorted(t["turn"] for t in turns), [0, 1])
        spec = abbench.read_jsonl(b.run_dir / "speculation.jsonl")
        self.assertEqual(sorted(d["turn"] for d in spec), [0, 1])
        self.assertIn(("H1", "B0", 1), again.done)
        self.assertFalse((partial / "H1-B0-r1.jsonl").exists())
        # Recovering again changes nothing (no duplicates).
        (partial / "H1-B0-r1.jsonl").write_text("", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            again._recover_torn_cells()
        self.assertEqual(len(results.load_turns(b.run_dir / "turns.jsonl")), 2)


def fake_record(run_id: str, turn: int = 0, config: str = "B0") -> dict:
    """A valid turns.jsonl record of the smoke matrix's cpp-qa-1 session."""
    speculation = results.blank_speculation()
    return {"run_id": run_id, "hw": "H1", "config": config, "rep": 1, "workspace": "cpp", "session": "cpp-qa-1",
            "turn": turn, "typing": "typed", "typing_ms": 1000, "ttft_ms": 10.0, "wall_ms": 20.0, "round_trips": 0,
            "requests": [], "tool_calls": [], "speculation": speculation,
            "checks": {"passed": 0, "total": 0, "failed": []}, "energy_j": None,
            "answer_sha256": results.answer_digest(""), "answer": ""}


# ===========================================================================
# One turn, with stand-ins for the agent, the speculation layer, the client
# and the power sampler (no server)
# ===========================================================================

class FakeTurn:
    """What Agent.run_turn returns, reduced to what abbench reads."""

    def __init__(self, t_enter: float, error: str | None = None):
        now = time.perf_counter()
        # One streamed request: first token 5 ms after Enter, done 10 ms after.
        self.chat_results = [ChatResult(t_send=t_enter, t_first=t_enter + 0.005, t_end=max(now, t_enter + 0.010),
                                        content="done")]
        self.answer = "done"
        self.error = error
        self.stop = "error" if error else "answer"
        self.history = []
        self.tool_calls = []

    def tool_call_records(self) -> list:
        return []


class FakeAgent:
    """Runs no model: returns a FakeTurn, optionally failed."""

    def __init__(self, error: str | None = None, work_s: float = 0.0):
        self.error = error
        self.work_s = work_s                             # how long the turn's requests take, in real seconds
        self.max_tokens = None
        self.t_enter = None
        self.context_block = None

    def run_turn(self, history, text, context_block, t_enter=None):
        self.t_enter, self.context_block = t_enter, context_block
        if self.work_s > 0:
            time.sleep(self.work_s)                      # past the fake request's end, as a real turn would be
        return FakeTurn(t_enter, self.error)


class FakeSpec:
    """The speculation layer's turn interface with fixed answers."""

    def __init__(self, stats: dict | None = None, timed_out: bool = False, block: str = ""):
        self._stats = stats or {}
        self.turn_end_histories = []                     # the history passed to each on_turn_end
        self.turn_end_times = []                         # perf_counter() at each on_turn_end
        self.state = types.SimpleNamespace(context_block=block, wait_timed_out=timed_out, waited_ms=1.0,
                                           cancelled=None, context_files=[])

    def on_draft(self, history, draft, paste=False):
        pass

    def on_enter(self, history, text):
        return self.state

    def on_turn_end(self, tr, history=None):
        self.turn_end_histories.append(history)
        # When the turn-end ahead read would be queued: the moment its GPU work starts.
        self.turn_end_times.append(time.perf_counter())
        return dict(self._stats)


class FakeClient:
    """tokenize() only: one token per word, or a ClientError."""

    def __init__(self, fail: bool = False):
        self.fail = fail

    def tokenize(self, text):
        if self.fail:
            raise ClientError("tokenize: server down")
        return text.split()


class FakeSampler:
    """Energy is the window length in seconds; every window asked for is kept."""

    def __init__(self):
        self.windows = []

    def energy_between(self, t0, t1):
        self.windows.append((t0, t1))
        return t1 - t0


class TurnTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tmp_dir("abbench-turn-")
        self.ws = workloads.load("cpp")
        self.session = self.ws.session("cpp-qa-1")
        self.box = self.tmp / "box"
        workloads.sandbox(self.ws, self.box)
        # A Bench with only what _run_turn reads: no matrix, no run folder, events kept in memory.
        self.bench = Bench.__new__(Bench)
        self.bench.time_scale = TIME_SCALE
        self.bench.run_id = "20261201T120000Z-turn"
        self.bench.sampler = FakeSampler()
        self.events = []
        self.bench._event = lambda kind, **f: self.events.append((kind, f))

    def tearDown(self):
        workloads.remove_tree(self.tmp)

    def run_turn(self, agent, spec=None, client=None, config="S1", ti=0, t_window=None):
        """_run_turn's (record, detail, history, ok); its t_end is kept in self.t_end."""
        cell = {"hw": "H1", "config": config, "rep": 1}
        ref = {"workspace": "cpp", "session": "cpp-qa-1"}
        with contextlib.redirect_stdout(io.StringIO()):
            rec, detail, hist, ok, self.t_end = self.bench._run_turn(
                cell, ref, self.ws, self.session, ti, agent, spec, client or FakeClient(), [], self.box,
                {"turn_overheads_s": []}, t_window=t_window)
        return rec, detail, hist, ok

    def test_a_good_turn_measures_energy_from_the_first_keystroke(self):
        agent = FakeAgent()
        rec, detail, _hist, ok = self.run_turn(agent, FakeSpec())
        self.assertTrue(ok)
        results.validate_turn(rec)
        self.assertIsNotNone(rec["ttft_ms"])
        self.assertIsNotNone(rec["wall_ms"])
        # Two windows: the whole turn (from the first key) for the record, Enter to end for the detail.
        (t0, t_end), (t_enter, t_end2) = self.bench.sampler.windows
        self.assertEqual(t_end, t_end2)
        self.assertAlmostEqual(t_enter, agent.t_enter)
        self.assertLess(t0, t_enter)
        self.assertAlmostEqual(rec["energy_j"], t_end - t0)
        self.assertAlmostEqual(detail["energy_enter_j"], t_end - t_enter)

    def test_energy_windows_of_a_session_leave_no_gap_between_turns(self):
        # The turn-end ahead read is queued after turn 0's last request; its energy must fall into turn 1,
        # the turn whose ahead counters it lands in, so turn 1's window opens where turn 0's closed.
        spec = FakeSpec()
        t_open = time.perf_counter()                             # the session-open speculation
        rec0, _d, _h, ok0 = self.run_turn(FakeAgent(work_s=0.02), spec, ti=0, t_window=t_open)
        t_end0 = self.t_end
        rec1, _d, _h, ok1 = self.run_turn(FakeAgent(work_s=0.02), spec, ti=1, t_window=t_end0)
        self.assertTrue(ok0 and ok1)
        (w0_from, w0_to), _enter0, (w1_from, w1_to), _enter1 = self.bench.sampler.windows
        self.assertEqual(w0_from, t_open)                        # turn 0 from the session-open speculation
        self.assertEqual(w0_to, t_end0)
        self.assertEqual(w1_from, t_end0)                        # turn 1 from turn 0's end: no gap
        self.assertLessEqual(w1_from, spec.turn_end_times[0])    # the turn-end read sits inside turn 1
        self.assertLess(spec.turn_end_times[0], w1_to)
        self.assertAlmostEqual(rec1["energy_j"], w1_to - t_end0)
        # Without a window start (a failed session setup) the turn opens its own at its first key.
        self.bench.sampler.windows.clear()
        before = time.perf_counter()
        self.run_turn(FakeAgent(), FakeSpec())
        self.assertGreaterEqual(self.bench.sampler.windows[0][0], before)

    def test_turn_end_gets_the_history_only_when_another_turn_follows(self):
        spec = FakeSpec()
        rec, _detail, hist, ok = self.run_turn(FakeAgent(), spec)
        self.assertTrue(ok)
        self.assertEqual(spec.turn_end_histories, [hist])           # turn 0 of 2: the next turn's history
        last = len(self.session["turns"]) - 1
        self.run_turn(FakeAgent(), spec, ti=last)
        self.assertEqual(spec.turn_end_histories[-1], None)          # the session's last turn: none

    def test_a_failed_turn_has_no_latency_or_energy(self):
        rec, detail, _hist, ok = self.run_turn(FakeAgent(error="HTTP 500 from the server"), FakeSpec())
        self.assertFalse(ok)
        results.validate_turn(rec)
        self.assertEqual((rec["ttft_ms"], rec["wall_ms"], rec["energy_j"]), (None, None, None))
        self.assertIsNone(detail["energy_enter_j"])
        self.assertIn("turn_failed", [k for k, _ in self.events])

    def test_speculation_still_running_at_enter_fails_the_turn(self):
        rec, detail, _hist, ok = self.run_turn(FakeAgent(), FakeSpec(timed_out=True))
        self.assertFalse(ok)
        self.assertIsNone(rec["wall_ms"])
        self.assertTrue(any("still running at enter" in e for e in detail["errors"]))

    def test_s1_without_the_ahead_endpoint_fails_the_turn(self):
        spec = FakeSpec(stats={"ahead": {"unavailable": True, "calls": 0}})
        rec, detail, _hist, ok = self.run_turn(FakeAgent(), spec)
        self.assertFalse(ok)
        self.assertIn("s1_unavailable", [k for k, _ in self.events])
        self.assertTrue(any("S1 unavailable" in e for e in detail["errors"]))

    def test_context_block_tokens_are_counted_by_the_server(self):
        block = "<workspace_context>\none two three four five\n</workspace_context>"
        spec = FakeSpec(stats={"context_block_tokens": 99}, block=block)
        agent = FakeAgent()
        rec, detail, _hist, ok = self.run_turn(agent, spec, config="FULL")
        self.assertTrue(ok)
        self.assertEqual(agent.context_block, block)
        self.assertEqual(rec["speculation"]["context_block_tokens"], len(block.split()))
        self.assertEqual(detail["context_tokens"], {"estimate": 99, "counted": len(block.split())})
        # The server cannot count: the estimate stays and the event says why.
        self.events.clear()
        rec, detail, _hist, ok = self.run_turn(FakeAgent(), spec, client=FakeClient(fail=True), config="FULL")
        self.assertEqual(rec["speculation"]["context_block_tokens"], 99)
        self.assertIsNone(detail["context_tokens"]["counted"])
        self.assertIn("context_tokens_uncounted", [k for k, _ in self.events])


class SandboxTests(unittest.TestCase):
    def test_remove_failure_is_an_event_not_a_crash(self):
        b = Bench.__new__(Bench)
        events = []
        b._event = lambda kind, **f: events.append((kind, f))
        real = workloads.remove_tree

        def locked(_path):
            raise PermissionError("file in use")

        workloads.remove_tree = locked
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                ok = b._remove_tree(Path("nowhere"), "sandbox_remove_failed", attempts=2, wait_s=0.0, session="s")
        finally:
            workloads.remove_tree = real
        self.assertFalse(ok)
        self.assertEqual(events[0][0], "sandbox_remove_failed")
        self.assertEqual(events[0][1]["session"], "s")


# ===========================================================================
# Mock runs (port 18104)
# ===========================================================================

@unittest.skipUnless(engine_available(), "engine tree not present")
class MockRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        why = modules_missing()
        if why:
            raise unittest.SkipTest(f"speculative modules not present yet: {why}")
        if _port_open(PORT):
            raise unittest.SkipTest(f"port {PORT} is busy")

    def setUp(self):
        self.tmp = tmp_dir("abbench-run-")
        self.out = self.tmp / "out"
        self.boxes = self.tmp / "sandboxes"

    def tearDown(self):
        workloads.remove_tree(self.tmp)

    def bench(self, **kw) -> Bench:
        return Bench(SMOKE, ENGINE_DIR, self.out, mock=True, time_scale=TIME_SCALE, port=PORT,
                     sandbox_root=self.boxes, **kw)

    def run_quiet(self, bench: Bench) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = bench.run()
        return code, out.getvalue()

    def test_smoke_run(self):
        code, text = self.run_quiet(self.bench())
        self.assertEqual(code, 0, text)
        runs = [d for d in self.out.iterdir() if d.is_dir()]
        self.assertEqual(len(runs), 1)
        run = results.load_run(runs[0])                     # validates manifest and every turn
        turns = run["turns"]
        self.assertEqual(len(turns), 4)
        self.assertEqual(sorted({(t["config"], t["turn"]) for t in turns}),
                         [("B0", 0), ("B0", 1), ("FULL", 0), ("FULL", 1)])
        # The identical typing trace in both configs.
        by = {(t["config"], t["turn"]): t for t in turns}
        for ti in (0, 1):
            self.assertEqual(by[("B0", ti)]["typing_ms"], by[("FULL", ti)]["typing_ms"])
            self.assertEqual(by[("B0", ti)]["typing"], by[("FULL", ti)]["typing"])
        for t in turns:
            self.assertIsNotNone(t["ttft_ms"])
            self.assertGreaterEqual(t["round_trips"], 1)
            self.assertEqual(t["checks"]["total"], len(workloads.load("cpp").session("cpp-qa-1")["turns"][t["turn"]]["checks"]))
        self.assertEqual(by[("B0", 0)]["speculation"], results.blank_speculation())
        m = run["manifest"]
        self.assertEqual([e["cell"] for e in m["executed_order"]], ["H1-B0-r1", "H1-FULL-r1"])
        self.assertTrue(all(e["status"] == "ok" and e["load_s"] > 0 for e in m["executed_order"]))
        self.assertIsNotNone(m["ended"])
        self.assertEqual(m["budget"]["dropped"], [])
        profiles = m["server_profiles"]["H1"]
        self.assertEqual({c: e["profile"] for c, e in profiles.items()}, {"B0": "base", "FULL": "cache"})
        self.assertEqual(profiles["FULL"]["config"]["engine"]["conversation-cache-mib"], 8192)
        self.assertEqual(Path(profiles["FULL"]["config_file"]), runs[0] / "server-configs" / "H1-cache.json")
        hw_path, hw_cfg = abbench.load_hw_config("H1", REPO_ROOT / "configs" / "hw")
        self.assertEqual((Path(profiles["B0"]["config_file"]), profiles["B0"]["config"]), (Path(hw_path), hw_cfg))
        self.assertEqual([e["server_profile"] for e in m["executed_order"]], ["base", "cache"])
        # Side files: per-turn speculation detail, the ledger, no leftovers.
        with open(runs[0] / "speculation.jsonl", "r", encoding="utf-8") as f:
            self.assertEqual(len([line for line in f if line.strip()]), 4)
        # Turn 0 of every config records the session-open wait before its first keystroke (bounded,
        # at once when nothing was queued); later turns record none.
        details = {(d["config"], d["turn"]): d for d in abbench.read_jsonl(runs[0] / "speculation.jsonl")}
        for cfg in ("B0", "FULL"):
            wait = details[(cfg, 0)]["session_open_wait"]
            self.assertEqual(wait["limit_s"], 8.0)
            self.assertLessEqual(wait["ms"], 8000.0 + 500.0)
            self.assertIsNone(details[(cfg, 1)]["session_open_wait"])
        self.assertTrue(details[("B0", 0)]["session_open_wait"]["idle"])
        self.assertLess(details[("B0", 0)]["session_open_wait"]["ms"], 100.0)
        # Every record says whether an ahead read was still on the wire at Enter.
        for t in turns:
            self.assertIn("ahead_in_flight_at_enter", t["speculation"])
        ledger = abbench.read_jsonl(runs[0] / "state.jsonl")
        self.assertEqual([e["event"] for e in ledger if e["event"] in ("cell_done", "run_done")],
                         ["cell_done", "cell_done", "run_done"])
        self.assertFalse((runs[0] / "partial").exists())
        self.assertFalse(any(self.boxes.iterdir()) if self.boxes.exists() else False)

    def test_preflight_refusal_first_stops_and_later_resumes(self):
        # 1. Refused before any work: exit 2, nothing measured.
        def refuse(_gpus):
            raise abbench.hygiene.PreflightError(["GPU 1 is at 80 C, above 70 C (let it cool)"], {})

        code, text = self.run_quiet(self.bench(preflight_fn=refuse))
        self.assertEqual(code, 2)
        self.assertIn("STOP: the preflight refused to start the run", text)
        run_dir = next(d for d in self.out.iterdir() if d.is_dir())
        self.assertFalse((run_dir / "turns.jsonl").exists())
        # 2. The same command resumes that run: first cell passes, second refuses (after its retries).
        calls = {"n": 0}

        def second_refuses(_gpus):
            calls["n"] += 1
            if calls["n"] >= 2:
                raise abbench.hygiene.PreflightError(["backup/indexer process running: bztransmit64.exe"], {})
            return {"ok": True, "injected": True}

        saved = (abbench.PREFLIGHT_RETRIES, abbench.PREFLIGHT_RETRY_WAIT_S)
        abbench.PREFLIGHT_RETRIES, abbench.PREFLIGHT_RETRY_WAIT_S = 2, 0.0
        try:
            code, text = self.run_quiet(self.bench(preflight_fn=second_refuses))
        finally:
            abbench.PREFLIGHT_RETRIES, abbench.PREFLIGHT_RETRY_WAIT_S = saved
        self.assertEqual(code, 3, text)
        self.assertIn("resumable", text)
        self.assertEqual(len(results.load_turns(run_dir / "turns.jsonl")), 2)
        # 3. Resumed again with a quiet box: only the missing cell runs.
        code, text = self.run_quiet(self.bench())
        self.assertEqual(code, 0, text)
        self.assertEqual([d for d in self.out.iterdir() if d.is_dir()], [run_dir])
        self.assertRegex(text, r"H1-B0-r1 +done \(ok\)")
        self.assertEqual(text.count("--- cell "), 1)
        run = results.load_run(run_dir)
        self.assertEqual(len(run["turns"]), 4)
        self.assertEqual([e["cell"] for e in run["manifest"]["executed_order"]], ["H1-B0-r1", "H1-FULL-r1"])
        self.assertEqual(len(run["manifest"]["invocations"]), 3)


if __name__ == "__main__":
    unittest.main()
