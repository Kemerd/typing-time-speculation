"""microbench: token fitting, composed traces, argument checks, and every subcommand against the mock server.

The mock runs start the engine tree's mock server on port 18104 (no GPU).  The
ttft subcommand also needs the tools, agent and speculate modules; it skips
with the reason when any of them is missing.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from specbench import WORK_DIR, results, traces, workloads
from specbench import microbench as mb
from specbench.abbench import BenchError, import_spec_modules
from specbench.launcher import _port_open

ENGINE_DIR = Path(r"L:\models\basalt-speculative")
PORT = 18104


def engine_available() -> bool:
    return (ENGINE_DIR / "serve" / "server.py").is_file()


def word_count(text: str) -> int:
    """A stand-in tokenizer: one token per whitespace-separated word."""
    return len(text.split())


# ===========================================================================
# Material
# ===========================================================================

class MaterialTests(unittest.TestCase):
    def test_fit_tokens_takes_the_longest_whole_word_prefix(self):
        text = "alpha beta gamma delta epsilon zeta eta theta"
        self.assertEqual(mb.fit_tokens(word_count, text, 3), "alpha beta gamma")
        self.assertEqual(mb.fit_tokens(word_count, text, 1), "alpha")
        self.assertEqual(mb.fit_tokens(word_count, text, 8), text)
        with self.assertRaises(BenchError):
            mb.fit_tokens(word_count, text, 50)                # the material is far too short
        with self.assertRaises(BenchError):
            mb.fit_tokens(word_count, "", 5)
        with self.assertRaises(BenchError):
            mb.fit_tokens(word_count, text, 0)

    def test_fit_tokens_cuts_inside_a_long_first_word(self):
        chars = len                                            # one token per character
        self.assertEqual(mb.fit_tokens(chars, "abcdefghij klm", 4), "abcd")

    def test_fixture_material(self):
        text = mb.fixture_text(["cpp"])
        self.assertIn("--- file: cpp/", text)
        for bad in mb.CONTROL_STRINGS:
            self.assertNotIn(bad, text)
        rest = mb.after(text, text[:1000])
        self.assertTrue(text.endswith(rest))
        self.assertFalse(rest[:1].isspace())
        self.assertEqual(mb.clean_text("a<|im_end|>b</think>c"), "abc")


# ===========================================================================
# Traces of the TTFT cases
# ===========================================================================

class TraceTests(unittest.TestCase):
    def test_compose_rewrites(self):
        ev = mb.compose_rewrites(["first try here", "second go"], "the final question", 90, 7)
        self.assertEqual(traces.apply_events(ev), "the final question")
        self.assertEqual(ev, mb.compose_rewrites(["first try here", "second go"], "the final question", 90, 7))
        clears = [e for e in ev if e["op"] == "delete"]
        self.assertEqual([e["text"] for e in clears], ["first try here", "second go"])
        self.assertTrue(all(a["t_ms"] <= b["t_ms"] for a, b in zip(ev, ev[1:])))
        fires = list(traces.debounce(ev))
        self.assertIn("first try here", [f["draft"] for f in fires])    # the drafts are seen while typing
        with self.assertRaises(BenchError):
            mb.compose_rewrites([""], "x y z", 90, 1)

    def test_every_case_rebuilds_its_text_the_same_way_each_time(self):
        ws = workloads.load("cpp")
        texts = mb._turn_texts(ws)
        paste = "pasted material " * 20
        for case in mb.TTFT_CASES:
            ev = mb.ttft_trace(case, texts, paste)
            self.assertEqual(ev, mb.ttft_trace(case, texts, paste), case)
            want = traces.final_text(texts["instruction"], "paste_then_instruct", paste) \
                if case == "paste-instruct" else texts["final"]
            self.assertEqual(traces.apply_events(ev), want, case)
        self.assertEqual(mb.ttft_trace("instant", texts, paste)[-1]["t_ms"], 0)
        with self.assertRaises(BenchError):
            mb.ttft_trace("nope", texts, paste)


# ===========================================================================
# Command line
# ===========================================================================

class ArgumentTests(unittest.TestCase):
    def parse(self, *argv):
        with contextlib.redirect_stderr(io.StringIO()):
            return mb.build_parser().parse_args(list(argv))

    def test_parsing(self):
        a = self.parse("prefill-curve", "--engine", "x", "--sizes", "8,32", "--reps", "2")
        self.assertEqual((a.cmd, a.sizes, a.reps, a.base_tokens), ("prefill-curve", (8, 32), 2, 20000))
        a = self.parse("ttft", "--engine", "x", "--cases", "instant,wrong-topic")
        self.assertEqual(a.cases, ("instant", "wrong-topic"))
        self.assertEqual(self.parse("load", "--engine", "x").n, mb.DEFAULT_LOAD_N)
        for bad in (["prefill-curve", "--engine", "x", "--sizes", "8,0"],
                    ["prefill-curve", "--engine", "x", "--sizes", "8,8"],
                    ["ttft", "--engine", "x", "--cases", "typed-warm,bogus"],
                    ["load", "--engine", "x", "--n", "0"],
                    ["warm-effect", "--engine", "x", "--workspace", "nope"]):
            with self.assertRaises(SystemExit):
                self.parse(*bad)

    def test_real_runs_refuse_a_time_scale(self):
        if not engine_available():
            self.skipTest("engine tree not present")
        a = argparse.Namespace(mock=False, time_scale=0.5, engine=str(ENGINE_DIR), hw="H1", port=None,
                               out=str(WORK_DIR / "test-tmp" / "unused"))
        with self.assertRaises(BenchError):
            mb.MicroRun("load", a)
        self.assertFalse((WORK_DIR / "test-tmp" / "unused").exists())


# ===========================================================================
# Mock runs
# ===========================================================================

@unittest.skipUnless(engine_available(), "engine tree not present")
class MockRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if _port_open(PORT):
            raise unittest.SkipTest(f"port {PORT} is busy")

    def setUp(self):
        (WORK_DIR / "test-tmp").mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="microbench-", dir=WORK_DIR / "test-tmp"))

    def tearDown(self):
        workloads.remove_tree(self.tmp)

    def run_cmd(self, *argv) -> tuple[list[dict], dict]:
        """Run one subcommand on the mock server; returns its records and its manifest."""
        out = io.StringIO()
        args = list(argv) + ["--engine", str(ENGINE_DIR), "--mock", "--port", str(PORT), "--out", str(self.tmp)]
        with contextlib.redirect_stdout(out):
            code = mb.main(args)
        self.assertEqual(code, 0, out.getvalue())
        runs = [d for d in self.tmp.iterdir() if d.is_dir()]
        self.assertEqual(len(runs), 1)
        run = runs[0]
        manifest = results.load_manifest(run)
        self.assertIsNotNone(manifest["ended"])
        self.assertEqual(manifest["matrix"]["microbench"], argv[0])
        with open(run / f"{argv[0]}.jsonl", "r", encoding="utf-8") as f:
            recs = [json.loads(line) for line in f if line.strip()]
        self.assertTrue(all(r["run_id"] == run.name and r["kind"] == argv[0] for r in recs))
        workloads.remove_tree(run)
        return recs, manifest

    def test_load(self):
        recs, manifest = self.run_cmd("load", "--n", "2")
        self.assertEqual([r["i"] for r in recs], [1, 2])
        self.assertTrue(all(r["load_s"] > 0 and r["stop_s"] >= 0 for r in recs))
        self.assertIsNone(recs[0]["since_previous_stop_s"])
        self.assertGreaterEqual(recs[1]["since_previous_stop_s"], 0)
        self.assertEqual([e["step"] for e in manifest["executed_order"]],
                         ["server_started", "server_stopped", "server_started", "server_stopped"])

    def test_prefill_curve(self):
        recs, _ = self.run_cmd("prefill-curve", "--base-tokens", "3000", "--sizes", "8,32", "--reps", "2")
        self.assertEqual(len(recs), 4)
        self.assertEqual([r["size"] for r in recs], [8, 32, 32, 8])        # forward, then reversed
        for r in recs:
            self.assertIsNone(r["error"])
            self.assertLessEqual(r["text_tokens"], r["size"])
            self.assertGreaterEqual(r["text_tokens"], r["size"] - 8)
            self.assertGreater(r["prompt_tokens"], r["base_prompt_tokens"])
            self.assertEqual(r["read_tokens"], r["prompt_tokens"] - r["reused_tokens"])
            self.assertIsNotNone(r["client_ttft_ms"])

    def test_warm_effect(self):
        recs, _ = self.run_cmd("warm-effect", "--warm-tokens", "1500", "--reps", "1")
        self.assertEqual(sorted(r["arm"] for r in recs), ["none", "warm"])
        for r in recs:
            self.assertIsNone(r["error"])
            self.assertGreater(r["completion_tokens"], 0)
            self.assertEqual(r["warm_read"] is None, r["arm"] == "none")
            self.assertIn("hit_rate", r)
            self.assertIn("p5_roll32_tok_s", r)

    def test_switch_cost(self):
        recs, manifest = self.run_cmd("switch-cost", "--main-tokens", "1500", "--side-tokens", "300", "--reps", "1")
        self.assertEqual(sorted(r["arm"] for r in recs), ["control", "side"])
        for r in recs:
            self.assertIsNone(r["error"])
            self.assertEqual(r["side"] is None, r["arm"] == "control")
            self.assertGreater(r["turn2"]["prompt_tokens"], r["turn1"]["prompt_tokens"])
        self.assertIn("slots", [e["step"] for e in manifest["executed_order"]])

    def test_ttft(self):
        try:
            import_spec_modules(names=("tools", "agent", "speculate"))
        except BenchError as e:
            self.skipTest(f"speculative modules not present yet: {e}")
        recs, _ = self.run_cmd("ttft", "--reps", "1", "--base-tokens", "3000", "--paste-tokens", "1500",
                               "--time-scale", "0.05")
        self.assertEqual(len(recs), 2 * len(mb.TTFT_CASES))
        self.assertEqual(sorted({(r["case"], r["ahead"]) for r in recs}),
                         sorted((c, a) for c in mb.TTFT_CASES for a in (False, True)))
        for r in recs:
            self.assertIsNone(r["error"], r)
            self.assertIsNotNone(r["ttft_ms"])
            self.assertEqual(r["read_tokens"], r["prompt_tokens"] - r["prefix_tokens_at_enter"])
            if r["ahead"]:
                self.assertEqual(set(r["speculation"]), set(results.SPECULATION_KEYS))
            else:
                self.assertIsNone(r["speculation"])
                self.assertIsNone(r["s1_available"])
        # Both arms of a case replay the same typing.
        by = {}
        for r in recs:
            by.setdefault(r["case"], set()).add(r["typing_ms"])
        self.assertTrue(all(len(v) == 1 for v in by.values()), by)


if __name__ == "__main__":
    unittest.main()
