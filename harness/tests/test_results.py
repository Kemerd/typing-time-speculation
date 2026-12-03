"""Result files: run ids, turn validation, the append-only writer, the manifest, statistics, power.csv."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from specbench import WORK_DIR, results


def good_turn(run_id: str = "20261201T120000Z", turn: int = 0) -> dict:
    """A complete, valid turns.jsonl record."""
    answer = "The fix is in src/build.cpp line 42."
    return {
        "run_id": run_id, "hw": "H1", "config": "B0", "rep": 1, "workspace": "cpp", "session": "cpp-qa-1",
        "turn": turn, "typing": "typed", "typing_ms": 8123, "ttft_ms": 412.5, "wall_ms": 9876.0, "round_trips": 2,
        "requests": [{"prompt_tokens": 1200, "reused_tokens": 1000, "read_tokens": 200, "prompt_ms": 180.0,
                      "ttft_ms": 412.5, "completion_tokens": 40, "decode_ms": 900.0, "decode_tok_s": 44.0,
                      "p5_roll32_tok_s": None, "hit_rate": 0.93, "pcie_share": 0.05,
                      "token_ms": [412.5, 430.0, 431.0]}],
        "tool_calls": [{"tool": "read", "args": {"path": "src/build.cpp"}, "cached": False, "ms": 1.5}],
        "speculation": results.blank_speculation(),
        "checks": {"passed": 1, "total": 2, "failed": ["check 1 answer_contains_all: answer lacks ['linker']"]},
        "energy_j": 1234.5, "answer_sha256": results.answer_digest(answer), "answer": answer,
    }


class TempDirCase(unittest.TestCase):
    """Each test gets its own folder under work/, removed afterwards."""

    def setUp(self):
        (WORK_DIR / "test-tmp").mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="results-", dir=WORK_DIR / "test-tmp"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class RunIdTests(TempDirCase):
    def test_format_and_label(self):
        ts = datetime(2026, 12, 1, 13, 4, 5, tzinfo=timezone(timedelta(hours=1)))
        self.assertEqual(results.make_run_id(ts), "20261201T120405Z")
        self.assertEqual(results.make_run_id(ts, "h1-pilot"), "20261201T120405Z-h1-pilot")
        self.assertTrue(results.is_run_id("20261201T120405Z-h1-pilot"))
        self.assertFalse(results.is_run_id("2026-12-01"))

    def test_naive_time_and_bad_label_refused(self):
        with self.assertRaises(results.ResultsError):
            results.make_run_id(datetime(2026, 12, 1))
        with self.assertRaises(results.ResultsError):
            results.make_run_id(datetime(2026, 12, 1, tzinfo=timezone.utc), "bad label/x")

    def test_run_dir_is_never_reused(self):
        d = results.create_run_dir("20261201T120000Z", root=self.tmp)
        self.assertTrue(d.is_dir())
        with self.assertRaises(results.ResultsError):
            results.create_run_dir("20261201T120000Z", root=self.tmp)


class TurnValidationTests(unittest.TestCase):
    def test_good_record_passes(self):
        results.validate_turn(good_turn())

    def assertRejects(self, rec, fragment):
        with self.assertRaises(results.ResultsError) as cm:
            results.validate_turn(rec)
        self.assertIn(fragment, str(cm.exception))

    def test_missing_and_extra_keys(self):
        rec = good_turn()
        del rec["wall_ms"]
        rec["bonus"] = 1
        self.assertRejects(rec, "missing key(s) wall_ms")
        self.assertRejects(rec, "unexpected key(s) bonus")

    def test_nested_keys_and_types(self):
        rec = good_turn()
        del rec["requests"][0]["hit_rate"]
        self.assertRejects(rec, "turn.requests[0]: missing key(s) hit_rate")
        rec = good_turn()
        rec["speculation"]["ahead_calls"] = 1.5
        self.assertRejects(rec, "turn.speculation.ahead_calls")
        rec = good_turn()
        rec["tool_calls"][0]["cached"] = "no"
        self.assertRejects(rec, "turn.tool_calls[0].cached")
        rec = good_turn()
        rec["round_trips"] = True
        self.assertRejects(rec, "turn.round_trips")

    def test_cross_field_checks(self):
        rec = good_turn()
        rec["answer"] += " changed"
        self.assertRejects(rec, "answer_sha256")
        rec = good_turn()
        rec["requests"][0]["read_tokens"] = 7
        self.assertRejects(rec, "read_tokens 7")
        rec = good_turn()
        rec["requests"][0]["hit_rate"] = 1.5
        self.assertRejects(rec, "fraction")
        rec = good_turn()
        rec["requests"][0]["token_ms"] = [5.0, 4.0]
        self.assertRejects(rec, "must not decrease")
        rec = good_turn()
        rec["checks"]["passed"] = 3
        self.assertRejects(rec, "exceeds total")
        rec = good_turn()
        rec["typing"] = "dictated"
        self.assertRejects(rec, "unknown typing variant")
        rec = good_turn()
        rec["ttft_ms"] = float("nan")
        self.assertRejects(rec, "turn.ttft_ms")


class SpeculationKeyTests(unittest.TestCase):
    def test_pointer_hits_and_parked_main(self):
        blank = results.blank_speculation()
        self.assertEqual((blank["context_pointer_hits"], blank["main_parked_at_enter"]), (0, False))
        t = good_turn()
        t["speculation"]["context_pointer_hits"] = 2
        t["speculation"]["main_parked_at_enter"] = True
        results.validate_turn(t)
        self.assertFalse(blank["ahead_in_flight_at_enter"])
        t = good_turn()
        t["speculation"]["ahead_in_flight_at_enter"] = True
        results.validate_turn(t)
        for key, bad in (("context_pointer_hits", -1), ("context_pointer_hits", True),
                         ("main_parked_at_enter", 1), ("main_parked_at_enter", None),
                         ("ahead_in_flight_at_enter", 0), ("ahead_in_flight_at_enter", "no")):
            t = good_turn()
            t["speculation"][key] = bad
            with self.assertRaises(results.ResultsError, msg=f"{key}={bad!r}"):
                results.validate_turn(t)
        t = good_turn()
        del t["speculation"]["main_parked_at_enter"]
        with self.assertRaises(results.ResultsError):
            results.validate_turn(t)


class WriterTests(TempDirCase):
    def test_append_reload_and_duplicates(self):
        run_id = "20261201T120000Z"
        d = results.create_run_dir(run_id, root=self.tmp)
        w = results.TurnsWriter(d, run_id)
        w.append(good_turn(run_id, 0))
        w.append(good_turn(run_id, 1))
        with self.assertRaises(results.ResultsError):
            w.append(good_turn(run_id, 1))                  # same identity twice
        with self.assertRaises(results.ResultsError):
            w.append(good_turn("20261201T130000Z", 2))      # another run's record
        bad = good_turn(run_id, 2)
        del bad["answer"]
        with self.assertRaises(results.ResultsError):
            w.append(bad)
        # one line per accepted record, and a second writer sees them
        lines = (d / "turns.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        w2 = results.TurnsWriter(d, run_id)
        self.assertEqual(len(w2), 2)
        with self.assertRaises(results.ResultsError):
            w2.append(good_turn(run_id, 0))
        self.assertEqual(results.load_turns(d / "turns.jsonl")[1]["turn"], 1)

    def test_corrupt_line_is_named(self):
        run_id = "20261201T120000Z"
        d = results.create_run_dir(run_id, root=self.tmp)
        (d / "turns.jsonl").write_text(json.dumps(good_turn(run_id)) + "\n{not json\n", encoding="utf-8")
        with self.assertRaises(results.ResultsError) as cm:
            results.load_turns(d / "turns.jsonl")
        self.assertIn(":2:", str(cm.exception))

    def test_non_ascii_answer_round_trips(self):
        run_id = "20261201T120000Z"
        d = results.create_run_dir(run_id, root=self.tmp)
        rec = good_turn(run_id)
        rec["answer"] = "Kapitel über Maße — fertig"
        rec["answer_sha256"] = results.answer_digest(rec["answer"])
        results.TurnsWriter(d, run_id).append(rec)
        raw = (d / "turns.jsonl").read_bytes()
        self.assertTrue(all(b < 128 for b in raw))
        self.assertEqual(results.load_turns(d / "turns.jsonl")[0]["answer"], rec["answer"])

    def test_records_from_before_the_added_speculation_keys_load_with_defaults(self):
        # A record in the schema before context_pointer_hits and main_parked_at_enter existed.
        run_id = "20261201T120000Z"
        d = results.create_run_dir(run_id, root=self.tmp)
        old = good_turn(run_id)
        for key in results.SPECULATION_ADDED_DEFAULTS:
            del old["speculation"][key]
        (d / "turns.jsonl").write_text(json.dumps(old) + "\n", encoding="utf-8")
        loaded = results.load_turns(d / "turns.jsonl")[0]
        self.assertEqual((loaded["speculation"]["context_pointer_hits"],
                          loaded["speculation"]["main_parked_at_enter"],
                          loaded["speculation"]["ahead_in_flight_at_enter"]), (0, False, False))
        self.assertEqual(loaded["speculation"], results.blank_speculation())
        # A resumed run seeds its writer from that file and appends current records after it.
        w = results.TurnsWriter(d, run_id)
        self.assertEqual(len(w), 1)
        w.append(good_turn(run_id, 1))
        self.assertEqual(len(results.load_turns(d / "turns.jsonl")), 2)
        # The writer itself stays strict: a new record must carry every key.
        with self.assertRaises(results.ResultsError):
            w.append(old | {"turn": 2})
        # A present key with a wrong value is not papered over by the defaults.
        bad = good_turn(run_id)
        bad["speculation"]["main_parked_at_enter"] = 1
        (d / "turns.jsonl").write_text(json.dumps(bad) + "\n", encoding="utf-8")
        with self.assertRaises(results.ResultsError):
            results.load_turns(d / "turns.jsonl")


class CommittedRunTests(unittest.TestCase):
    """The committed baseline run that docs/LOG.md cites must keep loading as the schema grows."""

    RUN = Path(__file__).resolve().parents[2] / "results" / "20261201T142219Z-b0-core"

    @unittest.skipUnless(RUN.is_dir(), "the committed b0-core run is not present")
    def test_committed_b0_core_run_loads(self):
        run = results.load_run(self.RUN)
        self.assertEqual(run["manifest"]["run_id"], "20261201T142219Z-b0-core")
        self.assertEqual(len(run["turns"]), 28)
        for t in run["turns"]:
            self.assertEqual((t["speculation"]["context_pointer_hits"], t["speculation"]["main_parked_at_enter"]),
                             (0, False))
        # And the report loads it through load_dataset, as `python -m specbench.report` does.
        from specbench import report
        ds = report.load_dataset([self.RUN])
        self.assertEqual(len(ds["turns"]), 28)


class ServerProfileTests(unittest.TestCase):
    def test_profiles_of_the_named_configs(self):
        self.assertEqual(results.FEATURE_CONFIGS,
                         ("B0", "B0C", "S1", "S23", "S5", "S123", "FULL", "S15", "S16", "S16I", "S16F", "S123F",
                          "S16K", "S123K", "S137", "S137K"))
        self.assertEqual({c: results.server_profile(c) for c in results.FEATURE_CONFIGS},
                         {"B0": "base", "B0C": "cache", "S1": "base", "S23": "base", "S5": "cache",
                          "S123": "base", "FULL": "cache", "S15": "cache", "S16": "base", "S16I": "base",
                          "S16F": "base", "S123F": "base", "S16K": "base", "S123K": "base",
                          "S137": "base", "S137K": "base"})
        self.assertEqual(results.SERVER_PROFILES, {"base": {}, "cache": {"conversation-cache-mib": 8192}})
        with self.assertRaises(results.ResultsError):
            results.server_profile("S9")

    def test_expert_index_overlay(self):
        # Only the two index configs carry the index key, and only with an absolute folder.
        self.assertEqual({c: results.index_mode(c) for c in results.FEATURE_CONFIGS if results.index_mode(c)},
                         {"S16": "learned", "S16I": "indexed", "S16F": "learned", "S123F": "learned",
                          "S16K": "learned", "S123K": "learned", "S137K": "learned"})
        folder = str(Path(tempfile.gettempdir()).resolve() / "idx")
        self.assertEqual(results.engine_overlay("S16", folder), {"expert-index": folder})
        self.assertEqual(results.engine_overlay("FULL", folder), {"conversation-cache-mib": 8192})
        self.assertEqual(results.engine_overlay("S1", folder), {})
        for bad in (None, "", "relative/idx"):
            with self.assertRaises(results.ResultsError):
                results.engine_overlay("S16I", bad)
        # The indexing pass's server adds the conversation cache the indexer needs; the cell's does not.
        self.assertEqual(results.indexer_overlay("S16I", folder),
                         {"expert-index": folder, "conversation-cache-mib": 8192})
        self.assertIsNone(results.indexer_overlay("S16", folder))
        base = {"version": 2, "engine": {"max-context": 65536}, "models": [{"model": "m"}]}
        eff = results.effective_server_config(base, "S16I", folder)
        self.assertEqual(eff["engine"], {"max-context": 65536, "expert-index": folder})
        self.assertEqual(base["engine"], {"max-context": 65536})
        with self.assertRaises(results.ResultsError):
            results.effective_server_config(base, "S16")             # no folder given
        # The per-file lookup and the lookup by kind of work are server keys: only their configs get them.
        self.assertEqual({c: results.server_overlay(c) for c in results.FEATURE_CONFIGS if results.server_overlay(c)},
                         {"S16F": {"expert-index-files": True}, "S123F": {"expert-index-files": True},
                          "S16K": {"expert-index-kinds": True}, "S123K": {"expert-index-kinds": True},
                          "S137K": {"expert-index-kinds": True}})
        self.assertNotIn("server", eff)
        base["server"] = {"port": 8090}
        eff = results.effective_server_config(base, "S123F", folder)
        self.assertEqual(eff["server"], {"port": 8090, "expert-index-files": True})
        self.assertEqual(eff["engine"], {"max-context": 65536, "expert-index": folder})
        self.assertEqual(base["server"], {"port": 8090})
        with self.assertRaises(results.ResultsError):
            results.effective_server_config(dict(base, server=[]), "S16F", folder)
        with self.assertRaises(results.ResultsError):
            results.server_overlay("S9")

    def test_index_keys_validate(self):
        t = good_turn()
        t["speculation"].update(index_lookups=2, index_level="project", index_moved=40, index_place_ms=12.5,
                                index_stopped=1)
        results.validate_turn(t)
        for key, bad in (("index_level", "everything"), ("index_level", None), ("index_lookups", -1),
                         ("index_moved", 1.5), ("index_place_ms", "fast"), ("index_stopped", True)):
            t = good_turn()
            t["speculation"][key] = bad
            with self.assertRaises(results.ResultsError, msg=f"{key}={bad!r}"):
                results.validate_turn(t)

    def test_effective_config_lays_the_overlay_on_the_engine_section(self):
        base = {"version": 2, "engine": {"max-context": 65536}, "models": [{"model": "m"}]}
        eff = results.effective_server_config(base, "FULL")
        self.assertEqual(eff["engine"], {"max-context": 65536, "conversation-cache-mib": 8192})
        self.assertEqual(base["engine"], {"max-context": 65536})          # the base is not touched
        self.assertEqual(eff["models"], base["models"])
        self.assertIsNot(eff["models"], base["models"])
        self.assertEqual(results.effective_server_config(base, "B0"), base)
        self.assertEqual(results.effective_server_config({"version": 2}, "S5")["engine"],
                         {"conversation-cache-mib": 8192})
        for bad in (None, [], {"engine": 5}, {"x": float("nan")}):
            with self.assertRaises(results.ResultsError):
                results.effective_server_config(bad, "FULL")


class ManifestTests(TempDirCase):
    def manifest(self, run_id: str) -> dict:
        return {"run_id": run_id, "started": "2026-12-01T12:00:00+00:00", "ended": None,
                "host": {"os": "Windows-11", "cpu": "x", "ram_gib": 159.7},
                "gpus": [{"index": 1, "name": "RTX 5090", "vram_mib": 32607, "power_limit_w": 575.0, "driver": "621.40",
                          "pcie_gen": 5, "pcie_width": 8}],
                "engine_commit": "c4556f21", "harness_commit": "abc", "model": {"file": "m.basalt", "size_bytes": 1},
                "server_configs": {"H1": {"version": 2}}, "matrix": {"hw": ["H1"]}, "executed_order": [],
                "budget": {"hours": 1.0, "dropped": []}, "preflight": {"ok": True}}

    def test_write_load_round_trip(self):
        run_id = "20261201T120000Z"
        d = results.create_run_dir(run_id, root=self.tmp)
        m = self.manifest(run_id)
        results.write_manifest(d, m)
        self.assertEqual(results.load_manifest(d), m)
        m["ended"] = "2026-12-01T13:00:00+00:00"
        results.write_manifest(d, m)                       # rewritten at the end of the run
        self.assertEqual(results.load_manifest(d)["ended"], m["ended"])
        self.assertFalse((d / "manifest.json.tmp").exists())
        run = results.load_run(d)
        self.assertEqual(run["turns"], [])
        self.assertEqual(run["power"], [])

    def test_missing_fields_refused(self):
        run_id = "20261201T120000Z"
        d = results.create_run_dir(run_id, root=self.tmp)
        m = self.manifest(run_id)
        del m["preflight"]
        del m["gpus"][0]["driver"]
        with self.assertRaises(results.ResultsError) as cm:
            results.write_manifest(d, m)
        self.assertIn("preflight", str(cm.exception))
        self.assertIn("driver", str(cm.exception))
        m = self.manifest("20261201T130000Z")
        with self.assertRaises(results.ResultsError):
            results.write_manifest(d, m)                   # id does not match the folder

    def test_server_profiles_are_checked(self):
        m = self.manifest("20261201T120000Z")
        base = {"version": 2, "engine": {"max-context": 65536}}
        good = {"profile": "cache", "engine_overlay": {"conversation-cache-mib": 8192},
                "config_file": "results/x/server-configs/H1-cache.json",
                "config": results.effective_server_config(base, "FULL")}
        m["server_profiles"] = {"H1": {"FULL": good, "B0": {"profile": "base", "engine_overlay": {},
                                                           "config_file": "configs/hw/H1.json", "config": base}}}
        results.validate_manifest(m)
        for bad, why in ((dict(good, config=base), "conversation-cache-mib"), (dict(good, profile="huge"), "huge"),
                         ({"profile": "cache"}, "missing"), (dict(good, config_file=""), "config_file")):
            m["server_profiles"]["H1"]["FULL"] = bad
            with self.assertRaises(results.ResultsError) as cm:
                results.validate_manifest(m)
            self.assertIn(why, str(cm.exception))
        m["server_profiles"] = ["H1"]
        with self.assertRaises(results.ResultsError):
            results.validate_manifest(m)

    def test_power_csv_loader(self):
        run_id = "20261201T120000Z"
        d = results.create_run_dir(run_id, root=self.tmp)
        results.write_manifest(d, self.manifest(run_id))
        (d / "power.csv").write_text("t_ms,gpu,power_w,temp_c,util_pct,mem_mib\n0.0,1,100.5,40.0,3,1541\n",
                                     encoding="utf-8")
        run = results.load_run(d)
        self.assertEqual(run["power"], [{"t_ms": 0.0, "gpu": 1, "power_w": 100.5, "temp_c": 40.0, "util_pct": 3.0,
                                         "mem_mib": 1541.0}])
        (d / "power.csv").write_text("t,gpu\n", encoding="utf-8")
        with self.assertRaises(results.ResultsError):
            results.load_run(d)


class StatisticsTests(unittest.TestCase):
    def test_percentile_matches_linear_interpolation(self):
        xs = [1, 2, 3, 4]
        self.assertAlmostEqual(results.percentile(xs, 5), 1.15)
        self.assertAlmostEqual(results.percentile(xs, 50), 2.5)
        self.assertAlmostEqual(results.percentile(xs, 100), 4.0)
        self.assertEqual(results.median([5, None, 1, 3]), 3.0)
        self.assertIsNone(results.median([]))
        with self.assertRaises(results.ResultsError):
            results.percentile(xs, 101)

    def test_summarize(self):
        s = results.summarize([1, 2, 3, 4, None, float("inf")])
        self.assertEqual(s["n"], 4)
        self.assertEqual(s["mean"], 2.5)
        self.assertEqual(s["min"], 1.0)
        self.assertEqual(results.summarize([])["median"], None)

    def test_p5_roll32_steady_stream(self):
        # one token every 10 ms is 100 tokens per second in every window
        tms = [10.0 * i for i in range(100)]
        self.assertAlmostEqual(results.p5_roll32(tms), 100.0)

    def test_p5_roll32_bursts_by_window(self):
        # four tokens arrive together every 40 ms (accepted draft windows): still 100 tok/s overall
        tms = [40.0 * i for i in range(30)]
        self.assertAlmostEqual(results.p5_roll32(tms, [4] * 30), 100.0)
        # the expansion gives one timestamp per token
        self.assertEqual(results.token_times([1.0, 2.0], [2, 0]), [1.0, 1.0])

    def test_p5_roll32_catches_a_stall(self):
        # 200 tokens at 10 ms, with one 500 ms stall in the middle
        tms, t = [], 0.0
        for i in range(200):
            t += 510.0 if i == 100 else 10.0
            tms.append(t)
        p5 = results.p5_roll32(tms)
        self.assertLess(p5, 100.0)
        self.assertGreater(p5, 30.0)

    def test_p5_roll32_short_answers(self):
        self.assertIsNone(results.p5_roll32([1.0] * 32))
        self.assertIsNone(results.p5_roll32([5.0] * 40))      # one burst: no window has a span
        with self.assertRaises(results.ResultsError):
            results.p5_roll32([1.0, 2.0], [1])


if __name__ == "__main__":
    unittest.main()
