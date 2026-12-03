"""The report: bootstrap statistics, pairing, kill criteria and the generated files.

Every record below is synthetic and exists only inside this test module; it
stands in for result files so the statistics can be checked against answers
known in advance.  Nothing here loads a model or touches a GPU.
"""
from __future__ import annotations

import json
import random
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from specbench import WORK_DIR, report, results


def make_turn(config: str = "B0", ws: str = "cpp", session: str = "cpp-qa-1", turn: int = 0, rep: int = 1,
              hw: str = "H1", typing: str = "typed", ttft: float = 1000.0, wall: float = 5000.0,
              passed: int = 1, total: int = 1, hit: float = 0.9, run_id: str = "20261201T120000Z",
              spec: dict | None = None, reads: list[str] | None = None) -> dict:
    """One valid turns.jsonl record with the fields the report reads set explicitly."""
    answer = "ok"
    speculation = results.blank_speculation()
    speculation.update(spec or {})
    return {
        "run_id": run_id, "hw": hw, "config": config, "rep": rep, "workspace": ws, "session": session,
        "turn": turn, "typing": typing, "typing_ms": 1000, "ttft_ms": ttft, "wall_ms": wall, "round_trips": 2,
        "requests": [{"prompt_tokens": 100, "reused_tokens": 0, "read_tokens": 100, "prompt_ms": 10.0,
                      "ttft_ms": ttft, "completion_tokens": 50, "decode_ms": 1000.0, "decode_tok_s": 50.0,
                      "p5_roll32_tok_s": 40.0, "hit_rate": hit, "pcie_share": 0.1, "token_ms": [ttft]}],
        "tool_calls": [{"tool": "read", "args": {"path": p}, "cached": False, "ms": 1.0} for p in (reads or [])],
        "speculation": speculation, "checks": {"passed": passed, "total": total, "failed": []},
        "energy_j": 100.0, "answer_sha256": results.answer_digest(answer), "answer": answer,
    }


def idx_of(*turns: dict) -> dict:
    """Index a few records the way the report does."""
    return report.index_turns(list(turns))


def part_ok(feats: list[dict], feature: str) -> list:
    """The ok flags of one feature's parts."""
    return [p["ok"] for f in feats if f["feature"] == feature for p in f["parts"]]


def verdict(feats: list[dict], feature: str) -> str:
    """The verdict string of one feature."""
    return next(f["verdict"] for f in feats if f["feature"] == feature)


def results_profile(config: str) -> str:
    """The server profile results.py assigns to a named config."""
    return results.CONFIG_SERVER_PROFILE[config]


class TestFixtureRecord(unittest.TestCase):
    def test_helper_builds_valid_records(self):
        # The synthetic builder must itself satisfy the contract, or the tests below prove nothing.
        results.validate_turn(make_turn(spec={"ahead_calls": 2}))


class TestBootstrap(unittest.TestCase):
    def test_constant_difference_has_a_point_interval(self):
        # Every pair differs by exactly -10, so the median and every resampled median is -10.
        base = [100.0 + i for i in range(30)]
        cfg = [b - 10.0 for b in base]
        est, lo, hi = report.paired_diff_ci(cfg, base)
        self.assertEqual((est, lo, hi), (-10.0, -10.0, -10.0))

    def test_noisy_difference_covers_the_true_value(self):
        # Differences ~ N(-10, 2): the interval must contain -10, sit well away from zero, and be narrow.
        rng = random.Random(7)
        diffs = [rng.gauss(-10.0, 2.0) for _ in range(300)]
        est, lo, hi = report.bootstrap_ci(diffs)
        self.assertLess(lo, -10.0 + 0.5)
        self.assertGreater(hi, -10.0 - 0.5)
        self.assertLess(hi, -8.0)
        self.assertLess(hi - lo, 1.0)
        self.assertTrue(lo <= est <= hi)

    def test_zero_difference_interval_spans_zero(self):
        # A symmetric spread around zero: the median is exactly 0, so the interval must straddle it.
        diffs = [float(d) for d in range(-50, 51)]
        _, lo, hi = report.bootstrap_ci(diffs)
        self.assertLess(lo, 0.0)
        self.assertGreater(hi, 0.0)

    def test_fixed_seed_is_reproducible_and_seed_matters(self):
        rng = random.Random(11)
        diffs = [rng.gauss(1.0, 3.0) for _ in range(50)]
        self.assertEqual(report.bootstrap_ci(diffs), report.bootstrap_ci(diffs))
        self.assertNotEqual(report.bootstrap_ci(diffs, seed=1), report.bootstrap_ci(diffs, seed=2))

    def test_cluster_bootstrap_is_wider_for_correlated_values(self):
        # Ten sessions of 20 turns: each session has its own offset, its turns barely vary around it.
        rng = random.Random(3)
        diffs, labels = [], []
        for s in range(10):
            off = rng.gauss(-10.0, 5.0)
            for _ in range(20):
                diffs.append(off + rng.gauss(0.0, 0.1))
                labels.append(("ws", f"s{s}", "run"))
        _, lo_i, hi_i = report.bootstrap_ci(diffs)
        est, lo_c, hi_c = report.bootstrap_ci(diffs, clusters=labels)
        # Resampling turns as if independent badly understates the spread between sessions.
        self.assertGreater(hi_c - lo_c, 3 * (hi_i - lo_i))
        self.assertTrue(lo_c <= est <= hi_c)
        # Same seed, same answer; one cluster cannot give an interval.
        self.assertEqual(report.bootstrap_ci(diffs, clusters=labels), (est, lo_c, hi_c))
        self.assertEqual(report.bootstrap_ci([1.0, 2.0, 3.0], clusters=["a"] * 3), (2.0, None, None))
        with self.assertRaises(report.ReportError):
            report.bootstrap_ci([1.0, 2.0], clusters=["a"])

    def test_cluster_bootstrap_with_singleton_clusters_matches_the_median(self):
        # One value per cluster: every resample is a plain resample, the estimate is the plain median.
        diffs = [float(d) for d in range(-20, 21)]
        est, lo, hi = report.bootstrap_ci(diffs, clusters=[str(i) for i in range(len(diffs))])
        self.assertEqual(est, 0.0)
        self.assertLess(lo, 0.0)
        self.assertGreater(hi, 0.0)

    def test_interval_text_without_an_interval(self):
        self.assertIn("one session", report.fci((5.0, None, None), 0, 1.0))

    def test_edge_inputs(self):
        self.assertIsNone(report.bootstrap_ci([]))
        self.assertEqual(report.bootstrap_ci([4.0]), (4.0, 4.0, 4.0))
        self.assertEqual(report.bootstrap_ci([1.0, None, float("nan"), 3.0, 2.0])[0], 2.0)  # junk values dropped
        with self.assertRaises(report.ReportError):
            report.paired_diff_ci([1.0, 2.0], [1.0])


class TestPairing(unittest.TestCase):
    def test_pairs_match_on_workspace_session_turn_rep(self):
        idx = idx_of(
            make_turn("B0", turn=0, rep=1, ttft=100), make_turn("B0", turn=1, rep=1, ttft=200),
            make_turn("B0", turn=0, rep=2, ttft=300), make_turn("B0", ws="rust", session="rust-qa-1", ttft=400),
            make_turn("S1", turn=0, rep=1, ttft=50), make_turn("S1", turn=1, rep=1, ttft=150),
            make_turn("S1", turn=0, rep=2, ttft=250),
            make_turn("S1", turn=0, rep=3, ttft=999))               # no B0 partner: must be dropped
        a, b = report.paired(idx["H1"]["B0"], idx["H1"]["S1"], "ttft")
        self.assertEqual(len(a), 3)
        self.assertEqual(sorted(zip(a, b)), [(100, 50), (200, 150), (300, 250)])

    def test_missing_metric_drops_the_pair_and_where_filters_on_the_config_side(self):
        t_none = make_turn("S1", turn=1, ttft=1.0)
        t_none["ttft_ms"] = None
        idx = idx_of(make_turn("B0", turn=0, ttft=100), make_turn("B0", turn=1, ttft=200),
                     make_turn("S1", turn=0, ttft=60, typing="instant"), t_none)
        a, b = report.paired(idx["H1"]["B0"], idx["H1"]["S1"], "ttft")
        self.assertEqual((a, b), ([100.0], [60.0]))
        a, b = report.paired(idx["H1"]["B0"], idx["H1"]["S1"], "ttft", lambda t: t["typing"] == "typed")
        self.assertEqual((a, b), ([], []))

    def test_hardware_profiles_never_mix(self):
        idx = idx_of(make_turn("B0", hw="H1", ttft=100), make_turn("S1", hw="H2", ttft=1))
        self.assertEqual(set(idx), {"H1", "H2"})
        self.assertNotIn("S1", idx["H1"])

    def test_runs_never_pair_with_each_other(self):
        # B0 from one run and S1 from another share workspace, session, turn and rep but not the schedule.
        idx = idx_of(make_turn("B0", ttft=100, run_id="20261201T100000Z"),
                     make_turn("S1", ttft=50, run_id="20261201T110000Z"))
        self.assertEqual(report.paired(idx["H1"]["B0"], idx["H1"]["S1"], "ttft"), ([], []))
        # Both runs keep their own turns side by side.
        idx = idx_of(make_turn("B0", ttft=100, run_id="20261201T100000Z"),
                     make_turn("B0", ttft=7, run_id="20261201T110000Z"))
        self.assertEqual(sorted(t["ttft_ms"] for t in idx["H1"]["B0"].values()), [7, 100])

    def test_the_same_turn_twice_is_an_error(self):
        with self.assertRaises(report.ReportError):
            report.index_turns([make_turn("B0"), make_turn("B0")])

    def test_summary_columns_use_only_turns_the_baseline_ran(self):
        # S1 has an extra session B0 never ran (a budget drop on one side): it must not enter S1's summary.
        idx = idx_of(make_turn("B0", session="s-a", wall=1000), make_turn("S1", session="s-a", wall=900),
                     make_turn("S1", session="s-extra", wall=99999))
        self.assertEqual(set(report.shared_with_base(idx["H1"], "S1")), set(idx["H1"]["B0"]))
        self.assertEqual(len(report.shared_with_base(idx["H1"], "B0")), 1)
        text = report.table_main({"runs": [], "turns": [], "prefill": [], "cases": []}, idx, "H1")
        self.assertNotIn("99999", text.replace(",", ""))


class TestMetrics(unittest.TestCase):
    def test_decode_rate_weights_each_requests_rate_by_its_tokens(self):
        # 50 tokens at 50 tok/s and 150 tokens at 100 tok/s: (50*50 + 150*100) / 200.
        t = make_turn()
        t["requests"].append(dict(t["requests"][0], completion_tokens=150, decode_ms=1000.0, decode_tok_s=100.0))
        self.assertAlmostEqual(report.metric_value(t, "tok_s"), 87.5)
        # A one-token reply carries no rate (no inter-token gap) and so adds nothing to the mean.
        t["requests"].append(dict(t["requests"][0], completion_tokens=1, decode_ms=5.0, decode_tok_s=None))
        self.assertAlmostEqual(report.metric_value(t, "tok_s"), 87.5)

    def test_pass_rate_none_without_checks(self):
        self.assertIsNone(report.metric_value(make_turn(passed=0, total=0), "pass"))
        self.assertEqual(report.metric_value(make_turn(passed=1, total=2), "pass"), 0.5)

    def test_first_request_figures_beside_the_whole_turn(self):
        # The first request runs on the experts the turn found; later ones on what the turn moved in.
        t = make_turn(hit=0.6)
        t["requests"].append(dict(t["requests"][0], completion_tokens=150, decode_tok_s=100.0, hit_rate=0.95))
        self.assertAlmostEqual(report.metric_value(t, "hit1"), 0.6)
        self.assertAlmostEqual(report.metric_value(t, "tok_s1"), 50.0)
        self.assertAlmostEqual(report.metric_value(t, "hit"), (0.6 * 50 + 0.95 * 150) / 200)
        t["requests"] = []
        self.assertIsNone(report.metric_value(t, "hit1"))
        self.assertIsNone(report.metric_value(t, "tok_s1"))
        # both rows sit right after their whole-turn counterparts
        keys = [m[0] for m in report.METRICS]
        self.assertEqual(keys.index("tok_s1"), keys.index("tok_s") + 1)
        self.assertEqual(keys.index("hit1"), keys.index("hit") + 1)


class TestExpertIndexTable(unittest.TestCase):
    def test_lookups_levels_and_passes(self):
        turns = [make_turn("S16I", spec={"index_lookups": 1, "index_level": "project", "index_moved": 30,
                                         "index_place_ms": 9.0}),
                 make_turn("S16I", turn=1, spec={"index_lookups": 0}),
                 make_turn("S16", spec={"index_lookups": 1, "index_level": "none"}),
                 make_turn("B0")]
        s = report.index_stats(turns[:2])
        self.assertEqual((s["n"], s["lookups_per_turn"], s["moved_per_turn"], s["place_ms_per_turn"]),
                         (2, 0.5, 15.0, 4.5))
        self.assertEqual(s["levels"], {"none": 0, "project": 1, "files": 0, "kinds": 0})
        passes = [{"kind": "pass", "hw": "H1", "config": "S16I", "status": "ok", "read_s": 12.0,
                   "workspaces": [{"done": 10, "skipped": 2, "tokens": 5000}]},
                  {"kind": "pass", "hw": "H1", "config": "S16I", "status": "failed", "read_s": 1.0,
                   "workspaces": []}]
        ds = {"runs": [], "turns": turns, "prefill": [], "cases": [], "index_passes": passes}
        text = report.table_index(ds, idx_of(*turns), "H1")
        # S16I: two turns, one pass (the failed one is not counted), 8 files and 5000 tokens in 12 s
        self.assertIn(r"S16I (base) & indexed & 2 & 0.50 & 1/0/0 & 15.0 & 4.5 & 0 & 1 & 8 / 5000 & 12.0", text)
        self.assertIn(r"S16 (base) & learned & 1 & 1.00 & 0/0/1", text)
        self.assertNotIn("B0 (base) &", text)                   # only the index configs have a row
        self.assertEqual(results.blank_speculation()["index_level"], "")


class TestSpeculatorPR(unittest.TestCase):
    def test_precision_and_recall_use_the_confidence_cutoff(self):
        pred = [{"path": "a.cpp", "confidence": 0.9}, {"path": "./b.cpp", "confidence": 0.8},
                {"path": "c.cpp", "confidence": 0.2}]                # c is under the cutoff and ignored
        t = make_turn("S23", spec={"predicted": pred}, reads=["a.cpp", "b.cpp", "d.cpp", "e.cpp"])
        pr = report.speculator_pr([t])
        self.assertEqual(pr["precision"], 1.0)                      # a and b were both read
        self.assertEqual(pr["recall"], 0.5)                         # 2 of 4 read files were predicted

    def test_undefined_when_nothing_predicted_or_read(self):
        pr = report.speculator_pr([make_turn("S23")])
        self.assertIsNone(pr["precision"])
        self.assertIsNone(pr["recall"])


AHEAD = {"ahead_calls": 1}                                         # an S1 turn that did read ahead


class TestKillCriteria(unittest.TestCase):
    def s1_idx(self, instant_s1: float, with_instant: bool = True, spec: dict | None = AHEAD) -> dict:
        """B0 and S1 turns: a paste turn 1000 -> 500 ms, a typed first turn 1000 -> 800, an instant turn."""
        ts = [make_turn("B0", turn=0, typing="paste_then_instruct", ttft=1000, session="s-a"),
              make_turn("S1", turn=0, typing="paste_then_instruct", ttft=500, session="s-a", spec=spec),
              make_turn("B0", turn=1, typing="typed", ttft=1000, session="s-b"),
              make_turn("S1", turn=1, typing="typed", ttft=800, session="s-b", spec=spec)]
        if with_instant:
            ts += [make_turn("B0", turn=1, typing="instant", ttft=100, session="s-c"),
                   make_turn("S1", turn=1, typing="instant", ttft=instant_s1, session="s-c", spec=spec)]
        return idx_of(*ts)

    def test_s1_not_measured_when_no_turn_read_ahead(self):
        # A server without /v1/ahead/prefill: S1 behaves as B0 and its numbers judge nothing.
        feats = report.evaluate_kill(self.s1_idx(103.0, spec=None), "H1")
        self.assertEqual(part_ok(feats, "S1"), [None])
        self.assertEqual(verdict(feats, "S1"), "not measured")
        self.assertEqual(sum(f["feature"] == "S1" for f in feats), 1)

    def test_s1_keep(self):
        feats = report.evaluate_kill(self.s1_idx(103.0), "H1")
        self.assertEqual(part_ok(feats, "S1"), [True, True])
        self.assertEqual(verdict(feats, "S1"), "keep")

    def test_s1_drop_when_instant_regresses_more_than_5_ms(self):
        feats = report.evaluate_kill(self.s1_idx(106.0), "H1")
        self.assertEqual(part_ok(feats, "S1"), [True, False])
        self.assertEqual(verdict(feats, "S1"), "drop")

    def test_s1_not_measured_without_the_instant_case(self):
        feats = report.evaluate_kill(self.s1_idx(0.0, with_instant=False), "H1")
        self.assertEqual(part_ok(feats, "S1"), [True, None])
        self.assertEqual(verdict(feats, "S1"), "not measured")

    def test_s1_drop_when_gain_is_under_30_percent(self):
        idx = idx_of(make_turn("B0", turn=0, typing="paste_then_instruct", ttft=1000),
                     make_turn("S1", turn=0, typing="paste_then_instruct", ttft=800, spec=AHEAD),
                     make_turn("B0", turn=1, typing="instant", ttft=100),
                     make_turn("S1", turn=1, typing="instant", ttft=100, spec=AHEAD))
        feats = report.evaluate_kill(idx, "H1")
        self.assertEqual(part_ok(feats, "S1")[0], False)
        self.assertEqual(verdict(feats, "S1"), "drop")

    def test_s2s3_keep_and_drop(self):
        pred = [{"path": "a.cpp", "confidence": 0.9}, {"path": "b.cpp", "confidence": 0.9}]
        good = make_turn("S123", spec={"predicted": pred}, reads=["a.cpp", "b.cpp"], wall=4000)
        feats = report.evaluate_kill(idx_of(good, make_turn("S1", wall=5000)), "H1")
        self.assertEqual(part_ok(feats, "S2+S3"), [True, True])
        self.assertEqual(verdict(feats, "S2+S3"), "keep")
        # Same guesses but 4 of 5 predictions wrong (precision 40 percent) and a slower wall time.
        pred2 = [{"path": "a.cpp", "confidence": 0.9}] + [{"path": f"x{i}.cpp", "confidence": 0.9} for i in range(4)]
        bad = make_turn("S123", spec={"predicted": pred2}, reads=["a.cpp"], wall=6000)
        feats = report.evaluate_kill(idx_of(bad, make_turn("S1", wall=5000)), "H1")
        self.assertEqual(part_ok(feats, "S2+S3"), [False, False])
        self.assertEqual(verdict(feats, "S2+S3"), "drop")

    def test_s4_thresholds(self):
        base = make_turn("S123", wall=5000, passed=2, total=2)
        full = make_turn("FULL", wall=4400, passed=2, total=2, spec={"context_block_tokens": 3000})
        feats = report.evaluate_kill(idx_of(base, full), "H1", context_budget=4096)
        # FULL is the only config with S4 on and it has S5 on too: the row judges both and says so.
        self.assertEqual(part_ok(feats, "S4+S5"), [True, True, True])         # 12 percent faster
        self.assertNotIn("S4", [f["feature"] for f in feats])
        self.assertIn("S4 and S5 together", feats[[f["feature"] for f in feats].index("S4+S5")]["parts"][0]["name"])
        slow = make_turn("FULL", wall=4800, passed=1, total=2, spec={"context_block_tokens": 9000})
        feats = report.evaluate_kill(idx_of(base, slow), "H1", context_budget=4096)
        self.assertEqual(part_ok(feats, "S4+S5"), [False, False, False])
        self.assertEqual(verdict(feats, "S4+S5"), "drop")

    def test_s5_needs_an_interval_clear_of_zero(self):
        # Hit rate 0.80 -> 0.90 on every first turn: a clear, constant improvement.
        pairs = []
        for i in range(12):
            pairs.append(make_turn("B0", session=f"s{i}", turn=0, hit=0.80))
            pairs.append(make_turn("S5", session=f"s{i}", turn=0, hit=0.90))
        feats = report.evaluate_kill(idx_of(*pairs), "H1")
        self.assertEqual(verdict(feats, "S5"), "keep")
        # No change at all: both intervals sit on zero, so the feature is dropped.
        same = []
        for i in range(12):
            same.append(make_turn("B0", session=f"s{i}", turn=0))
            same.append(make_turn("S5", session=f"s{i}", turn=0))
        self.assertEqual(verdict(report.evaluate_kill(idx_of(*same), "H1"), "S5"), "drop")

    def test_s5_from_one_session_is_not_measured(self):
        # Twelve repetitions of one session are one cluster: the improvement cannot be told from that session.
        one = []
        for rep in range(1, 13):
            one.append(make_turn("B0", session="s0", turn=0, rep=rep, hit=0.80))
            one.append(make_turn("S5", session="s0", turn=0, rep=rep, hit=0.90))
        self.assertEqual(verdict(report.evaluate_kill(idx_of(*one), "H1"), "S5"), "not measured")

    def test_s5_is_judged_against_b0c_when_it_ran(self):
        # B0 (base server) is slow, B0C (cache server, no warm-up) is as good as S5: the gain over B0
        # is the cache profile's, not the warm-up's, so S5 must be judged against B0C and dropped.
        turns = []
        for i in range(12):
            turns.append(make_turn("B0", session=f"s{i}", turn=0, hit=0.80))
            turns.append(make_turn("B0C", session=f"s{i}", turn=0, hit=0.90))
            turns.append(make_turn("S5", session=f"s{i}", turn=0, hit=0.90))
        feats = report.evaluate_kill(idx_of(*turns), "H1")
        self.assertEqual(verdict(feats, "S5"), "drop")
        part = next(f for f in feats if f["feature"] == "S5")["parts"][0]
        self.assertIn("over B0C", part["name"])
        self.assertNotIn("cross-profile", part["value"])
        # Without B0C the fallback to B0 is named as a cross-profile comparison.
        no_b0c = [t for t in turns if t["config"] != "B0C"]
        feats = report.evaluate_kill(idx_of(*no_b0c), "H1")
        part = next(f for f in feats if f["feature"] == "S5")["parts"][0]
        self.assertIn("over B0 ", part["name"])
        self.assertIn("cross-profile", part["value"])
        self.assertEqual(verdict(feats, "S5"), "keep")

    def test_s2s3_wall_time_compares_s123_with_s1_directly(self):
        # S123 and S1 both run on the base profile (the speculator rides the main session), so the
        # wall part is the plain paired S123 - S1 difference, whatever B0 and B0C did.
        pred = [{"path": "a.cpp", "confidence": 0.9}]
        turns = [make_turn("B0", wall=5000), make_turn("B0C", wall=4000), make_turn("S1", wall=5000),
                 make_turn("S123", wall=4000, spec={"predicted": pred}, reads=["a.cpp"])]
        feats = report.evaluate_kill(idx_of(*turns), "H1")
        wall = next(f for f in feats if f["feature"] == "S2+S3")["parts"][1]
        self.assertTrue(wall["ok"])
        self.assertNotIn("B0C", wall["name"])
        self.assertNotIn("cross-profile", wall["value"])
        self.assertTrue(wall["value"].endswith("1000 ms"), wall["value"])
        # Slower than S1: the part fails, with or without the baselines.
        turns[-1] = make_turn("S123", wall=5500, spec={"predicted": pred}, reads=["a.cpp"])
        for subset in (turns, turns[2:]):
            wall = next(f for f in report.evaluate_kill(idx_of(*subset), "H1")
                        if f["feature"] == "S2+S3")["parts"][1]
            self.assertFalse(wall["ok"])
        self.assertEqual((results_profile("S123"), results_profile("S1")), ("base", "base"))

    def test_full_against_s123_is_marked_cross_profile(self):
        turns = [make_turn("S123", wall=5000), make_turn("FULL", wall=4000)]
        part = next(f for f in report.evaluate_kill(idx_of(*turns), "H1") if f["feature"] == "S4+S5")["parts"][0]
        self.assertIn("cross-profile: FULL on cache, S123 on base", part["value"])

    def test_kill_caption_names_the_server_profiles(self):
        ds = {"runs": [], "turns": []}
        text = report.table_kill(ds, {}, 4096)
        self.assertIn("conversation-cache-mib 8192", text)
        self.assertIn("B0C", text)

    def test_no_data_is_not_measured_everywhere(self):
        feats = report.evaluate_kill({}, "H1")
        self.assertEqual({f["verdict"] for f in feats}, {"not measured"})


class TestGeneratedFiles(unittest.TestCase):
    def setUp(self):
        (WORK_DIR / "test-tmp").mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="report-", dir=WORK_DIR / "test-tmp"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make_run(self, with_micro: bool = True) -> Path:
        """Write a synthetic run folder: manifest, turns for B0 and S1, and microbench lines."""
        run_id = results.make_run_id(datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc), "synthetic")
        run_dir = results.create_run_dir(run_id, self.tmp)
        manifest = {"run_id": run_id, "started": "2026-12-01T12:00:00+00:00", "ended": "2026-12-01T13:00:00+00:00",
                    "host": {"os": "test", "cpu": "test", "ram_gib": 1},
                    "gpus": [{"index": 1, "name": "GPU", "vram_mib": 1, "power_limit_w": 575, "driver": "d",
                              "pcie_gen": 5, "pcie_width": 8}],
                    "engine_commit": "abcdef1234567890", "harness_commit": "1234567890abcdef",
                    "model": {"file": "m.basalt", "size_bytes": 1},
                    "server_configs": {"H1": {"models": [{"gpu": "1"}]}}, "matrix": {}, "executed_order": [],
                    "budget": {"dropped": []}, "preflight": {}}
        results.write_manifest(run_dir, manifest)
        w = results.TurnsWriter(run_dir, run_id)
        for cfg, ttft in (("B0", 1000.0), ("S1", 400.0)):
            for rep in (1, 2):
                w.append(make_turn(cfg, rep=rep, ttft=ttft + rep, run_id=run_id, typing="paste_then_instruct"))
        if with_micro:
            lines = [{"kind": "prefill_curve", "hw": "H1", "tokens": 512, "rep": 1, "ms": 210.0},
                     {"kind": "prefill_curve", "hw": "H1", "tokens": 1024, "rep": 1, "ms": 400.0},
                     {"kind": "ttft_case", "hw": "H1", "case": "paste", "ahead": False, "rep": 1, "ttft_ms": 900.0},
                     {"kind": "ttft_case", "hw": "H1", "case": "paste", "ahead": True, "rep": 1, "ttft_ms": 50.0}]
            with open(run_dir / "microbench_a.jsonl", "w", encoding="utf-8") as f:
                f.write("\n".join(json.dumps(x) for x in lines) + "\n")
        return run_dir

    def test_no_data_writes_every_file_with_not_measured(self):
        paper = self.tmp / "paper"
        ds = report.load_dataset([])
        out = report.generate(ds, paper)
        for name in ("main_H1.tex", "category_H1.tex", "waste_H1.tex", "prefill_curve.tex", "ttft_cases.tex",
                     "kill.tex", "provenance.tex"):
            text = (paper / "tables" / name).read_text(encoding="utf-8")
            self.assertIn("not measured", text, name)
            self.assertIn("Runs: none", text if name != "provenance.tex" else "Runs: none")
        for name in ("fig_latency_H1", "fig_prefill_curve", "fig_ttft_cases"):
            self.assertTrue((paper / "figures" / (name + ".pdf")).is_file())
            self.assertTrue((paper / "figures" / (name + ".png")).is_file())
        self.assertTrue(out["files"])

    def test_run_folder_round_trip(self):
        run_dir = self.make_run()
        ds = report.load_dataset([run_dir])
        self.assertEqual((len(ds["runs"]), len(ds["turns"]), len(ds["prefill"]), len(ds["cases"])), (1, 4, 2, 2))
        paper = self.tmp / "paper"
        out = report.generate(ds, paper)
        main = (paper / "tables" / "main_H1.tex").read_text(encoding="utf-8")
        self.assertIn(run_dir.name, main.replace("\\_", "_"))
        self.assertIn("abcdef1234", main)                           # engine commit
        self.assertIn("575 W", main)                                # power limit of GPU 1
        self.assertIn("baseline", main)
        self.assertNotIn("-0.0", main)
        # S5 and FULL have no turns at all: their rows must say so, not show numbers.
        self.assertIn("S5 (cache) & 0 & not measured", main)
        # Every config is labelled with the server profile it ran on, and the caption says what each is.
        self.assertIn("B0 (base) &", main)
        self.assertIn("B0C (cache) &", main)
        self.assertIn("conversation-cache-mib 8192", main)
        cases = (paper / "tables" / "ttft_cases.tex").read_text(encoding="utf-8")
        self.assertIn("900.0", cases)
        self.assertIn("50.0", cases)
        self.assertIn("keep", report.summary_text(ds, out) + "keep")   # the summary renders without error
        # No index config ran: no index table, and no passes read.
        self.assertFalse((paper / "tables" / "index_H1.tex").exists())
        self.assertEqual(ds["index_passes"], [])

    def test_index_passes_are_read_from_the_run(self):
        run_dir = self.make_run(with_micro=False)
        w = results.TurnsWriter(run_dir, run_dir.name)
        w.append(make_turn("S16I", run_id=run_dir.name, spec={"index_lookups": 1, "index_level": "project"}))
        lines = [{"kind": "pass", "hw": "H1", "config": "S16I", "rep": 1, "status": "ok", "read_s": 3.5,
                  "workspaces": [{"done": 4, "skipped": 0, "tokens": 800}]},
                 {"kind": "end", "hw": "H1", "config": "S16I", "rep": 1, "projects": []}]
        (run_dir / "index.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
        ds = report.load_dataset([run_dir])
        self.assertEqual([(p["kind"], p["run_id"]) for p in ds["index_passes"]], [("pass", run_dir.name)])
        paper = self.tmp / "paper"
        report.generate(ds, paper)
        text = (paper / "tables" / "index_H1.tex").read_text(encoding="utf-8")
        self.assertIn("4 / 800 & 3.5", text)
        (run_dir / "index.jsonl").write_text("{broken\n", encoding="utf-8")
        with self.assertRaises(report.ReportError):
            report.load_dataset([run_dir])

    def test_bad_microbench_line_is_named(self):
        run_dir = self.make_run(with_micro=False)
        with open(run_dir / "microbench_bad.jsonl", "w", encoding="utf-8") as f:
            f.write('{"kind": "ttft_case", "hw": "H1"}\n')
        with self.assertRaises(report.ReportError) as cm:
            report.load_dataset([run_dir])
        self.assertIn("microbench_bad.jsonl:1", str(cm.exception))

    def test_native_microbench_files(self):
        # The files microbench itself writes: measured lines are reduced, failed or engine-less lines skipped.
        run_dir = self.make_run(with_micro=False)
        curve = [{"run_id": run_dir.name, "kind": "prefill-curve", "hw": "H1", "rep": 1, "size": 512,
                  "read_tokens": 515, "server_prompt_ms": 210.0, "error": None},
                 {"run_id": run_dir.name, "kind": "prefill-curve", "hw": "H1", "rep": 2, "size": 512,
                  "read_tokens": 515, "server_prompt_ms": None, "error": None},          # mock: no engine figure
                 {"run_id": run_dir.name, "kind": "prefill-curve", "hw": "H1", "rep": 3, "size": 512,
                  "read_tokens": 0, "server_prompt_ms": None, "error": "HTTP 500"}]      # failed request
        ttft = [{"run_id": run_dir.name, "kind": "ttft", "hw": "H1", "rep": 1, "case": "instant", "ahead": False,
                 "ttft_ms": 80.0, "error": None},
                {"run_id": run_dir.name, "kind": "ttft", "hw": "H1", "rep": 1, "case": "instant", "ahead": True,
                 "ttft_ms": 82.5, "error": None}]
        for name, lines in (("prefill-curve.jsonl", curve), ("ttft.jsonl", ttft)):
            with open(run_dir / name, "w", encoding="utf-8") as f:
                f.write("\n".join(json.dumps(x) for x in lines) + "\n")
        ds = report.load_dataset([run_dir])
        self.assertEqual([(r["tokens"], r["ms"]) for r in ds["prefill"]], [(515, 210.0)])
        self.assertEqual(sorted((r["case"], r["ahead"], r["ttft_ms"]) for r in ds["cases"]),
                         [("instant", False, 80.0), ("instant", True, 82.5)])
        self.assertTrue(all(r["run_id"] == run_dir.name for r in ds["prefill"] + ds["cases"]))

    def test_provenance_reads_git_state_and_marks_mock_runs(self):
        # abbench and microbench record commits as git_state() dicts and leave GPU facts null in mock runs
        self.assertEqual(report.commit_text({"path": "x", "commit": "78fe91c3cc425eef", "dirty": True}),
                         "78fe91c3cc (dirty)")
        self.assertEqual(report.commit_text({"path": "x", "commit": None, "dirty": None}), "not recorded")
        self.assertEqual(report.commit_text("abcdef1234567890"), "abcdef1234")
        ds = {"runs": [{"run_id": "20261201T120000Z-mock-smoke", "mock": True,
                        "engine_commit": {"commit": "78fe91c3cc425eef", "dirty": False},
                        "gpus": [{"index": 1, "power_limit_w": None}], "server_configs": {}}],
              "turns": [], "prefill": [], "cases": []}
        text = report.prov_text(report.provenance(ds))
        self.assertIn("Engine commit: 78fe91c3cc.", text)
        self.assertIn("GPU power limit: not recorded.", text)
        self.assertIn("Mock server, not the engine: 20261201T120000Z-mock-smoke.", text)
        self.assertNotIn("None", text)

    def test_thresholds_follow_the_speculation_layer(self):
        from specbench.speculate import SpecConfig
        self.assertEqual(report.CONFIDENCE_CUTOFF, SpecConfig().cache_threshold)
        self.assertEqual(report.DEFAULT_CONTEXT_BUDGET, SpecConfig().context_budget_tokens)

    def test_mock_runs_are_skipped_and_never_mixed_with_real_runs(self):
        real = self.make_run(with_micro=False)
        mock_root = self.tmp / "mock"
        mock_root.mkdir()
        mock_id = results.make_run_id(datetime(2026, 12, 1, 14, 0, 0, tzinfo=timezone.utc), "mock")
        mock_dir = results.create_run_dir(mock_id, mock_root)
        results.write_manifest(mock_dir, dict(json.loads((real / "manifest.json").read_text(encoding="utf-8")),
                                              run_id=mock_id, mock=True))
        # Default: the mock run is left out, the real one is reported.
        ds = report.load_dataset([real, mock_dir])
        self.assertEqual([m["run_id"] for m in ds["runs"]], [real.name])
        # Asked for alone, a mock run is reported; together with a real run it is an error.
        self.assertEqual(len(report.load_dataset([mock_dir], include_mock=True)["runs"]), 1)
        with self.assertRaises(report.ReportError):
            report.load_dataset([real, mock_dir], include_mock=True)

    def test_a_run_named_twice_is_loaded_once(self):
        run_dir = self.make_run(with_micro=False)
        ds = report.load_dataset([run_dir, run_dir.parent, run_dir])
        self.assertEqual((len(ds["runs"]), len(ds["turns"])), (1, 4))
        report.index_turns(ds["turns"])                             # no duplicate turn

    def test_waste_caption_counts_warm_reads_as_waste(self):
        idx = idx_of(make_turn("B0"), make_turn("S23", spec={"wasted_gpu_ms": 30.0}))
        text = report.table_waste({"runs": [], "turns": [], "prefill": [], "cases": []}, idx, "H1")
        self.assertIn("every warm-up read", text)

    def test_missing_folder_is_an_error(self):
        with self.assertRaises(report.ReportError):
            report.load_dataset([self.tmp / "nope"])


if __name__ == "__main__":
    unittest.main()
