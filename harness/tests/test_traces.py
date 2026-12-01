"""Typing traces: determinism, every variant's shape, debounce fire points and replay timing."""
from __future__ import annotations

import random
import unittest

from specbench import traces

TEXT = "Why does the release build fail after the last merge into main, and which file do I fix?"
PASTE = "int main(void) {\n    return compute(42);\n}\n"


class ManualClock:
    """A fake clock: now() is a number the test controls, sleep_until() jumps to the target."""

    def __init__(self, start: float = 100.0):
        self.t = start
        self.sleeps = []

    def now(self) -> float:
        return self.t

    def sleep_until(self, target: float) -> None:
        self.sleeps.append(target)
        if target > self.t:
            self.t = target


def gen(variant: str, seed: int = 3, wpm: float = 80):
    """A trace of TEXT in ``variant`` (with the paste text only where it applies)."""
    return traces.generate(TEXT, variant, wpm, seed, paste_text=PASTE if variant == "paste_then_instruct" else None)


class GenerateTests(unittest.TestCase):
    def test_deterministic_per_seed(self):
        # Same inputs give the identical trace; another seed gives another one.
        for v in traces.VARIANTS:
            self.assertEqual(gen(v, 11), gen(v, 11), v)
        self.assertNotEqual(gen("typed", 1), gen("typed", 2))

    def test_global_rng_untouched(self):
        # Generation must use its own Random, never the module-level one.
        random.seed(1234)
        expected = random.random()
        random.seed(1234)
        for v in traces.VARIANTS:
            gen(v)
        self.assertEqual(random.random(), expected)

    def test_every_variant_rebuilds_its_message_and_ends_in_one_enter(self):
        for v in traces.VARIANTS:
            ev = gen(v)
            self.assertEqual(ev[-1]["op"], "enter", v)
            self.assertEqual(sum(1 for e in ev if e["op"] == "enter"), 1, v)
            times = [e["t_ms"] for e in ev]
            self.assertEqual(times, sorted(times), v)
            self.assertTrue(all(set(e) == {"t_ms", "op", "text", "pos"} for e in ev), v)
            self.assertEqual(traces.apply_events(ev), traces.final_text(TEXT, v, PASTE if v == "paste_then_instruct"
                                                                         else None), v)

    def test_instant_is_one_paste_then_enter_at_zero(self):
        ev = gen("instant")
        self.assertEqual([e["op"] for e in ev], ["paste", "enter"])
        self.assertEqual([e["t_ms"] for e in ev], [0, 0])
        self.assertEqual(ev[0]["text"], TEXT)

    def test_paste_then_instruct_pastes_first(self):
        ev = gen("paste_then_instruct")
        self.assertEqual(ev[0]["op"], "paste")
        self.assertEqual(ev[0]["text"], PASTE)
        self.assertTrue(all(e["op"] == "insert" for e in ev[1:-1]))
        self.assertEqual(traces.apply_events(ev), PASTE + traces.PASTE_SEPARATOR + TEXT)

    def test_typed_speed_and_thinking_pauses(self):
        ev = gen("typed", wpm=60)
        gaps = [b["t_ms"] - a["t_ms"] for a, b in zip(ev, ev[1:])]
        # 60 wpm is 200 ms a key on average; jitter keeps every gap positive
        mean_key = sum(gaps) / len(gaps)
        self.assertGreater(mean_key, 150)
        self.assertGreater(min(gaps), 0)
        # 17 words: at least one thinking pause of 0.6 s or more
        self.assertTrue(any(g >= 600 for g in gaps))

    def test_backspace_has_several_typo_runs(self):
        for seed in range(10):
            ev = gen("backspace", seed)
            runs, prev = 0, None
            for e in ev:
                if e["op"] == "delete" and prev != "delete":
                    runs += 1
                prev = e["op"]
            self.assertGreaterEqual(runs, 2, seed)
            # every delete is a backspace at the end of the draft
            draft = ""
            for e in ev[:-1]:
                if e["op"] == "delete":
                    self.assertEqual(e["pos"], len(draft) - 1)
                draft = traces._apply(draft, e)

    def test_mid_edit_replaces_a_middle_word(self):
        ev = gen("mid_edit", 5)
        dels = [e for e in ev if e["op"] == "delete"]
        self.assertTrue(dels)
        end = len(TEXT)
        # the deletions happen in the middle of the draft, not at its end
        self.assertTrue(all(0 < e["pos"] < end - 5 for e in dels))
        # characters typed after the deletions go back into the middle
        after = ev[ev.index(dels[-1]) + 1:-1]
        self.assertTrue(after and all(e["op"] == "insert" and e["pos"] < end - 5 for e in after))

    def test_bad_inputs_are_refused(self):
        with self.assertRaises(ValueError):
            traces.generate("", "typed", 80, 1)
        with self.assertRaises(ValueError):
            traces.generate(TEXT, "shouting", 80, 1)
        with self.assertRaises(ValueError):
            traces.generate(TEXT, "typed", 0, 1)
        with self.assertRaises(ValueError):
            traces.generate(TEXT, "typed", 80, "seed")
        with self.assertRaises(ValueError):
            traces.generate(TEXT, "paste_then_instruct", 80, 1)
        with self.assertRaises(ValueError):
            traces.generate(TEXT, "typed", 80, 1, paste_text="x")
        with self.assertRaises(ValueError):
            traces.generate("two words", "mid_edit", 80, 1)


class DebounceTests(unittest.TestCase):
    EVENTS = [
        {"t_ms": 100, "op": "insert", "text": "a", "pos": 0},
        {"t_ms": 200, "op": "insert", "text": "b", "pos": 1},
        {"t_ms": 900, "op": "insert", "text": "c", "pos": 2},      # 700 ms gap before this one
        {"t_ms": 1000, "op": "paste", "text": "XYZ", "pos": 3},
        {"t_ms": 1100, "op": "delete", "text": "Z", "pos": 5},
        {"t_ms": 1500, "op": "enter", "text": "", "pos": 5},        # exactly 400 ms gap
    ]

    def test_fire_points(self):
        fires = list(traces.debounce(self.EVENTS, 400))
        self.assertEqual(fires, [
            {"t_ms": 600, "draft": "ab", "reason": "pause"},
            {"t_ms": 1000, "draft": "abcXYZ", "reason": "paste"},
            {"t_ms": 1500, "draft": "abcXY", "reason": "pause"},
        ])

    def test_shorter_pause_threshold_fires_more(self):
        fires = list(traces.debounce(self.EVENTS, 100))
        self.assertGreater(len(fires), 3)
        self.assertEqual(fires[0], {"t_ms": 200, "draft": "a", "reason": "pause"})

    def test_instant_fires_once_at_zero(self):
        fires = list(traces.debounce(gen("instant")))
        self.assertEqual(fires, [{"t_ms": 0, "draft": TEXT, "reason": "paste"}])

    def test_generated_trace_pauses_fire(self):
        ev = gen("typed", wpm=60)
        fires = list(traces.debounce(ev))
        self.assertTrue(fires)
        # every fire's draft is a prefix of the final message for a plain typed trace
        self.assertTrue(all(TEXT.startswith(f["draft"]) for f in fires))
        self.assertTrue(all(f["t_ms"] < ev[-1]["t_ms"] + 1 for f in fires))

    def test_malformed_events_are_refused(self):
        with self.assertRaises(ValueError):
            list(traces.debounce([]))
        with self.assertRaises(ValueError):
            list(traces.debounce(self.EVENTS[:-1]))                 # no enter
        with self.assertRaises(ValueError):
            list(traces.debounce(list(reversed(self.EVENTS))))      # time goes backwards
        with self.assertRaises(ValueError):
            list(traces.debounce(self.EVENTS, 0))


class ReplayTests(unittest.TestCase):
    def test_replay_calls_back_on_schedule(self):
        clock = ManualClock(start=50.0)
        fired, entered = [], []
        out = traces.replay(DebounceTests.EVENTS, lambda f, t: fired.append((f["draft"], t)),
                            lambda text, t: entered.append((text, t)), clock=clock)
        self.assertEqual(fired, [("ab", 50.6), ("abcXYZ", 51.0), ("abcXY", 51.5)])
        self.assertEqual(entered, [("abcXY", 51.5)])
        self.assertEqual(out["fires"], 3)
        self.assertEqual(out["typing_ms"], 1500)
        self.assertAlmostEqual(out["t_enter"] - out["t0"], 1.5)
        self.assertEqual(out["max_late_ms"], 0.0)

    def test_slow_callback_does_not_shift_later_events(self):
        clock = ManualClock(start=0.0)

        def slow(fire, t):
            if fire["draft"] == "ab":
                clock.t += 0.3                      # the first callback takes 300 ms (ends at 0.9 s)

        out = traces.replay(DebounceTests.EVENTS, slow, lambda text, t: None, clock=clock)
        # the enter is still due 1.5 s after the start, not 1.5 s plus the callbacks
        self.assertAlmostEqual(out["t_enter"], 1.5)
        self.assertAlmostEqual(out["max_late_ms"], 0.0, places=6)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            traces.replay(DebounceTests.EVENTS, None, lambda t, x: None, clock=ManualClock())
        with self.assertRaises(ValueError):
            traces.replay(DebounceTests.EVENTS, lambda f, t: None, lambda t, x: None, clock=object())


if __name__ == "__main__":
    unittest.main()
