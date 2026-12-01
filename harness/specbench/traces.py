"""Seeded typing traces, debounce fire points and real-time replay.

A trace is how a user produced a message: keystrokes, pastes, corrections and
finally Enter, each with a time.  Speculation only ever gets the idle time a
real user would give it, so traces are generated with human timing and then
replayed in real time against the server.

    generate(text, variant, wpm, seed, paste_text=None) -> events
    debounce(events, pause_ms=400)                      -> fire points
    replay(events, on_fire, on_enter, clock)            -> summary

Events are dicts {"t_ms", "op", "text", "pos"}:

    insert  ``text`` (one character) typed at ``pos``
    delete  ``text`` (one character) removed at ``pos`` (a backspace)
    paste   ``text`` inserted at ``pos`` at once
    enter   the message is sent; ``text`` is "" and ``pos`` is the draft length

Times are integer milliseconds from the start of the trace, non-decreasing,
and every trace ends in exactly one ``enter``.  Generation uses its own
``random.Random(seed)``, never the global RNG, so a (text, variant, wpm, seed,
paste_text) tuple always gives the same trace.
"""
from __future__ import annotations

import random
import time
from typing import Callable, Iterator

VARIANTS = ("typed", "paste_then_instruct", "instant", "backspace", "mid_edit")

# What separates the pasted block from the typed instruction (two Shift+Enter).
PASTE_SEPARATOR = "\n\n"

# Human timing constants.
_CHARS_PER_WORD = 5                    # the typing-speed convention behind "words per minute"
_JITTER_SIGMA = 0.30                   # log-normal spread of a single key gap
_JITTER_RANGE = (0.4, 3.0)             # key gap clamp, as multiples of the mean gap
_WORD_PAUSE = (0.3, 1.2)               # extra pause after a word, as multiples of the mean gap
_THINK_EVERY = (4, 9)                  # a thinking pause every this many words
_THINK_MS = (600.0, 2000.0)            # thinking pause length
_ENTER_GAP_MS = (150.0, 600.0)         # last keystroke to Enter
_BACKSPACE_GAP = (0.5, 0.9)            # backspaces are quicker than typing
_NOTICE_MS = (250.0, 700.0)            # time to notice a typo
_PASTE_AT_MS = (100, 400)              # when the paste lands
_AFTER_PASTE_MS = (800.0, 2500.0)      # from the paste to the first typed character
_EDIT_THINK_MS = (500.0, 1500.0)       # before going back to change a word
_RETURN_MS = (300.0, 900.0)            # moving the cursor back to the end

_LETTERS = "abcdefghijklmnopqrstuvwxyz"


def final_text(text: str, variant: str, paste_text: str | None = None) -> str:
    """The message a trace of this variant sends: the paste, the separator and the instruction, or the text."""
    if variant == "paste_then_instruct":
        return (paste_text or "") + PASTE_SEPARATOR + text
    return text


# ===========================================================================
# Generation
# ===========================================================================

class _Typist:
    """Builds an event list with human timing while tracking the draft text."""

    def __init__(self, rng: random.Random, wpm: float):
        self.rng = rng
        self.gap = 60000.0 / (float(wpm) * _CHARS_PER_WORD)   # mean ms between keys
        self.t = 0.0                                          # current time, float ms
        self.draft = ""
        self.events: list[dict] = []
        self.words_left = rng.randint(*_THINK_EVERY)           # words until the next thinking pause

    def _emit(self, op: str, text: str, pos: int) -> None:
        self.events.append({"t_ms": int(round(self.t)), "op": op, "text": text, "pos": pos})

    def wait(self, ms: float) -> None:
        """Let time pass with no keystroke."""
        self.t += max(0.0, ms)

    def key_gap(self) -> float:
        """One jittered inter-key gap (log-normal around the mean, clamped)."""
        f = self.rng.lognormvariate(0.0, _JITTER_SIGMA)
        return self.gap * min(max(f, _JITTER_RANGE[0]), _JITTER_RANGE[1])

    def type_char(self, ch: str, pos: int | None = None, count_words: bool = True) -> None:
        """Type one character at ``pos`` (default: the end), with word and thinking pauses after a word."""
        p = len(self.draft) if pos is None else pos
        self.t += self.key_gap()
        self.draft = self.draft[:p] + ch + self.draft[p:]
        self._emit("insert", ch, p)
        # A space or newline after a non-space ends a word.
        if count_words and ch in (" ", "\n") and p > 0 and self.draft[p - 1] not in (" ", "\n"):
            self.t += self.gap * self.rng.uniform(*_WORD_PAUSE)
            self.words_left -= 1
            if self.words_left <= 0:
                self.t += self.rng.uniform(*_THINK_MS)
                self.words_left = self.rng.randint(*_THINK_EVERY)

    def type_text(self, text: str) -> None:
        """Type ``text`` at the end of the draft, character by character."""
        for ch in text:
            self.type_char(ch)

    def backspace(self, pos: int) -> None:
        """Delete the character at ``pos`` (the one left of a cursor at pos + 1)."""
        if not 0 <= pos < len(self.draft):
            raise ValueError(f"backspace at {pos} outside a draft of {len(self.draft)} characters")
        self.t += self.gap * self.rng.uniform(*_BACKSPACE_GAP)
        ch = self.draft[pos]
        self.draft = self.draft[:pos] + self.draft[pos + 1:]
        self._emit("delete", ch, pos)

    def paste(self, text: str, pos: int | None = None) -> None:
        """Insert ``text`` at once."""
        p = len(self.draft) if pos is None else pos
        self.draft = self.draft[:p] + text + self.draft[p:]
        self._emit("paste", text, p)

    def enter(self, gap: bool = True) -> list[dict]:
        """Press Enter (after a short hesitation unless ``gap`` is False) and return the events."""
        if gap:
            self.t += self.rng.uniform(*_ENTER_GAP_MS)
        self._emit("enter", "", len(self.draft))
        return self.events


def _typo_char(rng: random.Random, right: str) -> str:
    """A wrong letter for ``right`` (same case when it is a letter)."""
    pool = [c for c in _LETTERS if c != right.lower()]
    c = rng.choice(pool)
    return c.upper() if right.isupper() else c


def _gen_backspace(ty: _Typist, text: str) -> None:
    """Type ``text`` with several typo-and-correct runs.

    At each chosen position the typist hits 1-3 wrong keys, sometimes keeps
    going for a character or two, notices, backspaces everything since the
    mistake and types the right characters.
    """
    rng = ty.rng
    cands = [i for i in range(1, len(text) - 1) if text[i].isalpha()]
    want = rng.randint(2, 4)                               # how many typo runs this message gets
    picks: list[int] = []
    for i in rng.sample(cands, len(cands)):
        if all(abs(i - j) >= 4 for j in picks):
            picks.append(i)
        if len(picks) >= want:
            break
    if len(picks) < 2:
        raise ValueError(f"backspace: text too short for several typo runs ({len(text)} characters)")
    picks.sort()
    i = 0
    for at in picks:
        ty.type_text(text[i:at])
        # wrong keys, then maybe a correct character or two after them
        wrong = "".join(_typo_char(rng, text[at + k] if at + k < len(text) else text[at])
                        for k in range(rng.randint(1, 3)))
        for ch in wrong:
            ty.type_char(ch, count_words=False)
        more = text[at + 1: at + 1 + rng.randint(0, 2)]
        for ch in more:
            ty.type_char(ch, count_words=False)
        ty.wait(rng.uniform(*_NOTICE_MS))
        for _ in range(len(wrong) + len(more)):
            ty.backspace(len(ty.draft) - 1)
        i = at
    ty.type_text(text[i:])


def _gen_mid_edit(ty: _Typist, text: str) -> None:
    """Type the text with one middle word wrong, go back, replace that word, return to the end."""
    rng = ty.rng
    # word spans (start, end) of runs of non-space characters
    spans, start = [], None
    for k, ch in enumerate(text + " "):
        if not ch.isspace() and start is None:
            start = k
        elif ch.isspace() and start is not None:
            spans.append((start, k))
            start = None
    middle = [s for s in spans[1:-1] if s[1] - s[0] >= 2]
    if len(spans) < 3 or not middle:
        raise ValueError("mid_edit: the text needs at least three words with a middle word of two or more letters")
    a, b = rng.choice(middle)
    target = text[a:b]
    others = [text[s:e] for s, e in spans if text[s:e].lower() != target.lower() and e - s >= 2]
    alt = rng.choice(others) if others else (target[::-1] if target[::-1] != target else target + "s")
    # 1. type everything with the wrong word in the middle
    ty.type_text(text[:a] + alt + text[b:])
    # 2. pause, then backspace the wrong word from its end
    ty.wait(rng.uniform(*_EDIT_THINK_MS))
    for k in range(len(alt) - 1, -1, -1):
        ty.backspace(a + k)
    # 3. type the intended word in its place
    for k, ch in enumerate(target):
        ty.type_char(ch, pos=a + k, count_words=False)
    # 4. move the cursor back to the end
    ty.wait(rng.uniform(*_RETURN_MS))


def generate(text: str, variant: str, wpm, seed: int, paste_text: str | None = None) -> list[dict]:
    """A deterministic typing trace that produces ``final_text(text, variant, paste_text)``.

    ``wpm`` is the typing speed in words per minute (5 characters per word),
    ``seed`` seeds a private random.Random.  ``paste_text`` is required for
    ``paste_then_instruct`` and refused for every other variant.
    """
    # -- input checks ------------------------------------------------------
    if not isinstance(text, str) or not text:
        raise ValueError("text: a non-empty string")
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r}: one of {', '.join(VARIANTS)}")
    if isinstance(wpm, bool) or not isinstance(wpm, (int, float)) or not 5 <= wpm <= 300:
        raise ValueError(f"wpm: a number from 5 to 300, not {wpm!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed: an integer, not {seed!r}")
    if variant == "paste_then_instruct":
        if not isinstance(paste_text, str) or not paste_text:
            raise ValueError("paste_then_instruct needs a non-empty paste_text")
    elif paste_text is not None:
        raise ValueError(f"paste_text is only used by paste_then_instruct, not {variant}")

    rng = random.Random(seed)
    ty = _Typist(rng, wpm)

    # -- per-variant scripts ------------------------------------------------
    if variant == "instant":
        ty.paste(text)
        events = ty.enter(gap=False)
    elif variant == "typed":
        ty.type_text(text)
        events = ty.enter()
    elif variant == "paste_then_instruct":
        ty.wait(rng.randint(*_PASTE_AT_MS))
        ty.paste(paste_text)
        ty.wait(rng.uniform(*_AFTER_PASTE_MS))
        ty.type_text(PASTE_SEPARATOR + text)
        events = ty.enter()
    elif variant == "backspace":
        _gen_backspace(ty, text)
        events = ty.enter()
    else:
        _gen_mid_edit(ty, text)
        events = ty.enter()

    # -- self-check: the trace must rebuild the intended message -------------
    want = final_text(text, variant, paste_text)
    got = apply_events(events)
    if got != want:
        raise AssertionError(f"trace rebuilds {got!r}, expected {want!r} (variant {variant})")
    return events


# ===========================================================================
# Applying and debouncing
# ===========================================================================

def _apply(draft: str, ev: dict) -> str:
    """The draft after one event; ValueError for an event that does not fit the draft."""
    op, text, pos = ev.get("op"), ev.get("text"), ev.get("pos")
    if not isinstance(pos, int) or isinstance(pos, bool) or not isinstance(text, str):
        raise ValueError(f"malformed event {ev!r}")
    if op in ("insert", "paste"):
        if not 0 <= pos <= len(draft):
            raise ValueError(f"{op} at {pos} outside a draft of {len(draft)} characters")
        return draft[:pos] + text + draft[pos:]
    if op == "delete":
        if draft[pos:pos + len(text)] != text:
            raise ValueError(f"delete of {text!r} at {pos} does not match the draft")
        return draft[:pos] + draft[pos + len(text):]
    if op == "enter":
        return draft
    raise ValueError(f"unknown op {op!r}")


def _check_events(events) -> None:
    """Events must be a non-empty list, time-sorted, ending in exactly one enter."""
    if not isinstance(events, list) or not events:
        raise ValueError("events: a non-empty list")
    last = None
    for i, ev in enumerate(events):
        if not isinstance(ev, dict):
            raise ValueError(f"event {i} is not an object")
        t = ev.get("t_ms")
        if isinstance(t, bool) or not isinstance(t, (int, float)) or t < 0:
            raise ValueError(f"event {i}: t_ms must be a number >= 0")
        if last is not None and t < last:
            raise ValueError(f"event {i}: t_ms goes backwards ({t} < {last})")
        last = t
    enters = [i for i, ev in enumerate(events) if ev.get("op") == "enter"]
    if enters != [len(events) - 1]:
        raise ValueError("events must end in exactly one enter")


def apply_events(events) -> str:
    """Replay the events on an empty draft and return the text sent at Enter."""
    _check_events(events)
    draft = ""
    for ev in events:
        draft = _apply(draft, ev)
    return draft


def debounce(events, pause_ms: int = 400) -> Iterator[dict]:
    """Yield the fire points of a trace: {"t_ms", "draft", "reason"}.

    A fire happens ``pause_ms`` into every gap between events of at least
    ``pause_ms`` (reason "pause"), and at once after every paste (reason
    "paste"), each carrying the draft at that moment.  The gap before Enter
    counts like any other.  An empty draft never fires.  Both rules apply
    independently, so a paste followed by a long pause fires twice with the
    same draft; consumers that only care about new drafts skip repeats.
    """
    if isinstance(pause_ms, bool) or not isinstance(pause_ms, (int, float)) or pause_ms <= 0:
        raise ValueError(f"pause_ms: a positive number, not {pause_ms!r}")
    _check_events(events)
    draft = ""
    for ev, nxt in zip(events, events[1:] + [None]):
        draft = _apply(draft, ev)
        if ev["op"] == "enter":
            return
        if ev["op"] == "paste" and draft:
            yield {"t_ms": ev["t_ms"], "draft": draft, "reason": "paste"}
        if nxt is not None and nxt["t_ms"] - ev["t_ms"] >= pause_ms and draft:
            yield {"t_ms": ev["t_ms"] + pause_ms, "draft": draft, "reason": "pause"}


# ===========================================================================
# Real-time replay
# ===========================================================================

class RealClock:
    """The wall of real time: perf_counter seconds and an accurate sleep.

    On Windows the timer resolution is raised to 1 ms while the clock is in
    use (``with RealClock() as clock``) so sleeps land within about a
    millisecond; the last fraction of a millisecond is spun.
    """

    def __init__(self):
        self._period = False

    def now(self) -> float:
        return time.perf_counter()

    def sleep_until(self, target: float) -> None:
        while True:
            rem = target - time.perf_counter()
            if rem <= 0:
                return
            if rem > 0.002:
                time.sleep(rem - 0.0015)

    def __enter__(self) -> "RealClock":
        try:
            import ctypes
            if hasattr(ctypes, "WinDLL"):
                ctypes.WinDLL("winmm").timeBeginPeriod(1)
                self._period = True
        except OSError:
            self._period = False
        return self

    def __exit__(self, *exc) -> None:
        if self._period:
            try:
                import ctypes
                ctypes.WinDLL("winmm").timeEndPeriod(1)
            except OSError:
                pass
            self._period = False


def replay(events, on_fire: Callable[[dict, float], None], on_enter: Callable[[str, float], None],
           clock=None, pause_ms: int = 400) -> dict:
    """Play a trace in real time: call ``on_fire(fire, t)`` at each fire point and ``on_enter(text, t)`` at Enter.

    ``clock`` needs ``now()`` (seconds) and ``sleep_until(t)``; RealClock by
    default, a fake one in tests.  The schedule is absolute from the start, so
    a slow callback delays only the events it overlaps, never everything after
    it.  A fire and the Enter at the same instant go fire first.  Returns
    {"t0", "t_enter", "typing_ms", "fires", "max_late_ms"} where times are
    clock seconds and ``max_late_ms`` is the worst lateness of any callback.
    """
    if not callable(on_fire) or not callable(on_enter):
        raise ValueError("on_fire and on_enter must be callables")
    clk = clock if clock is not None else RealClock()
    if not hasattr(clk, "now") or not hasattr(clk, "sleep_until"):
        raise ValueError("clock: needs now() and sleep_until(t)")
    fires = list(debounce(events, pause_ms))
    text = apply_events(events)
    enter_ms = events[-1]["t_ms"]
    t0 = clk.now()
    late = 0.0
    for fire in fires:
        target = t0 + fire["t_ms"] / 1000.0
        clk.sleep_until(target)
        now = clk.now()
        late = max(late, (now - target) * 1000.0)
        on_fire(fire, now)
    target = t0 + enter_ms / 1000.0
    clk.sleep_until(target)
    t_enter = clk.now()
    late = max(late, (t_enter - target) * 1000.0)
    on_enter(text, t_enter)
    return {"t0": t0, "t_enter": t_enter, "typing_ms": enter_ms, "fires": len(fires), "max_late_ms": late}
