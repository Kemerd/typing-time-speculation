"""Workloads: strict validation, reproducible git materialisation, sandboxes, check evaluation, the CLI."""
from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

from specbench import WORK_DIR, workloads

NOW = "2026-12-01T00:00:00+00:00"


def turn(user: str, typing: str = "typed", paste_file=None, checks=None, expect=None) -> dict:
    """One valid turn with sensible defaults."""
    return {"user": user, "typing": typing, "wpm": 85, "paste_file": paste_file, "max_tokens": 400,
            "expect_files": expect if expect is not None else ["src/main.cpp"],
            "checks": checks if checks is not None else [{"type": "answer_contains_all", "values": ["compute"]}]}


def build_workspace(base: Path, ws_id: str = "cpp") -> Path:
    """Write a complete, contract-valid workspace under ``base/ws_id`` and return its folder."""
    root = base / ws_id
    files = {
        "tree/src/main.cpp": "#include \"util.hpp\"\nint main() { return compute(2); }\n",
        "tree/src/util.hpp": "int compute(int x);\n",
        "tree/src/util.cpp": "int compute(int x) { return x * 21; }\n",
        "tree/README.md": "# Demo\n\nComputes the answer.\n",
        "tree/docs/notes.md": "Notes: compute must stay pure.\n",
        "pre/src/util.cpp": "int compute(int x) { return x; }\n",
        "pre/README.md": "# Demo\n",
        "pre/docs/notes.md": "Notes.\n",
    }
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text.encode("utf-8"))
    (root / "workspace.json").write_text(json.dumps({
        "id": ws_id, "category": "systems code", "title": "Demo", "summary": "A tiny C++ program.",
        "languages": ["C++"]}), encoding="utf-8")
    # Eight commits: five early ones, then three within a day of "now" that change existing files.
    commits = [
        {"message": "build: add the util header", "date": "2026-11-20T09:00:00+00:00", "files": ["src/util.hpp"]},
        {"message": "docs: start notes", "date": "2026-11-20T10:00:00+00:00", "from_pre": ["docs/notes.md"]},
        {"message": "util: first compute", "date": "2026-11-21T09:00:00+00:00", "from_pre": ["src/util.cpp"]},
        {"message": "app: main entry point", "date": "2026-11-22T09:00:00+00:00", "files": ["src/main.cpp"]},
        {"message": "docs: readme stub", "date": "2026-11-23T09:00:00+00:00", "from_pre": ["README.md"]},
        {"message": "util: real compute", "date": "2026-11-30T03:00:00+00:00", "files": ["src/util.cpp"]},
        {"message": "docs: full readme", "date": "2026-11-30T12:00:00+00:00", "files": ["README.md"]},
        {"message": "docs: full notes", "date": "2026-11-30T20:00:00+00:00", "files": ["docs/notes.md"]},
    ]
    (root / "history.json").write_text(json.dumps({
        "now": NOW, "author": {"name": "Fixture Author", "email": "fixture@example.invalid"},
        "commits": commits}), encoding="utf-8")
    sessions = [
        {"id": f"{ws_id}-qa-1", "core": True, "kind": "qa", "turns": [
            turn("What does compute return for 2?"), turn("And where is it defined?", typing="backspace")]},
        {"id": f"{ws_id}-edit-1", "core": True, "kind": "edit", "turns": [
            turn("Make compute return x times 42 instead.", typing="mid_edit",
                 checks=[{"type": "file_contains", "path": "src/util.cpp", "values": ["x * 42"]}]),
            turn("Explain this file.", typing="paste_then_instruct", paste_file="src/util.cpp")]},
        {"id": f"{ws_id}-write-1", "core": False, "kind": "write", "turns": [
            turn("Write a two-line summary of the project.", typing="instant",
                 checks=[{"type": "answer_regex", "pattern": r"comput\w+"}])]},
        {"id": f"{ws_id}-qa-2", "core": False, "kind": "qa", "turns": [
            turn("Is compute pure?", checks=[{"type": "answer_contains_any", "values": ["yes", "pure"]},
                                             {"type": "file_exists", "path": "docs/notes.md"},
                                             {"type": "file_not_contains", "path": "README.md", "values": ["TODO"]}])]},
    ]
    (root / "sessions.json").write_text(json.dumps({"sessions": sessions}), encoding="utf-8")
    return root


class Base(unittest.TestCase):
    def setUp(self):
        (WORK_DIR / "test-tmp").mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="workloads-", dir=WORK_DIR / "test-tmp"))
        self.fixtures = self.tmp / "fixtures"
        self.root = build_workspace(self.fixtures)

    def tearDown(self):
        workloads.remove_tree(self.tmp)

    def edit_json(self, name: str, fn) -> None:
        p = self.root / name
        data = json.loads(p.read_text(encoding="utf-8"))
        fn(data)
        p.write_text(json.dumps(data), encoding="utf-8")

    def assertProblem(self, fragment: str) -> None:
        with self.assertRaises(workloads.WorkloadError) as cm:
            workloads.load(self.root)
        self.assertTrue(any(fragment in p for p in cm.exception.problems),
                        f"{fragment!r} not in {cm.exception.problems}")


class ValidationTests(Base):
    def test_valid_workspace_loads(self):
        ws = workloads.load(self.root)
        self.assertEqual(ws.id, "cpp")
        self.assertEqual(len(ws.sessions), 4)
        self.assertEqual([s["id"] for s in ws.core_sessions()], ["cpp-qa-1", "cpp-edit-1"])
        self.assertEqual(ws.session("cpp-qa-2")["kind"], "qa")
        # loading by id from a fixtures folder works too
        self.assertEqual(workloads.load("cpp", fixtures=self.fixtures).root, ws.root)

    def test_too_few_commits(self):
        self.edit_json("history.json", lambda h: h["commits"].pop(0))
        self.assertProblem("at least 8")

    def test_recent_commits_rules(self):
        def old(h):
            h["commits"][-1]["date"] = "2026-11-29T00:00:00+00:00"
        self.edit_json("history.json", old)
        self.assertProblem("within 24 hours before now")

    def test_recent_commit_must_change_existing_file(self):
        (self.root / "tree" / "src" / "extra.cpp").write_text("// new\n", encoding="utf-8")

        def add_beside(h):
            h["commits"][-1]["files"].append("src/extra.cpp")      # a new file next to an edit: fine
        self.edit_json("history.json", add_beside)
        workloads.load(self.root)

        def only_new(h):
            h["commits"][-1]["files"] = ["src/extra.cpp"]
            h["commits"][-2]["files"].append("docs/notes.md")       # notes still reach their final version
        self.edit_json("history.json", only_new)
        self.assertProblem("must change existing files (it only adds new ones)")

    def test_regex_check_forms(self):
        def forms(s):
            checks = s["sessions"][2]["turns"][0]["checks"]
            checks.append({"type": "answer_regex", "values": ["a+", "b"]})
            checks.append({"type": "answer_regex", "pattern": "c", "values": ["c"]})
        self.edit_json("sessions.json", forms)
        workloads.load(self.root)

        def clash(s):
            s["sessions"][2]["turns"][0]["checks"].append({"type": "answer_regex", "pattern": "c", "values": ["d"]})
        self.edit_json("sessions.json", clash)
        self.assertProblem("pattern and values disagree")

    def test_final_state_must_equal_tree(self):
        def drop(h):
            h["commits"][-1]["files"] = []
            h["commits"][-1]["from_pre"] = ["docs/notes.md"]
        self.edit_json("history.json", drop)
        self.assertProblem("last commit is a pre/ version")

    def test_unused_pre_and_unknown_paths(self):
        (self.root / "pre" / "orphan.txt").write_text("x\n", encoding="utf-8")
        self.assertProblem("pre/: files no commit uses: orphan.txt")

    def test_session_shape(self):
        self.edit_json("sessions.json", lambda s: s["sessions"].pop())
        self.assertProblem("1 non-core sessions")

    def test_an_extra_workspace_may_hold_more_sessions(self):
        # the shipped one: the cpp library with a handbook, more than two sessions past the core pair
        ws = workloads.load("mixed")
        self.assertEqual(ws.id, "mixed")
        self.assertIn(ws.id, workloads.EXTRA_WORKSPACE_IDS)
        self.assertNotIn(ws.id, workloads.WORKSPACE_IDS)
        self.assertEqual(len(ws.core_sessions()), 2)
        self.assertGreater(len(ws.sessions) - len(ws.core_sessions()), 2)
        # one of the seven is still held to exactly two
        def add(s):
            more = json.loads(json.dumps(s["sessions"][-1]))
            more["id"] = "cpp-qa-3"
            s["sessions"].append(more)
        self.edit_json("sessions.json", add)
        self.assertProblem("3 non-core sessions")

    def test_turn_rules(self):
        def bad(s):
            t = s["sessions"][0]["turns"][0]
            t["user"] = "x" * 161
            t["wpm"] = 0
            s["sessions"][1]["turns"][1]["paste_file"] = "nope.cpp"
            s["sessions"][2]["turns"][0]["checks"].append({"type": "answer_smells", "values": ["x"]})
            s["sessions"][3]["turns"][0]["checks"].append({"type": "file_contains", "path": "../etc/passwd",
                                                           "values": ["root"]})
            s["sessions"][3]["turns"][0]["expect_files"] = ["missing.md"]
        self.edit_json("sessions.json", bad)
        for frag in ("at most 160", "wpm", "nope.cpp is not a file", "unknown check type 'answer_smells'",
                     "'..' components", "missing.md is not a file"):
            self.assertProblem(frag)

    def test_untypeable_turn(self):
        def bad(s):
            s["sessions"][1]["turns"][0]["user"] = "Fix it"           # mid_edit needs three words
        self.edit_json("sessions.json", bad)
        self.assertProblem("no typing trace can be made")

    def test_bad_json_is_located(self):
        (self.root / "workspace.json").write_text("{\n  \"id\": \"cpp\",,\n}", encoding="utf-8")
        self.assertProblem("workspace.json: invalid JSON at line 2")


class GitTests(Base):
    def test_materialise_is_reproducible(self):
        ws = workloads.load(self.root)
        a = workloads.materialise(ws, self.tmp / "a")
        b = workloads.materialise(ws, self.tmp / "b")
        self.assertEqual(a["head"], b["head"])
        self.assertEqual(a["commits"], len(ws.history["commits"]))
        log = subprocess.run(["git", "log", "--format=%an|%ae|%at|%ct|%s", "-1"], cwd=a["path"],
                             capture_output=True, text=True, check=True).stdout.strip()
        stamp = int(datetime(2026, 11, 30, 20, 0, tzinfo=timezone.utc).timestamp())
        self.assertEqual(log, f"Fixture Author|fixture@example.invalid|{stamp}|{stamp}|docs: full notes")
        with self.assertRaises(workloads.WorkloadError):
            workloads.materialise(ws, self.tmp / "a")       # not empty

    def test_sandbox_is_fresh_per_session(self):
        ws = workloads.load(self.root)
        cache = self.tmp / "cache" / "cpp"
        s1 = workloads.sandbox(ws, self.tmp / "s1", materialised=cache)
        (s1 / "src" / "util.cpp").write_text("broken\n", encoding="utf-8")
        s2 = workloads.sandbox(ws, self.tmp / "s2", materialised=cache)
        self.assertEqual((s2 / "src" / "util.cpp").read_text(encoding="utf-8"),
                         (self.root / "tree" / "src" / "util.cpp").read_text(encoding="utf-8"))
        self.assertTrue((s2 / ".git").is_dir())
        # a changed fixture makes the cache stale and it is rebuilt
        head1 = json.loads((self.tmp / "cache" / "cpp.json").read_text(encoding="utf-8"))["head"]
        self.edit_json("history.json", lambda h: h["commits"][-1].update(message="docs: complete notes"))
        ws = workloads.load(self.root)
        workloads.sandbox(ws, self.tmp / "s3", materialised=cache)
        head2 = json.loads((self.tmp / "cache" / "cpp.json").read_text(encoding="utf-8"))["head"]
        self.assertNotEqual(head1, head2)
        # a tampered cache is caught before a session sees it
        (cache / "README.md").write_text("tampered\n", encoding="utf-8")
        with self.assertRaises(workloads.WorkloadError):
            workloads.sandbox(ws, self.tmp / "s4", materialised=cache)


class CheckTests(Base):
    def test_every_check_type(self):
        sandbox = self.root / "tree"
        t = {"checks": [
            {"type": "answer_contains_all", "values": ["COMPUTE", "42"]},
            {"type": "answer_contains_any", "values": ["nope", "pure"]},
            {"type": "answer_regex", "pattern": r"^returns \d+$"},
            {"type": "answer_regex", "values": [r"x\s*\*", r"compute"]},
            {"type": "file_contains", "path": "src/util.cpp", "values": ["X * 21"]},
            {"type": "file_not_contains", "path": "src/util.cpp", "values": ["x * 42"]},
            {"type": "file_not_contains", "path": "src/gone.cpp", "values": ["x"]},
            {"type": "file_exists", "path": "docs/notes.md"},
        ]}
        answer = "Compute is pure.\nReturns 42\nIt is x * 21."
        self.assertEqual(workloads.evaluate_checks(t, answer, sandbox), {"passed": 8, "total": 8, "failed": []})

    def test_failures_are_described(self):
        sandbox = self.root / "tree"
        t = {"checks": [
            {"type": "answer_contains_all", "values": ["compute", "linker"]},
            {"type": "answer_contains_any", "values": ["a1", "b2"]},
            {"type": "answer_regex", "pattern": r"\d{5}"},
            {"type": "file_contains", "path": "src/missing.cpp", "values": ["x"]},
            {"type": "file_not_contains", "path": "src/util.cpp", "values": ["return"]},
            {"type": "file_exists", "path": "nothing.txt"},
            {"type": "file_exists", "path": "../outside.txt"},
            {"type": "mystery"},
        ]}
        out = workloads.evaluate_checks(t, "compute only", sandbox)
        self.assertEqual((out["passed"], out["total"]), (0, 8))
        self.assertIn("linker", out["failed"][0])
        self.assertIn("still contains", out["failed"][4])
        self.assertIn("not inside the sandbox", out["failed"][6])
        with self.assertRaises(workloads.WorkloadError):
            workloads.evaluate_checks({"no": "checks"}, "", sandbox)


class CliTests(Base):
    def test_validate_cli(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = workloads.main(["validate", "cpp", "--fixtures", str(self.fixtures)])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertIn("ok   cpp", buf.getvalue())
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = workloads.main(["validate", "--all", "--fixtures", str(self.fixtures)])
        self.assertEqual(rc, 1)
        self.assertIn("FAIL rust: folder missing", buf.getvalue())
        self.assertTrue(all(ord(c) < 128 for c in buf.getvalue()))

    def test_validate_cli_materialise(self):
        # --materialise replays the workspace twice and prints the shared head
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = workloads.main(["validate", "cpp", "--fixtures", str(self.fixtures), "--materialise"])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertRegex(buf.getvalue(), r"ok   cpp: .*head [0-9a-f]{12} twice")

    def test_shipped_core_sessions_cover_every_variant(self):
        # the matrices run core sessions only; the S1 verdict needs every typing variant, instant included
        shipped = [workloads.load(w) for w in workloads.WORKSPACE_IDS]
        self.assertEqual(workloads.core_variant_gaps(shipped), [])
        only_cpp = [workloads.load("cpp")]
        self.assertIn("mid_edit", workloads.core_variant_gaps(only_cpp))


if __name__ == "__main__":
    unittest.main()
