"""Toolbox: sandbox rules (escapes, links, deny list, caps, read-only), tool output, schema stability, cache keys."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from specbench import WORK_DIR
from specbench.tools import (DEFAULT_CAPS, SPEC_GREP_LINE_FACTOR, TOOL_NAMES, ToolCache, Toolbox, glob_regex,
                             is_error)


def _write(root: Path, rel: str, data) -> Path:
    """Create ``rel`` under ``root`` with ``data`` (str as UTF-8 with LF kept, or bytes)."""
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
    return p


def _make_link(link: Path, target: Path, is_dir: bool) -> bool:
    """Create a symlink (or, for a directory on Windows, a junction); False when the platform refuses."""
    try:
        os.symlink(target, link, target_is_directory=is_dir)
        return True
    except (OSError, NotImplementedError, AttributeError):
        pass
    if is_dir and os.name == "nt":
        try:
            import _winapi
            _winapi.CreateJunction(str(target), str(link))
            return True
        except (OSError, ImportError, AttributeError):
            return False
    return False


class ToolboxTestBase(unittest.TestCase):
    """A fresh workspace per test with code, prose, secrets, a git folder, a CRLF file, a big file and a binary."""

    def setUp(self):
        (WORK_DIR / "test-tmp").mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="tools-", dir=WORK_DIR / "test-tmp"))
        self.root = self.tmp / "ws"
        self.outside = self.tmp / "outside"
        self.outside.mkdir()
        _write(self.outside, "leak.txt", "outside secret text\n")
        r = self.root
        _write(r, "src/main.py", "import util\n\n\ndef main():\n    return util.answer()\n")
        _write(r, "src/util.py", "def answer():\n    return 42\n\n\ndef other():\n    return 7\n")
        _write(r, "docs/readme.md", "# Readme\n\nThe answer is computed in util.\n")
        _write(r, "notes.txt", "line one\r\nline two\r\nline three\r\n")
        _write(r, ".env", "TOKEN=abc\n")
        _write(r, ".env.local", "TOKEN=def\n")
        _write(r, "keys/server.pem", "-----BEGIN-----\n")
        _write(r, "config/api_secret.txt", "answer secret\n")
        _write(r, "config/Credentials.json", "{}\n")
        _write(r, ".git/config", "[core]\n")
        _write(r, ".ssh/known_hosts", "host\n")
        _write(r, "id_rsa", "private\n")
        _write(r, "data/blob.bin", b"\x00\x01answer\x02")
        _write(r, "big.txt", "".join(f"filler line number {i:05d} with some padding text\n" for i in range(3000)))
        self.tb = Toolbox(self.root)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class SchemaTests(ToolboxTestBase):
    def test_schema_is_byte_stable_and_ordered(self):
        a = json.dumps(self.tb.schema(), ensure_ascii=False)
        b = json.dumps(self.tb.schema(), ensure_ascii=False)
        self.assertEqual(a, b)
        # another Toolbox over the same root and rules gives the same bytes
        self.assertEqual(a, json.dumps(Toolbox(self.root).schema(), ensure_ascii=False))
        self.assertEqual([t["function"]["name"] for t in self.tb.schema()], list(TOOL_NAMES))
        # mutating a returned list cannot change later results
        s = self.tb.schema()
        s[0]["function"]["description"] = "changed"
        s.append({"bogus": True})
        self.assertEqual(json.dumps(self.tb.schema(), ensure_ascii=False), a)
        # every definition has the same key order
        for t in self.tb.schema():
            self.assertEqual(list(t), ["type", "function"])
            self.assertEqual(list(t["function"]), ["name", "description", "parameters"])
            self.assertEqual(list(t["function"]["parameters"]), ["type", "properties", "required"])

    def test_read_only_schema_has_no_write_tools(self):
        ro = Toolbox(self.root, read_only=True)
        self.assertEqual(ro.names(), ["read", "grep", "glob", "ls"])

    def test_constructor_rejects_bad_arguments(self):
        with self.assertRaises(ValueError):
            Toolbox(self.tmp / "missing")
        with self.assertRaises(ValueError):
            Toolbox(self.root, caps={"nope": 1})
        with self.assertRaises(ValueError):
            Toolbox(self.root, caps={"file_bytes": 0})
        with self.assertRaises(ValueError):
            Toolbox(self.root, deny="*.pem")
        with self.assertRaises(ValueError):
            Toolbox(self.root, read_only="yes")


class ReadToolTests(ToolboxTestBase):
    def test_numbered_lines_and_ranges(self):
        out = self.tb.call("read", {"path": "src/util.py"})
        self.assertEqual(out.splitlines()[0], "     1\tdef answer():")
        self.assertEqual(len(out.splitlines()), 6)
        out = self.tb.call("read", {"path": "src/util.py", "offset": 5, "limit": 1})
        self.assertTrue(out.startswith("     5\tdef other():"), out)
        self.assertIn("continue with offset=6", out)
        self.assertIn("past the end", self.tb.call("read", {"path": "src/util.py", "offset": 99}))

    def test_crlf_lines_are_shown_without_carriage_returns(self):
        out = self.tb.call("read", {"path": "notes.txt"})
        self.assertNotIn("\r", out)
        self.assertEqual(out.splitlines()[1], "     2\tline two")

    def test_json_string_arguments_and_bad_arguments(self):
        self.assertEqual(self.tb.call("read", '{"path": "src/util.py"}'), self.tb.call("read", {"path": "src/util.py"}))
        self.assertTrue(is_error(self.tb.call("read", "{not json")))
        self.assertTrue(is_error(self.tb.call("read", {"path": "src/util.py", "bogus": 1})))
        self.assertTrue(is_error(self.tb.call("read", {"path": "src/util.py", "offset": "abc"})))
        self.assertTrue(is_error(self.tb.call("read", {})))
        self.assertTrue(is_error(self.tb.call("read", ["src/util.py"])))
        self.assertTrue(is_error(self.tb.call("read", {"path": "src"})))
        self.assertTrue(is_error(self.tb.call("read", {"path": "missing.txt"})))
        self.assertTrue(is_error(self.tb.call("read", {"path": "data/blob.bin"})))

    def test_call_never_raises(self):
        for name, args in ((None, None), (5, {}), ("rm", {"path": "x"}), ("grep", {"pattern": "("}),
                           ("glob", {"pattern": ""}), ("ls", {"path": "\x00"}), ("edit", None),
                           ("write", {"path": ".", "content": "x"}), ("read", {"path": 3})):
            out = self.tb.call(name, args)
            self.assertIsInstance(out, str)
            self.assertTrue(is_error(out), (name, args, out))


class EscapeAndDenyTests(ToolboxTestBase):
    def test_paths_that_climb_out_are_refused(self):
        for p in ("../outside/leak.txt", "..\\outside\\leak.txt", "src/../../outside/leak.txt",
                  str(self.outside / "leak.txt"), "/etc/passwd"):
            out = self.tb.call("read", {"path": p})
            self.assertTrue(is_error(out), (p, out))
            self.assertIn("outside the workspace", out)
        self.assertTrue(is_error(self.tb.call("ls", {"path": ".."})))
        self.assertTrue(is_error(self.tb.call("grep", {"pattern": "secret", "path": ".."})))
        self.assertTrue(is_error(self.tb.call("glob", {"pattern": "../*"})))
        self.assertTrue(is_error(self.tb.call("write", {"path": "../outside/new.txt", "content": "x"})))
        self.assertFalse((self.outside / "new.txt").exists())

    def test_absolute_path_inside_the_root_is_accepted(self):
        out = self.tb.call("read", {"path": str(self.root / "src" / "util.py")})
        self.assertFalse(is_error(out), out)
        self.assertEqual(out, self.tb.call("read", {"path": "./src//util.py"}))

    def test_deny_list(self):
        for p in (".env", ".env.local", ".ENV", "keys/server.pem", "config/api_secret.txt",
                  "config/Credentials.json", ".git/config", ".ssh/known_hosts", "id_rsa", "src/../.env"):
            out = self.tb.call("read", {"path": p})
            self.assertTrue(is_error(out), (p, out))
            self.assertIn("denied", out)
        self.assertIn("denied", self.tb.call("ls", {"path": ".git"}))
        self.assertIn("denied", self.tb.call("write", {"path": ".env", "content": "x"}))
        self.assertIn("denied", self.tb.call("edit", {"path": ".env", "old_string": "abc", "new_string": "x"}))
        self.assertEqual((self.root / ".env").read_text(encoding="utf-8"), "TOKEN=abc\n")

    def test_denied_entries_are_hidden_from_listings(self):
        listing = self.tb.call("ls", {})
        for hidden in (".env", ".git", ".ssh", "id_rsa"):
            self.assertNotIn(hidden, listing)
        self.assertIn("src/", listing)
        self.assertIn("notes.txt  (", listing)
        everything = self.tb.call("glob", {"pattern": "**"}).splitlines()
        self.assertEqual(everything, sorted(everything))
        for path in everything:
            self.assertFalse(path.startswith((".env", ".git", ".ssh", "keys/server.pem", "id_rsa")), path)
            self.assertNotIn("secret", path.lower())
            self.assertNotIn("credential", path.lower())
        hits = self.tb.call("grep", {"pattern": "(?i)answer"})
        self.assertNotIn("api_secret", hits)
        self.assertNotIn("blob.bin", hits)                 # binaries are skipped
        self.assertIn("src/util.py:1:def answer():", hits)

    def test_symlinked_file_pointing_outside(self):
        link = self.root / "link_out.txt"
        if not _make_link(link, self.outside / "leak.txt", is_dir=False):
            self.skipTest("this platform does not allow creating a file symlink here")
        out = self.tb.call("read", {"path": "link_out.txt"})
        self.assertTrue(is_error(out), out)
        self.assertIn("outside the workspace", out)
        self.assertNotIn("link_out", self.tb.call("ls", {}))
        self.assertNotIn("link_out", self.tb.call("glob", {"pattern": "**"}))
        self.assertEqual(self.tb.call("grep", {"pattern": "outside secret"}), "No matches.")
        self.assertTrue(is_error(self.tb.call("write", {"path": "link_out.txt", "content": "x"})))
        self.assertEqual((self.outside / "leak.txt").read_text(encoding="utf-8"), "outside secret text\n")

    def test_symlinked_file_pointing_at_a_denied_file(self):
        link = self.root / "innocent.txt"
        if not _make_link(link, self.root / ".env", is_dir=False):
            self.skipTest("this platform does not allow creating a file symlink here")
        out = self.tb.call("read", {"path": "innocent.txt"})
        self.assertIn("denied", out)

    def test_linked_directory_pointing_outside(self):
        link = self.root / "ext"
        if not _make_link(link, self.outside, is_dir=True):
            self.skipTest("this platform allows neither a directory symlink nor a junction here")
        self.assertTrue(is_error(self.tb.call("read", {"path": "ext/leak.txt"})))
        self.assertTrue(is_error(self.tb.call("ls", {"path": "ext"})))
        self.assertNotIn("ext", self.tb.call("ls", {}).split())
        self.assertNotIn("leak", self.tb.call("glob", {"pattern": "**"}))
        self.assertEqual(self.tb.call("grep", {"pattern": "outside secret"}), "No matches.")
        self.assertTrue(is_error(self.tb.call("write", {"path": "ext/new.txt", "content": "x"})))
        self.assertFalse((self.outside / "new.txt").exists())


class CapsTests(ToolboxTestBase):
    def test_read_is_cut_at_the_file_cap_and_pages_on(self):
        out = self.tb.call("read", {"path": "big.txt"})
        self.assertLessEqual(len(out.encode("utf-8")), DEFAULT_CAPS["file_bytes"] + 200)
        self.assertIn("per-call cap", out)
        last = int(out.splitlines()[-2].split("\t")[0])
        more = self.tb.call("read", {"path": "big.txt", "offset": last + 1, "limit": 3})
        self.assertTrue(more.startswith(f"{last + 1:>6}\t"), more)

    def test_turn_budget(self):
        tb = Toolbox(self.root, caps={"turn_bytes": 200})
        first = tb.call("read", {"path": "src/util.py"})
        self.assertFalse(is_error(first))
        self.assertEqual(tb.turn_bytes, len(first.encode("utf-8")))
        second = tb.call("read", {"path": "big.txt", "limit": 10})
        self.assertIn("per-turn read budget", second)
        # refusals cost nothing, and a new turn starts with a full budget
        self.assertEqual(tb.turn_bytes, len(first.encode("utf-8")))
        tb.begin_turn()
        self.assertEqual(tb.turn_bytes, 0)
        self.assertFalse(is_error(tb.call("read", {"path": "big.txt", "limit": 2})))

    def test_result_caps(self):
        tb = Toolbox(self.root, caps={"grep_matches": 5, "glob_results": 2, "ls_entries": 2})
        hits = tb.call("grep", {"pattern": "filler", "path": "big.txt"}).splitlines()
        self.assertEqual(len(hits), 6)
        self.assertIn("5-match cap", hits[-1])
        self.assertEqual(hits[0], "big.txt:1:filler line number 00000 with some padding text")
        self.assertIn("more not shown", tb.call("glob", {"pattern": "**"}))
        self.assertIn("more entries not shown", tb.call("ls", {}))

    def test_write_cap(self):
        tb = Toolbox(self.root, caps={"file_bytes": 100})
        out = tb.call("write", {"path": "new.txt", "content": "x" * 101})
        self.assertIn("write cap", out)
        self.assertFalse((self.root / "new.txt").exists())


class WriteToolTests(ToolboxTestBase):
    def test_read_only_refuses_edit_and_write(self):
        ro = Toolbox(self.root, read_only=True)
        before = (self.root / "src/util.py").read_bytes()
        self.assertIn("read-only", ro.call("edit", {"path": "src/util.py", "old_string": "42", "new_string": "43"}))
        self.assertIn("read-only", ro.call("write", {"path": "src/util.py", "content": ""}))
        self.assertIn("read-only", ro.call("write", {"path": "fresh.txt", "content": "x"}))
        self.assertEqual((self.root / "src/util.py").read_bytes(), before)
        self.assertFalse((self.root / "fresh.txt").exists())
        self.assertFalse(is_error(ro.call("read", {"path": "src/util.py"})))

    def test_edit(self):
        out = self.tb.call("edit", {"path": "src/util.py", "old_string": "return 42", "new_string": "return 43"})
        self.assertFalse(is_error(out), out)
        self.assertIn("line 2", out)
        self.assertIn("return 43", (self.root / "src/util.py").read_text(encoding="utf-8"))
        self.assertIn("not found", self.tb.call("edit", {"path": "src/util.py", "old_string": "return 42",
                                                         "new_string": "x"}))
        self.assertIn("occurs 2 times", self.tb.call("edit", {"path": "src/util.py", "old_string": "def ",
                                                              "new_string": "async def "}))
        self.assertIn("identical", self.tb.call("edit", {"path": "src/util.py", "old_string": "a",
                                                         "new_string": "a"}))
        self.assertIn("no such file", self.tb.call("edit", {"path": "nope.py", "old_string": "a",
                                                            "new_string": "b"}))

    def test_edit_keeps_crlf(self):
        out = self.tb.call("edit", {"path": "notes.txt", "old_string": "line two\nline three",
                                    "new_string": "line 2\nline 3"})
        self.assertFalse(is_error(out), out)
        self.assertEqual((self.root / "notes.txt").read_bytes(), b"line one\r\nline 2\r\nline 3\r\n")

    def test_write(self):
        self.assertTrue(self.tb.call("write", {"path": "plans/q1/plan.md", "content": "# Plan\n"}).startswith("Created"))
        self.assertEqual((self.root / "plans/q1/plan.md").read_bytes(), b"# Plan\n")
        self.assertTrue(self.tb.call("write", {"path": "plans/q1/plan.md", "content": "# Plan v2\n"})
                        .startswith("Overwrote"))
        self.assertIn("is a directory", self.tb.call("write", {"path": "src", "content": "x"}))


class GlobAndGrepTests(ToolboxTestBase):
    def test_glob_syntax(self):
        self.assertEqual(self.tb.call("glob", {"pattern": "**/*.py"}), "src/main.py\nsrc/util.py")
        self.assertEqual(self.tb.call("glob", {"pattern": "*.txt"}), "big.txt\nnotes.txt")
        self.assertEqual(self.tb.call("glob", {"pattern": "**/*.{md,py}"}), "docs/readme.md\nsrc/main.py\nsrc/util.py")
        self.assertEqual(self.tb.call("glob", {"pattern": "nothing/*"}), "No files match.")
        self.assertIsNotNone(glob_regex("src/[!m]*.py").match("src/util.py"))
        self.assertIsNone(glob_regex("src/[!m]*.py").match("src/main.py"))

    def test_grep_scope_and_glob_filter(self):
        self.assertEqual(self.tb.call("grep", {"pattern": r"return \d+", "path": "src"}),
                         "src/util.py:2:    return 42\nsrc/util.py:6:    return 7")
        self.assertEqual(self.tb.call("grep", {"pattern": "util", "glob": "*.md"}),
                         "docs/readme.md:3:The answer is computed in util.")
        self.assertIn("invalid regular expression", self.tb.call("grep", {"pattern": "(unclosed"}))
        self.assertIn("no such file", self.tb.call("grep", {"pattern": "x", "path": "nowhere"}))


class SpeculativeGrepTests(ToolboxTestBase):
    def test_speculative_grep_refuses_over_long_lines_and_nothing_else(self):
        # A minified file: one line far past grep_line_chars x SPEC_GREP_LINE_FACTOR.
        long_line = "var a=1;" * (DEFAULT_CAPS["grep_line_chars"] * SPEC_GREP_LINE_FACTOR // 8 + 10)
        _write(self.root, "web/app.min.js", long_line + "\n")
        spec = Toolbox(self.root, read_only=True, speculative=True)
        refused = spec.call("grep", {"pattern": "var", "path": "web"})
        self.assertTrue(is_error(refused))
        self.assertIn("web/app.min.js:1", refused)
        # The agent's own toolbox still searches the file (its result is clipped as usual).
        self.assertFalse(is_error(self.tb.call("grep", {"pattern": "var", "path": "web"})))
        # Files with ordinary lines give the speculative toolbox exactly the normal result.
        args = {"pattern": r"return \d+", "path": "src"}
        self.assertEqual(spec.call("grep", args), self.tb.call("grep", args))
        # The flag does not change what a call means: cache keys are shared with the agent's toolbox.
        self.assertEqual(spec.key("grep", args), Toolbox(self.root, read_only=True).key("grep", args))

    def test_speculative_flag_is_validated(self):
        with self.assertRaises(ValueError):
            Toolbox(self.root, speculative="yes")


class CacheKeyTests(ToolboxTestBase):
    def test_keys_are_stable_and_normalised(self):
        k = self.tb.key("read", {"path": "src/util.py"})
        self.assertEqual(k, self.tb.key("read", {"path": "src/util.py"}))
        self.assertEqual(k, self.tb.key("read", '{"path": "./src//util.py"}'))
        self.assertEqual(k, self.tb.key("read", {"path": "src/util.py", "offset": 1, "limit": 2000}))
        self.assertNotEqual(k, self.tb.key("read", {"path": "src/util.py", "offset": 2}))
        self.assertNotEqual(k, self.tb.key("grep", {"pattern": "src/util.py"}))
        self.assertTrue(k.startswith("read:"))
        # the same call on another Toolbox with the same rules shares the key (read-only or not)
        self.assertEqual(k, Toolbox(self.root, read_only=True).key("read", {"path": "src/util.py"}))
        # different caps change what a call returns, so they change the key
        self.assertNotEqual(k, Toolbox(self.root, caps={"file_bytes": 1024}).key("read", {"path": "src/util.py"}))
        # bad calls still get a key, and key() never raises
        for name, args in (("read", "{bad"), (None, None), ("read", {"path": "../x"}), ("ls", 5)):
            self.assertIsInstance(self.tb.key(name, args), str)

    def test_read_key_changes_when_the_file_changes(self):
        before = self.tb.key("read", {"path": "src/util.py"})
        other = self.tb.key("read", {"path": "src/main.py"})
        self.tb.call("edit", {"path": "src/util.py", "old_string": "return 42", "new_string": "return 43"})
        self.assertNotEqual(before, self.tb.key("read", {"path": "src/util.py"}))
        self.assertEqual(other, self.tb.key("read", {"path": "src/main.py"}))

    def test_scope_keys_change_when_the_scope_changes(self):
        grep_src = self.tb.key("grep", {"pattern": "answer", "path": "src"})
        grep_docs = self.tb.key("grep", {"pattern": "answer", "path": "docs"})
        glob_all = self.tb.key("glob", {"pattern": "**/*.py"})
        ls_src = self.tb.key("ls", {"path": "src"})
        ls_root = self.tb.key("ls", {})
        self.tb.call("edit", {"path": "src/util.py", "old_string": "return 42", "new_string": "return 4200"})
        self.assertNotEqual(grep_src, self.tb.key("grep", {"pattern": "answer", "path": "src"}))
        self.assertEqual(grep_docs, self.tb.key("grep", {"pattern": "answer", "path": "docs"}))
        self.assertNotEqual(glob_all, self.tb.key("glob", {"pattern": "**/*.py"}))
        self.assertNotEqual(ls_src, self.tb.key("ls", {"path": "src"}))
        # a new file shows up in the listings of its scope
        glob_now = self.tb.key("glob", {"pattern": "**/*.py"})
        self.tb.call("write", {"path": "docs/extra.md", "content": "more\n"})
        self.assertNotEqual(glob_now, self.tb.key("glob", {"pattern": "**/*.py"}))
        self.assertEqual(ls_root, self.tb.key("ls", {}))       # the root's own entries did not change

    def test_tool_cache(self):
        cache = ToolCache()
        k = self.tb.key("read", {"path": "src/util.py"})
        self.assertIsNone(cache.get(k))
        cache.put(k, self.tb.call("read", {"path": "src/util.py"}), 1.5)
        self.assertEqual(cache.get(k)["ms"], 1.5)
        cache.get(k)["result"] = "tampered"                    # get returns a copy
        self.assertTrue(cache.get(k)["result"].startswith("     1\t"))
        self.assertEqual(len(cache), 1)
        with self.assertRaises(ValueError):
            cache.put("", "x", 1.0)
        cache.clear()
        self.assertEqual(cache.keys(), [])


class ContextPointerTests(ToolboxTestBase):
    """Toolbox.context_pointer: a whole-file read of an unchanged file already in a context block."""

    def loaded(self, rel: str) -> dict:
        return {rel: hashlib.sha256((self.root / rel).read_bytes()).hexdigest()}

    def test_whole_file_read_of_a_loaded_file_is_a_pointer(self):
        tb = Toolbox(self.root)
        loaded = self.loaded("src/util.py")
        sha = loaded["src/util.py"]
        expected = (f"src/util.py is already loaded in <workspace_context> above (sha256 {sha[:12]}, unchanged). "
                    f"Use that copy.")
        self.assertEqual(tb.context_pointer({"path": "src/util.py"}, loaded), expected)
        self.assertEqual(tb.context_pointer(json.dumps({"path": "src/util.py"}), loaded), expected)
        self.assertEqual(tb.context_pointer({"path": "./src/../src/util.py"}, loaded), expected)   # same file

    def test_partial_changed_unknown_and_refused_reads_get_none(self):
        tb = Toolbox(self.root)
        loaded = self.loaded("src/util.py")
        self.assertIsNone(tb.context_pointer({"path": "src/util.py", "offset": 1}, loaded))
        self.assertIsNone(tb.context_pointer({"path": "src/util.py", "limit": 2}, loaded))
        self.assertIsNone(tb.context_pointer({"path": "src/main.py"}, loaded))
        self.assertIsNone(tb.context_pointer({"path": ".env"}, {".env": "0" * 64}))
        self.assertIsNone(tb.context_pointer({"path": "../outside/leak.txt"}, loaded))
        self.assertIsNone(tb.context_pointer({"path": "src/util.py"}, {}))
        self.assertIsNone(tb.context_pointer({"path": "src/util.py"}, "not a dict"))
        self.assertIsNone(tb.context_pointer("{oops", loaded))
        self.assertIsNone(tb.context_pointer(None, loaded))
        # Changed on disk: the block's copy is stale, so the real read must run.
        _write(self.root, "src/util.py", "def answer():\n    return 43\n")
        self.assertIsNone(tb.context_pointer({"path": "src/util.py"}, loaded))


if __name__ == "__main__":
    unittest.main()
