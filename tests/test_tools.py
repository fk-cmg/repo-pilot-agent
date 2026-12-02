from pathlib import Path
import tempfile
import unittest

from repopilot.tools import RepoInspector, ToolError


class RepoInspectorTests(unittest.TestCase):
    def test_workspace_signature_changes_with_repository_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "app.py"
            source.write_text("value = 1\n", encoding="utf-8")
            inspector = RepoInspector(root)
            before = inspector.workspace_signature()

            source.write_text("value = 200\n", encoding="utf-8")
            after = inspector.workspace_signature()

            self.assertNotEqual(before, after)

            (root / ".repopilot").mkdir()
            (root / ".repopilot" / "runs.sqlite3").write_bytes(b"history")
            self.assertEqual(after, inspector.workspace_signature())

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "src").mkdir()
        (self.root / "tests").mkdir()
        (self.root / "src" / "app.py").write_text(
            "global_session_id = 'shared'\nstate = {}\n", encoding="utf-8"
        )
        (self.root / "tests" / "test_app.py").write_text(
            "import unittest\n\n"
            "class StateTests(unittest.TestCase):\n"
            "    def test_state(self):\n"
            "        self.assertTrue(True)\n",
            encoding="utf-8",
        )
        self.inspector = RepoInspector(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_search_returns_relative_path_and_line(self):
        result = self.inspector.search_code("global_session_id")
        self.assertEqual(result["matches"][0]["path"], "src/app.py")
        self.assertEqual(result["matches"][0]["line"], 1)

    def test_search_can_return_bounded_numbered_context(self):
        result = self.inspector.search_code("state =", context_lines=1)

        match = result["matches"][0]
        self.assertEqual(result["context_lines"], 1)
        self.assertEqual(match["context_start_line"], 1)
        self.assertEqual(match["context_end_line"], 2)
        self.assertIn("1: global_session_id", match["context"])
        self.assertIn("2: state = {}", match["context"])

    def test_search_is_case_sensitive_like_source_identifiers(self):
        self.assertEqual(self.inspector.search_code("GLOBAL_SESSION_ID")["matches"], [])

    def test_recursive_glob_matches_files_directly_under_base_directory(self):
        listed = self.inspector.list_files("src/**/*.py")
        searched = self.inspector.search_code(
            "global_session_id",
            path_glob="src/**/*.py",
        )

        self.assertEqual(listed["files"], ["src/app.py"])
        self.assertEqual(searched["matches"][0]["path"], "src/app.py")

    def test_read_file_is_line_bounded(self):
        result = self.inspector.read_file("src/app.py", 1, 1)
        self.assertEqual(result["start_line"], 1)
        self.assertIn("global_session_id", result["content"])

    def test_evidence_line_returns_normalized_path_and_exact_source(self):
        path, source = self.inspector.read_evidence_line("src\\app.py", 2)

        self.assertEqual(path, "src/app.py")
        self.assertEqual(source, "state = {}")

    def test_evidence_range_returns_exact_bounded_source(self):
        path, source = self.inspector.read_evidence_range("src\\app.py", 1, 2)

        self.assertEqual(path, "src/app.py")
        self.assertEqual(source, "global_session_id = 'shared'\nstate = {}")

        with self.assertRaisesRegex(ToolError, "limited to 6 lines"):
            self.inspector.read_evidence_range("src/app.py", 1, 7)

        with self.assertRaises(ToolError):
            self.inspector.read_evidence_line("src/app.py", 99)

    def test_path_escape_is_rejected(self):
        with self.assertRaises(ToolError):
            self.inspector.read_file("../outside.txt")

    def test_unknown_tool_is_rejected(self):
        with self.assertRaises(ToolError):
            self.inspector.execute("write_file", {"path": "src/app.py"})

    def test_test_execution_requires_opt_in_and_accepts_only_test_target(self):
        enabled = RepoInspector(self.root, allow_tests=True, test_timeout_seconds=10)
        tool_names = [item["function"]["name"] for item in enabled.definitions]
        self.assertIn("run_tests", tool_names)

        result = enabled.run_tests("tests/test_app.py", framework="unittest")
        self.assertTrue(result["passed"], result.get("stderr"))

        with self.assertRaises(ToolError):
            enabled.run_tests("src/app.py", framework="unittest")


if __name__ == "__main__":
    unittest.main()
