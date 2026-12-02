from pathlib import Path
import sqlite3
import tempfile
import unittest

from repopilot.models import InvestigationReport, ModelRequestEvent, TraceEntry
from repopilot.render import render_markdown
from repopilot.state import InvestigationPhase, InvestigationState
from repopilot.store import RunStore


class RunStoreTests(unittest.TestCase):
    def test_existing_database_is_migrated_for_checkpoint_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "old.sqlite3"
            connection = sqlite3.connect(database)
            connection.execute(
                """
                CREATE TABLE investigation_runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    repo_root TEXT NOT NULL,
                    issue TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    status TEXT NOT NULL,
                    report_json TEXT,
                    error TEXT
                )
                """
            )
            connection.commit()
            connection.close()

            RunStore(database)

            connection = sqlite3.connect(database)
            columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(investigation_runs)"
                ).fetchall()
            }
            connection.close()
            self.assertTrue({"config_json", "state_json", "updated_at"} <= columns)

    def test_run_and_incremental_trace_are_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = RunStore(root / "history" / "runs.sqlite3")
            run_id = store.start_run(root, "session state leaks", "test-provider")
            entry = TraceEntry(
                step=1,
                tool="search_code",
                arguments={"query": "session_id"},
                status="ok",
                duration_ms=12,
                result_summary="2 match(es)",
            )
            store.record_trace(run_id, entry)
            store.record_model_event(
                run_id,
                ModelRequestEvent(
                    model="test-model",
                    status="success",
                    duration_ms=25,
                    attempts=2,
                    retries=1,
                    prompt_tokens=100,
                    completion_tokens=20,
                    total_tokens=120,
                ),
            )
            report = InvestigationReport(
                summary="Found a shared session.",
                severity="high",
                confidence=0.9,
                trace=[entry],
                provider="test-provider",
            )
            store.complete_run(run_id, report)

            loaded = store.get_run(run_id)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["status"], "completed")
            self.assertEqual(loaded["tool_events"][0]["tool"], "search_code")
            self.assertEqual(loaded["model_events"][0]["total_tokens"], 120)
            self.assertEqual(loaded["model_events"][0]["retries"], 1)
            self.assertEqual(loaded["report"]["summary"], "Found a shared session.")

    def test_failed_run_restores_serialized_investigation_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = RunStore(root / "history" / "runs.sqlite3")
            run_id = store.start_run(
                root,
                "session state leaks",
                "test-provider",
                config={"provider_type": "heuristic", "max_tool_calls": 6},
            )
            state = InvestigationState(
                max_tool_calls=6,
                messages=[{"role": "user", "content": "investigate"}],
                phase=InvestigationPhase.TRACE,
                tool_call_count=2,
                read_paths={"api/chat.py"},
            )
            store.save_state(run_id, state)
            store.fail_run(run_id, "simulated interruption")

            loaded = store.get_run(run_id)
            self.assertEqual(loaded["status"], "failed")
            self.assertEqual(loaded["config"]["max_tool_calls"], 6)
            self.assertEqual(loaded["state"]["tool_call_count"], 2)

            restored = store.resume_run(run_id)
            self.assertEqual(restored.phase, InvestigationPhase.TRACE)
            self.assertEqual(restored.read_paths, {"api/chat.py"})
            self.assertEqual(store.get_run(run_id)["status"], "running")

    def test_markdown_report_contains_core_sections(self):
        report = InvestigationReport(
            summary="Found a shared session.",
            root_causes=["A global object owns mutable state."],
            recommended_fix=["Key state by thread_id."],
            provider="test-provider",
        )
        rendered = render_markdown(report, run_id="run-123")
        self.assertIn("# RepoPilot Investigation Report", rendered)
        self.assertIn("Found a shared session.", rendered)
        self.assertIn("run-123", rendered)


if __name__ == "__main__":
    unittest.main()
