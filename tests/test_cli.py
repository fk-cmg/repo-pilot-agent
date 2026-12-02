from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import json
import tempfile
import unittest

from repopilot.agent import RepoPilotAgent
from repopilot.cli import main
from repopilot.providers import HeuristicDemoProvider
from repopilot.state import InvestigationState
from repopilot.store import RunStore
from repopilot.tools import RepoInspector


class RepoPilotCliTests(unittest.TestCase):
    def test_resume_rejects_repository_changed_after_checkpoint(self):
        issue = "Investigate shared state"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "app.py"
            source.write_text("shared_state = {}\n", encoding="utf-8")
            database = root / ".repopilot" / "runs.sqlite3"
            inspector = RepoInspector(root)
            store = RunStore(database)
            run_id = store.start_run(
                root,
                issue,
                "heuristic-demo",
                config={
                    "provider_type": "heuristic",
                    "max_tool_calls": 18,
                    "repository_signature": inspector.workspace_signature(),
                },
            )
            store.save_state(
                run_id,
                InvestigationState(
                    max_tool_calls=18,
                    messages=[{"role": "user", "content": issue}],
                ),
            )
            store.fail_run(run_id, "interrupted")
            source.write_text("shared_state = {'changed': True}\n", encoding="utf-8")

            errors = StringIO()
            with redirect_stderr(errors):
                exit_code = main(
                    [
                        "--resume-run",
                        run_id,
                        "--history-db",
                        str(database),
                    ]
                )

            self.assertEqual(exit_code, 2)
            self.assertIn("Repository files changed", errors.getvalue())
            self.assertEqual(store.get_run(run_id)["status"], "failed")

    def test_resume_run_completes_existing_sqlite_run(self):
        issue = "Multiple users share session_id and appointment_history state"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "api").mkdir()
            (root / "api" / "chat.py").write_text(
                "global_session_id = 'shared'\nappointment_history = {}\n",
                encoding="utf-8",
            )
            database = root / "runs.sqlite3"
            output = root / "resumed-report.json"
            store = RunStore(database)
            run_id = store.start_run(
                root,
                issue,
                "heuristic-demo",
                config={
                    "provider_type": "heuristic",
                    "max_tool_calls": 18,
                    "allow_tests": False,
                    "test_timeout": 60,
                    "request_timeout": 90,
                    "api_retries": 1,
                },
            )

            def checkpoint_and_interrupt(state):
                store.save_state(run_id, state)
                if state.tool_call_count == 3:
                    raise RuntimeError("simulated CLI interruption")

            with self.assertRaisesRegex(RuntimeError, "CLI interruption"):
                RepoPilotAgent(
                    RepoInspector(root),
                    HeuristicDemoProvider(issue),
                    on_trace=lambda entry: store.record_trace(run_id, entry),
                    on_checkpoint=checkpoint_and_interrupt,
                ).investigate(issue)
            store.fail_run(run_id, "simulated CLI interruption")

            console = StringIO()
            with redirect_stdout(console):
                exit_code = main(
                    [
                        "--resume-run",
                        run_id,
                        "--history-db",
                        str(database),
                        "--output",
                        str(output),
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertIn(f"Run ID: {run_id}", console.getvalue())
            completed_run = store.get_run(run_id)
            self.assertEqual(completed_run["status"], "completed")
            self.assertEqual(completed_run["state"]["phase"], "complete")
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["provider"], "heuristic-demo")
            self.assertTrue(report["evidence"])


if __name__ == "__main__":
    unittest.main()
