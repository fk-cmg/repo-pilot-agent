from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import Mock

from repopilot.agent import RepoPilotAgent
from repopilot.models import ModelDecision, ToolCall
from repopilot.providers import HeuristicDemoProvider
from repopilot.state import InvestigationPhase, InvestigationState
from repopilot.tools import RepoInspector


class _MessageAwareResumeProvider:
    name = "resume-test-provider"

    def next_decision(self, messages, tools):
        completed_tools = [item for item in messages if item.get("role") == "tool"]
        if len(completed_tools) == 0:
            return ModelDecision(
                tool_calls=[
                    ToolCall("read-1", "read_file", {"path": "app.py"})
                ]
            )
        if len(completed_tools) == 1:
            return ModelDecision(
                tool_calls=[
                    ToolCall(
                        "search-2",
                        "search_code",
                        {"query": "shared_state", "max_results": 10},
                    )
                ]
            )
        return ModelDecision(
            final_text=json.dumps(
                {
                    "summary": "A process-global dictionary shares session data.",
                    "outcome": "supported",
                    "issue_type": "state_isolation_defect",
                    "severity": "high",
                    "root_causes": ["shared_state is stored at module scope."],
                    "evidence": [
                        {
                            "path": "app.py",
                            "line": 1,
                            "finding": "The mutable session state is process-global.",
                            "snippet": "shared_state = {}",
                        }
                    ],
                    "missing_information": [],
                    "recommended_tests": ["Run two sessions concurrently."],
                    "recommended_fix": ["Key persisted state by session ID."],
                    "confidence": 0.9,
                    "limitations": [],
                }
            )
        )


class _NoToolFinalizationProvider:
    name = "resume-finalization-provider"

    def __init__(self):
        self.tool_sets = []

    def next_decision(self, messages, tools):
        self.tool_sets.append(list(tools))
        return ModelDecision(
            final_text=json.dumps(
                {
                    "summary": "The persisted observations are insufficient.",
                    "outcome": "insufficient_evidence",
                    "issue_type": "unknown",
                    "severity": "unknown",
                    "root_causes": [],
                    "evidence": [],
                    "missing_information": ["A relevant implementation is absent."],
                    "recommended_tests": [],
                    "recommended_fix": [],
                    "confidence": 0.2,
                    "limitations": ["No relevant source was found."],
                }
            )
        )


class InvestigationResumeTests(unittest.TestCase):
    def test_resume_rejects_changed_context_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            state = InvestigationState(
                max_tool_calls=4,
                context_mode="sliding",
                recent_tool_groups=2,
                messages=[{"role": "user", "content": "Investigate missing code"}],
            )

            with self.assertRaisesRegex(ValueError, "context mode"):
                RepoPilotAgent(
                    RepoInspector(directory),
                    _NoToolFinalizationProvider(),
                    max_tool_calls=4,
                    context_mode="full",
                ).investigate("Investigate missing code", resume_state=state)

    def test_report_phase_resume_keeps_repository_tools_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            state = InvestigationState(
                max_tool_calls=4,
                messages=[{"role": "user", "content": "Investigate missing code"}],
                phase=InvestigationPhase.REPORT,
                tool_call_count=2,
            )
            provider = _NoToolFinalizationProvider()

            report = RepoPilotAgent(
                RepoInspector(directory),
                provider,
                max_tool_calls=4,
            ).investigate("Investigate missing code", resume_state=state)

            self.assertEqual(provider.tool_sets, [[]])
            self.assertEqual(report.outcome, "insufficient_evidence")
            self.assertTrue(any("resumed" in item for item in report.limitations))

    def test_resume_continues_without_replaying_completed_tool(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app.py").write_text("shared_state = {}\n", encoding="utf-8")
            inspector = RepoInspector(root)
            original_execute = inspector.execute
            inspector.execute = Mock(wraps=original_execute)
            saved_payload = None

            def interrupt_after_first_tool(state):
                nonlocal saved_payload
                saved_payload = json.loads(json.dumps(state.to_dict()))
                if state.tool_call_count == 1:
                    raise RuntimeError("simulated process interruption")

            first_agent = RepoPilotAgent(
                inspector,
                _MessageAwareResumeProvider(),
                max_tool_calls=4,
                on_checkpoint=interrupt_after_first_tool,
            )
            with self.assertRaisesRegex(RuntimeError, "simulated process"):
                first_agent.investigate("Sessions leak between users")

            self.assertIsNotNone(saved_payload)
            self.assertEqual(saved_payload["tool_call_count"], 1)
            restored = InvestigationState.from_dict(saved_payload)
            resumed_agent = RepoPilotAgent(
                inspector,
                _MessageAwareResumeProvider(),
                max_tool_calls=4,
            )
            report = resumed_agent.investigate(
                "Sessions leak between users",
                resume_state=restored,
            )

            executed_tools = [call.args[0] for call in inspector.execute.call_args_list]
            self.assertEqual(executed_tools, ["read_file", "search_code"])
            self.assertEqual([item.step for item in report.trace], [1, 2])
            self.assertEqual(report.outcome, "supported")
            self.assertEqual(resumed_agent.last_state.phase, InvestigationPhase.COMPLETE)

    def test_stateful_demo_provider_rebuilds_cursor_from_messages(self):
        issue = "Multiple users share session_id and appointment_history state"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "api").mkdir()
            (root / "api" / "chat.py").write_text(
                "global_session_id = 'shared'\nappointment_history = {}\n",
                encoding="utf-8",
            )
            inspector = RepoInspector(root)
            original_execute = inspector.execute
            inspector.execute = Mock(wraps=original_execute)
            saved_payload = None

            def interrupt_after_third_tool(state):
                nonlocal saved_payload
                saved_payload = json.loads(json.dumps(state.to_dict()))
                if state.tool_call_count == 3:
                    raise RuntimeError("demo interruption")

            with self.assertRaisesRegex(RuntimeError, "demo interruption"):
                RepoPilotAgent(
                    inspector,
                    HeuristicDemoProvider(issue),
                    context_mode="sliding",
                    recent_tool_groups=1,
                    on_checkpoint=interrupt_after_third_tool,
                ).investigate(issue)

            restored = InvestigationState.from_dict(saved_payload)
            resumed_agent = RepoPilotAgent(
                inspector,
                HeuristicDemoProvider(issue),
                context_mode="sliding",
                recent_tool_groups=1,
            )
            report = resumed_agent.investigate(issue, resume_state=restored)

            self.assertTrue(report.evidence)
            self.assertEqual(resumed_agent.last_state.duplicate_calls, 0)
            self.assertEqual(
                inspector.execute.call_args_list[0].args[0],
                "project_overview",
            )
            self.assertEqual(
                sum(
                    1
                    for call in inspector.execute.call_args_list
                    if call.args[0] == "project_overview"
                ),
                1,
            )


if __name__ == "__main__":
    unittest.main()
