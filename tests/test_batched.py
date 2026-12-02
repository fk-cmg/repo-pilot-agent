import json
from pathlib import Path
import tempfile
import unittest

from repopilot.agent import RepoPilotAgent
from repopilot.models import ModelDecision, ModelRequestEvent, ToolCall
from repopilot.state import InvestigationPhase, InvestigationState
from repopilot.tools import RepoInspector


def _report(*, supported: bool = True) -> str:
    payload = {
        "summary": "Shared global_session_id and task_agent state leaks across sessions." if supported else "The named component is absent.",
        "outcome": "supported" if supported else "insufficient_evidence",
        "issue_type": "state_isolation_defect" if supported else "insufficient_evidence",
        "severity": "high" if supported else "unknown",
        "root_causes": ["global_session_id and task_agent are process-global."] if supported else [],
        "evidence": (
            [{"path": "app.py", "line": 1, "finding": "global_session_id is global.", "snippet": "global_session_id = 'shared'"}]
            if supported
            else []
        ),
        "missing_information": [],
        "recommended_tests": ["Run two sessions concurrently."] if supported else [],
        "recommended_fix": ["Scope state by session ID."] if supported else [],
        "confidence": 0.9 if supported else 0.2,
        "limitations": ["No runtime reproduction was executed."],
    }
    return json.dumps(payload)


class _ThreeRequestBatchProvider:
    name = "three-request-batch"

    def __init__(self):
        self.calls = 0
        self.requests = []
        self.request_events = []

    def next_decision(self, messages, tools):
        self.calls += 1
        self.requests.append({"messages": messages, "tools": tools})
        if self.calls == 1:
            return ModelDecision(tool_calls=[
                ToolCall("search-global", "search_code", {"query": "global_session_id", "context_lines": 2}),
                ToolCall("search-agent", "search_code", {"query": "task_agent", "context_lines": 2}),
            ])
        if self.calls == 2:
            return ModelDecision(tool_calls=[
                ToolCall("read-app", "read_file", {"path": "app.py", "start_line": 1, "end_line": 2})
            ])
        return ModelDecision(final_text=_report())


class _ToolsUntilClosedProvider:
    name = "tools-until-closed"

    def __init__(self, with_usage=False):
        self.calls = 0
        self.with_usage = with_usage
        self.request_events = []

    def next_decision(self, messages, tools):
        self.calls += 1
        if self.with_usage:
            self.request_events.append(
                ModelRequestEvent(
                    model="fake",
                    status="success",
                    duration_ms=1,
                    prompt_tokens=5_000,
                    completion_tokens=100,
                    total_tokens=5_100,
                    cached_prompt_tokens=0,
                )
            )
        if not tools:
            return ModelDecision(final_text=_report(supported=False))
        available = {item["function"]["name"] for item in tools}
        if "search_code" in available:
            return ModelDecision(tool_calls=[
                ToolCall(f"search-{self.calls}", "search_code", {"query": f"missing_{self.calls}"})
            ])
        return ModelDecision(tool_calls=[
            ToolCall(f"list-{self.calls}", "list_files", {"pattern": "*.py"})
        ])


class _OversizedBatchProvider:
    name = "oversized-batch"

    def __init__(self):
        self.calls = 0
        self.request_events = []

    def next_decision(self, messages, tools):
        self.calls += 1
        if self.calls == 1:
            return ModelDecision(tool_calls=[
                ToolCall(f"search-{number}", "search_code", {"query": f"missing_{number}"})
                for number in range(6)
            ])
        return ModelDecision(final_text=_report(supported=False))


class _PromptAwareBatchProvider:
    name = "prompt-aware-batch"

    def __init__(self):
        self.calls = 0
        self.request_events = []

    def next_decision(self, messages, tools):
        self.calls += 1
        latest_prompt = next(
            (str(item.get("content", "")) for item in reversed(messages) if item.get("role") == "user"),
            "",
        )
        if "discovery phase" in latest_prompt:
            return ModelDecision(tool_calls=[
                ToolCall("resume-search", "search_code", {"query": "global_session_id"})
            ])
        if "evidence phase" in latest_prompt:
            return ModelDecision(tool_calls=[
                ToolCall("resume-read", "read_file", {"path": "app.py", "start_line": 1, "end_line": 2})
            ])
        return ModelDecision(final_text=_report())


class _FocusedListInTraceProvider:
    name = "focused-list-in-trace"

    def __init__(self):
        self.calls = 0
        self.request_events = []

    def next_decision(self, messages, tools):
        self.calls += 1
        if self.calls == 1:
            return ModelDecision(tool_calls=[
                ToolCall("missing-db", "search_code", {"query": "postgresql"})
            ])
        if self.calls == 2:
            available = {item["function"]["name"] for item in tools}
            if "list_files" not in available:
                raise AssertionError("list_files must be available during trace")
            return ModelDecision(tool_calls=[
                ToolCall("focused-task-list", "list_files", {"pattern": "**/task*"})
            ])
        return ModelDecision(final_text=_report(supported=False))


class _VerifyReadbackProvider:
    name = "verify-readback"

    def __init__(self):
        self.calls = 0
        self.request_events = []

    def next_decision(self, messages, tools):
        self.calls += 1
        if self.calls == 1:
            return ModelDecision(tool_calls=[
                ToolCall("discover-missing", "search_code", {"query": "session leak"})
            ])
        if self.calls == 2:
            return ModelDecision(tool_calls=[
                ToolCall("trace-missing", "search_code", {"query": "cross-user"})
            ])
        if self.calls == 3:
            return ModelDecision(tool_calls=[
                ToolCall(
                    "verify-source",
                    "search_code",
                    {"query": "global_session_id", "path_glob": "src/**/*.py"},
                )
            ])
        if self.calls == 4:
            latest_prompt = next(
                (
                    str(item.get("content", ""))
                    for item in reversed(messages)
                    if item.get("role") == "user"
                ),
                "",
            )
            if "read-back phase" not in latest_prompt:
                raise AssertionError("a new verify match must trigger bounded read-back")
            return ModelDecision(tool_calls=[
                ToolCall(
                    "trace-direct-owner",
                    "search_code",
                    {"query": "task_agent", "path_glob": "src/**/*.py", "context_lines": 8},
                )
            ])
        return ModelDecision(final_text=_report())


class _ReasoningMetadataProvider:
    name = "reasoning-metadata"

    def __init__(self):
        self.calls = 0
        self.request_events = []

    def next_decision(self, messages, tools):
        self.calls += 1
        if self.calls == 1:
            call = ToolCall("reasoned-search", "search_code", {"query": "global_session_id"})
            return ModelDecision(
                tool_calls=[call],
                raw_message={
                    "role": "assistant",
                    "content": None,
                    "reasoning_details": [{"type": "opaque", "data": "state-token"}],
                    "tool_calls": [],
                },
            )
        return ModelDecision(final_text=_report())


class _TruncatedEarlyReportProvider:
    name = "truncated-early-report"

    def __init__(self):
        self.calls = 0
        self.requests = []
        self.request_events = []

    def next_decision(self, messages, tools):
        self.calls += 1
        self.requests.append({"messages": messages, "tools": tools})
        if self.calls == 1:
            return ModelDecision(
                final_text=(
                    "Analysis before JSON.\n"
                    '{"summary":"The state leaks","outcome":"supported",'
                    '"root_causes":["global state"],"evidence":['
                )
            )
        return ModelDecision(final_text=_report())


class BatchedAgentTests(unittest.TestCase):
    def _repo(self, directory):
        root = Path(directory)
        (root / "app.py").write_text(
            "global_session_id = 'shared'\ntask_agent = {}\n",
            encoding="utf-8",
        )
        (root / "src").mkdir()
        (root / "src" / "session.py").write_text(
            "global_session_id = 'shared'\n"
            + "\n" * 148
            + "task_agent = {}\n",
            encoding="utf-8",
        )
        return root

    def test_batches_discovery_and_trace_before_early_report(self):
        with tempfile.TemporaryDirectory() as directory:
            provider = _ThreeRequestBatchProvider()
            agent = RepoPilotAgent(
                RepoInspector(self._repo(directory)),
                provider,
                agent_mode="batched",
            )

            report = agent.investigate("Sessions leak between users")

            self.assertEqual(provider.calls, 3)
            self.assertEqual([item.tool for item in report.trace], [
                "project_overview", "search_code", "search_code", "read_file"
            ])
            self.assertEqual(report.outcome, "supported")
            self.assertEqual(agent.last_state.phase, InvestigationPhase.COMPLETE)
            self.assertEqual(agent.last_state.model_request_count, 3)
            self._assert_valid_tool_protocol(agent.last_state.messages)

    def test_host_caps_oversized_batch_and_preserves_tool_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            provider = _OversizedBatchProvider()
            agent = RepoPilotAgent(
                RepoInspector(self._repo(directory)),
                provider,
                agent_mode="batched",
            )

            report = agent.investigate("Unknown payment subsystem")

            self.assertEqual(len(report.trace), 5)
            self.assertEqual(sum(item.tool == "search_code" for item in report.trace), 4)
            self._assert_valid_tool_protocol(agent.last_state.messages)

    def test_request_budget_reserves_one_finalization_request(self):
        with tempfile.TemporaryDirectory() as directory:
            provider = _ToolsUntilClosedProvider()
            agent = RepoPilotAgent(
                RepoInspector(self._repo(directory)),
                provider,
                agent_mode="batched",
                max_model_requests=4,
            )

            report = agent.investigate("Unknown payment subsystem")

            self.assertEqual(provider.calls, 4)
            self.assertEqual(agent.last_state.model_request_count, 4)
            self.assertEqual(report.outcome, "insufficient_evidence")

    def test_uncached_budget_converges_after_first_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            provider = _ToolsUntilClosedProvider(with_usage=True)
            agent = RepoPilotAgent(
                RepoInspector(self._repo(directory)),
                provider,
                agent_mode="batched",
                max_uncached_prompt_tokens=5_000,
            )

            report = agent.investigate("Unknown payment subsystem")

            self.assertEqual(provider.calls, 2)
            self.assertEqual(report.model_usage.request_count, 2)
            self.assertEqual(agent.last_state.uncached_prompt_tokens, 10_000)

    def test_resume_continues_next_batch_without_replaying_overview(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._repo(directory)
            saved = None

            def interrupt_after_discovery(state):
                nonlocal saved
                saved = json.loads(json.dumps(state.to_dict()))
                if state.phase == InvestigationPhase.TRACE and state.search_attempts == 1:
                    raise RuntimeError("batch interruption")

            with self.assertRaisesRegex(RuntimeError, "batch interruption"):
                RepoPilotAgent(
                    RepoInspector(root),
                    _PromptAwareBatchProvider(),
                    agent_mode="batched",
                    on_checkpoint=interrupt_after_discovery,
                ).investigate("Sessions leak between users")

            restored = InvestigationState.from_dict(saved)
            resumed = RepoPilotAgent(
                RepoInspector(root),
                _PromptAwareBatchProvider(),
                agent_mode="batched",
            )
            report = resumed.investigate(
                "Sessions leak between users",
                resume_state=restored,
            )

            self.assertEqual(report.outcome, "supported")
            self.assertEqual(
                [item.tool for item in report.trace],
                ["project_overview", "search_code", "read_file"],
            )
            self.assertEqual(resumed.last_state.model_request_count, 3)

    def test_trace_allows_focused_file_listing_for_absence_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            report = RepoPilotAgent(
                RepoInspector(self._repo(directory)),
                _FocusedListInTraceProvider(),
                agent_mode="batched",
            ).investigate("PostgreSQL task store is missing")

            list_trace = next(item for item in report.trace if item.tool == "list_files")
            self.assertEqual(list_trace.status, "ok")
            self.assertEqual(report.outcome, "insufficient_evidence")

    def test_verify_match_is_hydrated_and_gets_one_bounded_readback_phase(self):
        with tempfile.TemporaryDirectory() as directory:
            provider = _VerifyReadbackProvider()
            agent = RepoPilotAgent(
                RepoInspector(self._repo(directory)),
                provider,
                agent_mode="batched",
            )

            report = agent.investigate("Sessions leak between users")

            self.assertEqual(provider.calls, 5)
            self.assertEqual(
                [item.tool for item in report.trace],
                [
                    "project_overview",
                    "search_code",
                    "search_code",
                    "search_code",
                    "read_file",
                    "search_code",
                    "read_file",
                ],
            )
            first_hydration = report.trace[4]
            terminal_hydration = report.trace[6]
            self.assertEqual(first_hydration.arguments["path"], "src/session.py")
            self.assertEqual(first_hydration.arguments["start_line"], 1)
            self.assertEqual(terminal_hydration.arguments["path"], "src/session.py")
            self.assertEqual(terminal_hydration.arguments["start_line"], 120)
            self.assertEqual(terminal_hydration.status, "ok")
            self.assertEqual(report.outcome, "supported")
            self._assert_valid_tool_protocol(agent.last_state.messages)

    def test_batched_tool_turn_preserves_reasoning_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            agent = RepoPilotAgent(
                RepoInspector(self._repo(directory)),
                _ReasoningMetadataProvider(),
                agent_mode="batched",
            )

            agent.investigate("Sessions leak between users")

            reasoned_turn = next(
                message
                for message in agent.last_state.messages
                if message.get("reasoning_details")
            )
            self.assertEqual(
                reasoned_turn["reasoning_details"],
                [{"type": "opaque", "data": "state-token"}],
            )
            self.assertEqual(
                reasoned_turn["tool_calls"][0]["id"],
                "reasoned-search",
            )
            self._assert_valid_tool_protocol(agent.last_state.messages)

    def test_incomplete_early_report_is_retried_with_tools_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            provider = _TruncatedEarlyReportProvider()
            agent = RepoPilotAgent(
                RepoInspector(self._repo(directory)),
                provider,
                agent_mode="batched",
                max_model_requests=4,
            )

            report = agent.investigate("Sessions leak between users")

            self.assertEqual(provider.calls, 2)
            self.assertEqual(provider.requests[-1]["tools"], [])
            self.assertIn(
                "previous finalization response",
                provider.requests[-1]["messages"][-1]["content"],
            )
            self.assertEqual(report.outcome, "supported")
            self.assertTrue(
                any("incomplete early report" in item for item in report.limitations)
            )
            self.assertEqual(agent.last_state.phase, InvestigationPhase.COMPLETE)

    @staticmethod
    def _assert_valid_tool_protocol(messages):
        pending = set()
        for message in messages:
            role = message.get("role")
            if role == "assistant" and message.get("tool_calls"):
                if pending:
                    raise AssertionError(f"unfinished tool calls: {pending}")
                pending = {item["id"] for item in message["tool_calls"]}
            elif role == "tool":
                if message.get("tool_call_id") not in pending:
                    raise AssertionError("orphan tool result")
                pending.remove(message["tool_call_id"])
            elif pending:
                raise AssertionError(f"non-tool message before tool results: {pending}")
        if pending:
            raise AssertionError(f"unfinished tool calls: {pending}")


if __name__ == "__main__":
    unittest.main()
