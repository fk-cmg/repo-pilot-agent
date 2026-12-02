import json
from pathlib import Path
import tempfile
import unittest

from repopilot.agent import RepoPilotAgent
from repopilot.context import ContextViewBuilder
from repopilot.models import ModelDecision, ToolCall
from repopilot.state import FocusedDiscovery, InvestigationState
from repopilot.tools import RepoInspector


def _exchange(step: int, name: str, arguments: dict, result: dict) -> list[dict]:
    call_id = f"call-{step}"
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": json.dumps(result),
        },
    ]


def _assert_protocol_valid(test: unittest.TestCase, messages: list[dict]) -> None:
    pending: set[str] = set()
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            test.assertFalse(pending)
            pending = {call["id"] for call in message["tool_calls"]}
        elif message.get("role") == "tool":
            test.assertIn(message.get("tool_call_id"), pending)
            pending.remove(message["tool_call_id"])
        elif pending:
            test.fail("non-tool message split an assistant tool exchange")
    test.assertFalse(pending)


class ContextViewBuilderTests(unittest.TestCase):
    def test_sliding_archives_whole_exchanges_and_preserves_exact_search_lines(self):
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "issue"},
        ]
        for step in range(1, 6):
            messages.extend(
                _exchange(
                    step,
                    "search_code",
                    {"query": f"term-{step}"},
                    {
                        "query": f"term-{step}",
                        "matches": [
                            {
                                "path": f"src/file{step}.py",
                                "line": step * 10,
                                "text": f"dangerous_call_{step}()",
                            }
                        ],
                    },
                )
            )
        original = json.loads(json.dumps(messages))
        state = InvestigationState(max_tool_calls=18, messages=messages, tool_call_count=5)

        view, stats = ContextViewBuilder("sliding", recent_tool_groups=2).build(
            messages, state
        )

        self.assertEqual(messages, original)
        self.assertEqual(stats.archived_exchanges, 3)
        self.assertEqual(sum(item.get("role") == "tool" for item in view), 2)
        capsule = next(
            item["content"]
            for item in view
            if "INVESTIGATION CAPSULE" in str(item.get("content", ""))
        )
        self.assertIn("src/file1.py:10", capsule)
        self.assertIn("dangerous_call_3()", capsule)
        _assert_protocol_valid(self, view)

    def test_focused_search_and_read_are_pinned_outside_recent_window(self):
        messages = [{"role": "system", "content": "system"}]
        messages.extend(
            _exchange(
                1,
                "search_code",
                {"query": "borrowed stdout"},
                {
                    "query": "borrowed stdout",
                    "matches": [{"path": "term.py", "line": 40, "text": "stdout = stream"}],
                },
            )
        )
        messages.extend(
            _exchange(
                2,
                "read_file",
                {"path": "term.py", "start_line": 35, "end_line": 50},
                {
                    "path": "term.py",
                    "start_line": 35,
                    "end_line": 50,
                    "content": "40:stdout = stream",
                },
            )
        )
        for step in range(3, 6):
            messages.extend(_exchange(step, "list_files", {"pattern": f"{step}*"}, {"files": []}))
        state = InvestigationState(max_tool_calls=18, messages=messages, tool_call_count=5)
        state.latest_focused_discovery = FocusedDiscovery(
            query="borrowed stdout",
            matched_paths={"term.py"},
            read_path="term.py",
        )

        view, stats = ContextViewBuilder("sliding", recent_tool_groups=1).build(
            messages, state
        )

        retained_ids = {
            call["id"]
            for item in view
            for call in item.get("tool_calls", [])
        }
        self.assertTrue({"call-1", "call-2", "call-5"}.issubset(retained_ids))
        self.assertEqual(stats.pinned_exchanges, 2)
        _assert_protocol_valid(self, view)

    def test_recent_duplicate_pins_its_original_raw_exchange(self):
        messages = [{"role": "system", "content": "system"}]
        messages.extend(
            _exchange(
                1,
                "read_file",
                {"path": "app.py"},
                {"path": "app.py", "start_line": 1, "end_line": 2, "content": "1:value = 1"},
            )
        )
        messages.extend(_exchange(2, "list_files", {}, {"files": []}))
        messages.extend(
            _exchange(
                3,
                "read_file",
                {"path": "app.py"},
                {"duplicate_suppressed": True, "duplicate_of_step": 1},
            )
        )
        state = InvestigationState(max_tool_calls=18, messages=messages, tool_call_count=3)

        view, _ = ContextViewBuilder("sliding", recent_tool_groups=1).build(messages, state)

        retained_ids = {
            call["id"]
            for item in view
            for call in item.get("tool_calls", [])
        }
        self.assertIn("call-1", retained_ids)
        self.assertIn("1:value = 1", json.dumps(view))
        _assert_protocol_valid(self, view)

    def test_orphan_tool_result_is_rejected_instead_of_silently_forwarded(self):
        messages = [{"role": "tool", "tool_call_id": "missing", "content": "{}"}]
        state = InvestigationState(max_tool_calls=2, messages=messages)

        with self.assertRaisesRegex(ValueError, "orphan tool result"):
            ContextViewBuilder("sliding").build(messages, state)

    def test_multi_call_exchange_is_archived_as_one_atomic_block(self):
        messages = [
            {"role": "system", "content": "system"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "multi-a",
                        "type": "function",
                        "function": {"name": "list_files", "arguments": "{}"},
                    },
                    {
                        "id": "multi-b",
                        "type": "function",
                        "function": {"name": "git_log", "arguments": "{}"},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "multi-a", "name": "list_files", "content": "{\"files\": []}"},
            {"role": "tool", "tool_call_id": "multi-b", "name": "git_log", "content": "{\"commits\": []}"},
        ]
        messages.extend(_exchange(3, "list_files", {"pattern": "a*"}, {"files": []}))
        messages.extend(_exchange(4, "list_files", {"pattern": "b*"}, {"files": []}))
        state = InvestigationState(max_tool_calls=8, messages=messages, tool_call_count=4)

        view, stats = ContextViewBuilder("sliding", recent_tool_groups=1).build(messages, state)

        retained_ids = {
            call["id"]
            for item in view
            for call in item.get("tool_calls", [])
        }
        self.assertNotIn("multi-a", retained_ids)
        self.assertNotIn("multi-b", retained_ids)
        self.assertEqual(stats.archived_exchanges, 2)
        _assert_protocol_valid(self, view)

    def test_first_project_overview_is_retained_as_orientation_anchor(self):
        messages = [{"role": "system", "content": "system"}]
        messages.extend(
            _exchange(
                1,
                "project_overview",
                {},
                {"root_name": "sdk", "extensions": {".py": 20}, "top_level": ["src"]},
            )
        )
        messages.extend(_exchange(2, "search_code", {"query": "missing-a"}, {"query": "missing-a", "matches": []}))
        messages.extend(_exchange(3, "search_code", {"query": "missing-b"}, {"query": "missing-b", "matches": []}))
        state = InvestigationState(max_tool_calls=8, messages=messages, tool_call_count=3)

        view, stats = ContextViewBuilder("sliding", recent_tool_groups=1).build(messages, state)

        retained_ids = {
            call["id"]
            for item in view
            for call in item.get("tool_calls", [])
        }
        self.assertIn("call-1", retained_ids)
        self.assertEqual(stats.pinned_exchanges, 1)
        _assert_protocol_valid(self, view)


class _SequentialCompactionProvider:
    name = "context-test-provider"

    def __init__(self):
        self.calls = 0
        self.requests: list[list[dict]] = []

    def next_decision(self, messages, tools):
        self.requests.append(list(messages))
        self.calls += 1
        if self.calls <= 4:
            return ModelDecision(
                tool_calls=[
                    ToolCall(
                        f"agent-{self.calls}",
                        "list_files",
                        {"pattern": f"pattern-{self.calls}*", "max_results": 10},
                    )
                ]
            )
        return ModelDecision(
            final_text=json.dumps(
                {
                    "summary": "The repository does not contain the reported component.",
                    "outcome": "insufficient_evidence",
                    "issue_type": "unknown",
                    "severity": "unknown",
                    "root_causes": [],
                    "evidence": [],
                    "missing_information": ["Relevant implementation is absent."],
                    "recommended_tests": [],
                    "recommended_fix": [],
                    "confidence": 0.2,
                    "limitations": ["Only repository contents were inspected."],
                }
            )
        )


class AgentContextIntegrationTests(unittest.TestCase):
    def test_agent_sends_compact_view_but_checkpoints_lossless_history(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "app.py").write_text("value = 1\n", encoding="utf-8")
            provider = _SequentialCompactionProvider()
            agent = RepoPilotAgent(
                RepoInspector(directory),
                provider,
                max_tool_calls=8,
                context_mode="sliding",
                recent_tool_groups=1,
            )

            report = agent.investigate("Unknown component is broken")

            self.assertEqual(report.outcome, "insufficient_evidence")
            self.assertEqual(
                sum(item.get("role") == "tool" for item in agent.last_state.messages),
                4,
            )
            self.assertLess(
                sum(item.get("role") == "tool" for item in provider.requests[-1]),
                4,
            )
            self.assertTrue(
                any(
                    "INVESTIGATION CAPSULE" in str(item.get("content", ""))
                    for item in provider.requests[-1]
                )
            )
            _assert_protocol_valid(self, provider.requests[-1])


if __name__ == "__main__":
    unittest.main()
