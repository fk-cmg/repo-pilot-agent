from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from repopilot.agent import RepoPilotAgent
from repopilot.models import Evidence, InvestigationReport, ModelDecision, ToolCall
from repopilot.providers import HeuristicDemoProvider
from repopilot.state import InvestigationPhase, InvestigationState
from repopilot.tools import RepoInspector


class _ToolUntilForcedFinalizationProvider:
    name = "test-tool-loop"

    def __init__(self):
        self.requests = []

    def next_decision(self, messages, tools):
        self.requests.append({"messages": list(messages), "tools": list(tools)})
        if tools:
            call_number = len([item for item in self.requests if item["tools"]])
            return ModelDecision(
                tool_calls=[
                    ToolCall(
                        id=f"call_{call_number}",
                        name="read_file",
                        arguments={"path": "api/chat.py"},
                    )
                ]
            )
        return ModelDecision(
            final_text=json.dumps(
                {
                    "summary": "Shared process state can leak between sessions.",
                    "issue_type": "state_isolation_defect",
                    "severity": "high",
                    "root_causes": ["A module-global session is shared by all requests."],
                    "evidence": [
                        {
                            "path": "api/chat.py",
                            "line": 1,
                            "finding": "The session identifier is module-global.",
                            "snippet": "global_session_id = 'one-session'",
                        }
                    ],
                    "confidence": 0.92,
                }
            )
        )


class _RetriesForcedFinalizationProvider:
    name = "test-finalization-retry"

    def __init__(self):
        self.calls = 0

    def next_decision(self, messages, tools):
        self.calls += 1
        if self.calls == 1:
            return ModelDecision(
                tool_calls=[ToolCall("call_overview", "project_overview", {})]
            )
        if self.calls == 2:
            return ModelDecision(
                tool_calls=[ToolCall("call_rejected", "project_overview", {})],
                raw_message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_rejected",
                            "type": "function",
                            "function": {"name": "project_overview", "arguments": "{}"},
                        }
                    ],
                },
            )
        self.saw_rejection = any(
            item.get("role") == "tool" and "tools are closed" in item.get("content", "")
            for item in messages
        )
        return ModelDecision(
            final_text=json.dumps(
                {
                    "summary": "No repository-specific diagnosis was established.",
                    "outcome": "insufficient_evidence",
                    "issue_type": "insufficient_evidence",
                    "severity": "unknown",
                    "root_causes": [],
                    "evidence": [],
                    "confidence": 0.2,
                }
            )
        )


class _RetriesTextualPseudoToolsProvider:
    name = "test-textual-pseudo-tools"

    def __init__(self):
        self.calls = 0

    def next_decision(self, messages, tools):
        self.calls += 1
        if self.calls == 1:
            return ModelDecision(
                tool_calls=[ToolCall("call_overview", "project_overview", {})]
            )
        if self.calls == 2:
            return ModelDecision(
                final_text=(
                    '<tool_calls><invoke name="search_code">'
                    '<parameter name="query">missing_symbol</parameter>'
                    "</invoke></tool_calls>"
                )
            )
        self.saw_retry_prompt = "previous finalization response" in messages[-1]["content"]
        return ModelDecision(
            final_text=json.dumps(
                {
                    "summary": "No repository-specific diagnosis was established.",
                    "outcome": "insufficient_evidence",
                    "issue_type": "insufficient_evidence",
                    "severity": "unknown",
                    "root_causes": [],
                    "evidence": [],
                    "confidence": 0.2,
                }
            )
        )


class _SucceedsOnThirdFinalizationProvider:
    name = "test-third-finalization"

    def __init__(self):
        self.calls = 0

    def next_decision(self, messages, tools):
        self.calls += 1
        if self.calls <= 2:
            return ModelDecision(
                tool_calls=[ToolCall(f"closed_{self.calls}", "project_overview", {})]
            )
        return ModelDecision(
            final_text=json.dumps(
                {
                    "summary": "The repository evidence supports a bounded diagnosis.",
                    "outcome": "supported",
                    "issue_type": "state_flow",
                    "severity": "medium",
                    "root_causes": ["A shared value is assigned at module scope."],
                    "evidence": [
                        {
                            "path": "app.py",
                            "line": 1,
                            "finding": "The value is module-global.",
                            "snippet": "shared_value = {}",
                        }
                    ],
                    "confidence": 0.8,
                }
            )
        )


class _HallucinatedEvidenceProvider:
    name = "test-hallucinated-evidence"

    def next_decision(self, messages, tools):
        return ModelDecision(
            final_text=json.dumps(
                {
                    "summary": "A shared session leaks state.",
                    "issue_type": "state_isolation_defect",
                    "severity": "high",
                    "root_causes": ["The session is module-global."],
                    "evidence": [
                        {
                            "path": "api\\chat.py",
                            "line": 1,
                            "finding": "The session is shared.",
                            "snippet": "global_session_id = create_private_session()",
                        },
                        {
                            "path": "api/chat.py",
                            "line": 1,
                            "finding": "Duplicate citation.",
                            "snippet": "invented duplicate",
                        },
                    ],
                    "confidence": 0.98,
                }
            )
        )


class _NearbyEvidenceProvider:
    name = "test-nearby-evidence"

    def next_decision(self, messages, tools):
        return ModelDecision(
            final_text=json.dumps(
                {
                    "summary": "Repository failures are converted into an empty list.",
                    "outcome": "supported",
                    "issue_type": "error_semantics",
                    "severity": "medium",
                    "root_causes": ["An exception is swallowed and returned as an empty list."],
                    "evidence": [
                        {
                            "path": "services/appointment.py",
                            "line": 2,
                            "finding": "数据库异常被捕获后返回空列表。",
                            "snippet": "try:",
                        }
                    ],
                    "confidence": 0.9,
                }
            )
        )


class _AwaitCallEvidenceProvider:
    name = "test-await-call-evidence"

    def next_decision(self, messages, tools):
        return ModelDecision(
            final_text=json.dumps(
                {
                    "summary": "A status update failure aborts cleanup.",
                    "outcome": "supported",
                    "issue_type": "cleanup_error_isolation",
                    "severity": "high",
                    "root_causes": ["The awaited status update is not isolated."],
                    "evidence": [
                        {
                            "path": "actor.py",
                            "line": 2,
                            "finding": "The set_status_message call can abort finalize().",
                            "snippet": (
                                "if self.status_message is not None:\n"
                                "    await self.set_status_message(self.status_message, is_terminal=True)"
                            ),
                        }
                    ],
                    "confidence": 0.9,
                }
            )
        )


class _OffByNearbyEvidenceProvider:
    name = "test-off-by-nearby-evidence"

    def next_decision(self, messages, tools):
        return ModelDecision(
            final_text=json.dumps(
                {
                    "summary": "A missing stdout stream is dereferenced.",
                    "outcome": "supported",
                    "issue_type": "null_stream",
                    "severity": "medium",
                    "root_causes": ["fp can be None before write()."],
                    "evidence": [
                        {
                            "path": "std.py",
                            "line": 1,
                            "finding": "The code calls fp.write(s) when fp can be None.",
                            "snippet": "fp.write()",
                        }
                    ],
                    "confidence": 0.9,
                }
            )
        )


class _PseudoJsonFinalProvider:
    name = "test-pseudo-json-final"

    def __init__(self, argument_name="raw"):
        self.argument_name = argument_name

    def next_decision(self, messages, tools):
        report = json.dumps(
            {
                "summary": "The repository does not contain the reported component.",
                "outcome": "insufficient_evidence",
                "issue_type": "missing_code",
                "severity": "unknown",
                "root_causes": [],
                "evidence": [],
                "confidence": 0.2,
            }
        )
        return ModelDecision(
            tool_calls=[ToolCall("call_json", "json", {self.argument_name: report})]
        )


class _InsufficientEvidenceProvider:
    name = "test-insufficient-evidence"

    def next_decision(self, messages, tools):
        return ModelDecision(
            final_text=json.dumps(
                {
                    "summary": "The payment component is absent from this repository.",
                    "outcome": "insufficient_evidence",
                    "issue_type": "missing_code",
                    "severity": "high",
                    "root_causes": ["The wrong repository may have been supplied."],
                    "evidence": [
                        {
                            "path": "api/chat.py",
                            "line": 1,
                            "finding": "This unrelated file is not payment code.",
                            "snippet": "global_session_id = 'one-session'",
                        }
                    ],
                    "confidence": 0.95,
                }
            )
        )


class _CheckpointAwareProvider:
    name = "test-checkpoint-aware"

    def __init__(self):
        self.requests = []

    def next_decision(self, messages, tools):
        self.requests.append({"messages": list(messages), "tools": list(tools)})
        if any(
            "Investigation checkpoint" in (item.get("content") or "")
            for item in messages
        ):
            return ModelDecision(
                final_text=json.dumps(
                    {
                        "summary": "The reported component was not found.",
                        "outcome": "insufficient_evidence",
                        "issue_type": "missing_code",
                        "severity": "unknown",
                        "root_causes": [],
                        "evidence": [],
                        "confidence": 0.2,
                    }
                )
            )
        call_number = len(self.requests)
        return ModelDecision(
            tool_calls=[
                ToolCall(
                    id=f"call_checkpoint_{call_number}",
                    name="search_code",
                    arguments={"query": f"term_{call_number}"},
                )
            ]
        )


class _IgnoresNoMatchWarningsProvider:
    name = "test-no-match-convergence"

    def __init__(self):
        self.calls = 0

    def next_decision(self, messages, tools):
        self.calls += 1
        if not tools:
            return ModelDecision(
                final_text=json.dumps(
                    {
                        "summary": "The reported component was not found.",
                        "outcome": "insufficient_evidence",
                        "issue_type": "missing_code",
                        "severity": "unknown",
                        "root_causes": [],
                        "evidence": [],
                        "confidence": 0.2,
                    }
                )
            )
        return ModelDecision(
            tool_calls=[
                ToolCall(
                    id=f"call_no_match_{self.calls}",
                    name="search_code",
                    arguments={"query": f"absent_{self.calls}"},
                )
            ]
        )


class _NegativeEvidenceAwareProvider:
    name = "test-negative-evidence-review"

    def __init__(self):
        self.calls = 0

    def next_decision(self, messages, tools):
        self.calls += 1
        if any(
            "Negative-evidence checkpoint" in (item.get("content") or "")
            for item in messages
        ):
            return ModelDecision(
                final_text=json.dumps(
                    {
                        "summary": "The reported component is absent.",
                        "outcome": "insufficient_evidence",
                        "issue_type": "missing_code",
                        "severity": "unknown",
                        "root_causes": [],
                        "evidence": [],
                        "confidence": 0.2,
                        "limitations": ["Three focused searches found no component."],
                    }
                )
            )
        return ModelDecision(
            tool_calls=[
                ToolCall(
                    id=f"call_negative_{self.calls}",
                    name="search_code",
                    arguments={"query": f"absent_component_{self.calls}"},
                )
            ]
        )


class _PositiveEvidenceAwareProvider:
    name = "test-positive-evidence-review"

    def __init__(self):
        self.calls = 0

    def next_decision(self, messages, tools):
        self.calls += 1
        if any(
            "Evidence coverage checkpoint" in (item.get("content") or "")
            for item in messages
        ):
            return ModelDecision(
                final_text=json.dumps(
                    {
                        "summary": "A shared global session causes crosstalk.",
                        "outcome": "supported",
                        "issue_type": "state_isolation_defect",
                        "severity": "high",
                        "root_causes": ["The session is module-global."],
                        "evidence": [
                            {
                                "path": "app.py",
                                "line": 1,
                                "finding": "A global session is defined.",
                                "snippet": "global_session_id = 'shared'",
                            }
                        ],
                        "confidence": 0.9,
                    }
                )
            )
        decisions = [
            ToolCall("call_positive_1", "read_file", {"path": "app.py"}),
            ToolCall("call_positive_2", "search_code", {"query": "global_session_id"}),
            ToolCall("call_positive_3", "search_code", {"query": "task_agent"}),
        ]
        return ModelDecision(tool_calls=[decisions[self.calls - 1]])


class _DuplicateThenFinalProvider:
    name = "test-duplicate-loop"

    def __init__(self):
        self.calls = 0

    def next_decision(self, messages, tools):
        self.calls += 1
        if self.calls <= 3:
            return ModelDecision(
                tool_calls=[
                    ToolCall(
                        id=f"call_duplicate_{self.calls}",
                        name="project_overview",
                        arguments={},
                    )
                ]
            )
        return ModelDecision(
            final_text=json.dumps(
                {
                    "summary": "No issue-specific evidence was found.",
                    "outcome": "insufficient_evidence",
                    "issue_type": "insufficient_evidence",
                    "severity": "unknown",
                    "root_causes": [],
                    "evidence": [],
                    "confidence": 0.2,
                }
            )
        )


class _OmitsLatestFocusedDiscoveryProvider:
    name = "test-final-evidence-audit"

    def __init__(self):
        self.calls = 0

    def next_decision(self, messages, tools):
        self.calls += 1
        if self.calls == 1:
            return ModelDecision(
                tool_calls=[
                    ToolCall(
                        "call_focus_search",
                        "search_code",
                        {"query": "def _nullpager"},
                    )
                ]
            )
        if self.calls == 2:
            return ModelDecision(
                tool_calls=[
                    ToolCall(
                        "call_focus_read",
                        "read_file",
                        {"path": "pager.py"},
                    )
                ]
            )
        if self.calls == 3:
            return ModelDecision(
                final_text=json.dumps(
                    {
                        "summary": "A wrapper closes borrowed output.",
                        "outcome": "supported",
                        "issue_type": "resource_lifecycle",
                        "severity": "high",
                        "root_causes": ["A wrapper closes borrowed output."],
                        "evidence": [
                            {
                                "path": "pager.py",
                                "line": 2,
                                "finding": "The borrowed stream is yielded directly.",
                                "snippet": "yield stream",
                            }
                        ],
                        "confidence": 0.7,
                    }
                )
            )
        self.audit_prompt_seen = "Final evidence coverage audit" in messages[-1]["content"]
        return ModelDecision(
            final_text=json.dumps(
                {
                    "summary": "_nullpager yields borrowed output directly.",
                    "outcome": "supported",
                    "issue_type": "resource_lifecycle",
                    "severity": "high",
                    "root_causes": ["_nullpager yields a borrowed stream without ownership protection."],
                    "evidence": [
                        {
                            "path": "pager.py",
                            "line": 2,
                            "finding": "_nullpager yields the borrowed stream directly.",
                            "snippet": "yield stream",
                        }
                    ],
                    "confidence": 0.8,
                }
            )
        )


class _ContradictsVisibleSourceProvider:
    name = "test-source-contradiction-audit"

    def __init__(self):
        self.calls = 0
        self.audit_prompt_seen = False

    def next_decision(self, messages, tools):
        self.calls += 1
        if self.calls == 1:
            return ModelDecision(
                tool_calls=[
                    ToolCall(
                        "call_tail_search",
                        "search_code",
                        {"query": "self._decoder.has_unconsumed_tail", "context_lines": 2},
                    )
                ]
            )
        if self.calls == 2:
            return ModelDecision(
                final_text=json.dumps(
                    {
                        "summary": (
                            "read does not check self._decoder.has_unconsumed_tail "
                            "before decoding new input."
                        ),
                        "outcome": "supported",
                        "issue_type": "buffer_order",
                        "severity": "medium",
                        "root_causes": [
                            "The read path never checks self._decoder.has_unconsumed_tail."
                        ],
                        "evidence": [
                            {
                                "path": "response.py",
                                "line": 2,
                                "finding": "New input is decoded.",
                                "snippet": "data = self._decode(data, max_length=amt)",
                            }
                        ],
                        "confidence": 0.8,
                    }
                )
            )
        self.audit_prompt_seen = "Source-claim contradiction audit" in messages[-1]["content"]
        return ModelDecision(
            final_text=json.dumps(
                {
                    "summary": "The tail guard runs before the buffer-size short circuit.",
                    "outcome": "supported",
                    "issue_type": "buffer_order",
                    "severity": "medium",
                    "root_causes": [
                        "The tail guard decodes before checking whether the decoded buffer is sufficient."
                    ],
                    "evidence": [
                        {
                            "path": "response.py",
                            "line": 1,
                            "end_line": 3,
                            "finding": "The tail decode precedes the decoded-buffer length check.",
                            "snippet": (
                                "if self._decoder and self._decoder.has_unconsumed_tail:\n"
                                "    data = self._decode(data, max_length=amt)\n"
                                "if len(self._decoded_buffer) >= amt:"
                            ),
                        }
                    ],
                    "confidence": 0.9,
                }
            )
        )


class _MissingClaimEvidenceProvider:
    name = "test-claim-evidence-coverage-audit"

    def __init__(self):
        self.calls = 0
        self.coverage_prompt_seen = False

    def next_decision(self, messages, tools):
        self.calls += 1
        if self.calls == 1:
            return ModelDecision(
                tool_calls=[
                    ToolCall(
                        "call_stream_read",
                        "read_file",
                        {"path": "response.py", "start_line": 1, "end_line": 4},
                    )
                ]
            )
        evidence = [
            {
                "path": "response.py",
                "line": 3,
                "end_line": 4,
                "finding": "stream's non-chunked loop repeatedly calls read(0).",
                "snippet": "    while self._fp:\n        data = self.read(amt=amt)",
            }
        ]
        if self.calls >= 3:
            self.coverage_prompt_seen = (
                "Claim-to-evidence coverage audit" in messages[-1]["content"]
            )
            evidence.append(
                {
                    "path": "response.py",
                    "line": 2,
                    "finding": "The chunked branch delegates amt=0 without an early return.",
                    "snippet": "    yield from self.read_chunked(amt)",
                }
            )
        return ModelDecision(
            final_text=json.dumps(
                {
                    "summary": "stream(0) can spin without an early return.",
                    "outcome": "supported",
                    "issue_type": "infinite_loop",
                    "severity": "high",
                    "root_causes": [
                        "The amt==0 early return is missing from stream() and read_chunked()."
                    ],
                    "evidence": evidence,
                    "confidence": 0.85,
                }
            )
        )


class RepoPilotAgentTests(unittest.TestCase):
    def test_offline_investigation_produces_validated_evidence_and_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "api").mkdir()
            (root / "api" / "chat.py").write_text(
                "global_session_id = 'one-session'\n"
                "task_agent = {'appointment_history': {}}\n",
                encoding="utf-8",
            )
            issue = "多个用户聊天时预约状态会互相影响"
            agent = RepoPilotAgent(
                RepoInspector(root),
                HeuristicDemoProvider(issue),
                max_tool_calls=18,
            )
            report = agent.investigate(issue)

            self.assertEqual(report.provider, "heuristic-demo")
            self.assertTrue(report.evidence)
            self.assertTrue(report.trace)
            self.assertTrue(any("global" in cause.lower() for cause in report.root_causes))
            self.assertTrue(all(item.status == "ok" for item in report.trace))
            self.assertIsNotNone(agent.last_state)
            self.assertEqual(agent.last_state.phase, InvestigationPhase.COMPLETE)

    def test_forces_final_report_after_tool_budget_is_exhausted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "api").mkdir()
            (root / "api" / "chat.py").write_text(
                "global_session_id = 'one-session'\n",
                encoding="utf-8",
            )
            provider = _ToolUntilForcedFinalizationProvider()
            agent = RepoPilotAgent(
                RepoInspector(root),
                provider,
                max_tool_calls=2,
            )

            report = agent.investigate("Sessions leak between users")

            self.assertEqual(report.issue_type, "state_isolation_defect")
            self.assertEqual(len(report.trace), 2)
            self.assertEqual(len(report.evidence), 1)
            self.assertEqual(report.confidence, 0.85)
            self.assertTrue(any("forced" in item.lower() for item in report.limitations))
            self.assertEqual(provider.requests[-1]["tools"], [])
            final_messages = provider.requests[-1]["messages"]
            self.assertIn("No more tools are available", final_messages[-1]["content"])
            self.assertTrue(
                any(
                    "tool budget is nearly exhausted" in (item.get("content") or "")
                    for item in final_messages
                )
            )
            self.assertEqual(agent.last_state.phase, InvestigationPhase.COMPLETE)

    def test_retries_forced_finalization_after_rejecting_tool_call(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app.py").write_text("value = 1\n", encoding="utf-8")
            provider = _RetriesForcedFinalizationProvider()

            report = RepoPilotAgent(
                RepoInspector(root),
                provider,
                max_tool_calls=1,
            ).investigate("Unknown component fails")

            self.assertEqual(provider.calls, 3)
            self.assertTrue(provider.saw_rejection)
            self.assertEqual(report.outcome, "insufficient_evidence")
            self.assertTrue(any("second no-tool" in item for item in report.limitations))

    def test_retries_forced_finalization_after_textual_pseudo_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app.py").write_text("value = 1\n", encoding="utf-8")
            provider = _RetriesTextualPseudoToolsProvider()

            report = RepoPilotAgent(
                RepoInspector(root),
                provider,
                max_tool_calls=1,
            ).investigate("Unknown component fails")

            self.assertEqual(provider.calls, 3)
            self.assertTrue(provider.saw_retry_prompt)
            self.assertEqual(report.outcome, "insufficient_evidence")
            self.assertTrue(any("second no-tool" in item for item in report.limitations))

    def test_batched_reserve_allows_third_no_tool_finalization_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app.py").write_text("shared_value = {}\n", encoding="utf-8")
            provider = _SucceedsOnThirdFinalizationProvider()
            agent = RepoPilotAgent(
                RepoInspector(root),
                provider,
                agent_mode="batched",
                max_model_requests=7,
            )
            state = InvestigationState(
                max_tool_calls=18,
                agent_mode="batched",
                max_model_requests=7,
                model_request_count=4,
                messages=[],
            )

            report = agent._force_final_report(
                state.messages,
                state.trace,
                state,
                limitation="Finalization reserve test.",
            )

            self.assertEqual(provider.calls, 3)
            self.assertEqual(state.model_request_count, 7)
            self.assertEqual(report.outcome, "supported")
            self.assertTrue(any("third no-tool" in item for item in report.limitations))

    def test_evidence_gate_replaces_hallucinated_snippet_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "api").mkdir()
            (root / "api" / "chat.py").write_text(
                "global_session_id = 'one-session'\n",
                encoding="utf-8",
            )
            agent = RepoPilotAgent(
                RepoInspector(root),
                _HallucinatedEvidenceProvider(),
            )

            report = agent.investigate("Sessions leak between users")

            self.assertEqual(len(report.evidence), 1)
            self.assertEqual(report.evidence[0].path, "api/chat.py")
            self.assertEqual(report.evidence[0].snippet, "global_session_id = 'one-session'")
            self.assertEqual(report.confidence, 0.75)
            self.assertTrue(any("duplicate" in item.lower() for item in report.limitations))
            self.assertTrue(any("exact repository" in item.lower() for item in report.limitations))

    def test_evidence_gate_relocates_nearby_structural_line(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "services").mkdir()
            (root / "services" / "appointment.py").write_text(
                "def get_all():\n"
                "    try:\n"
                "        return repository.get_all()\n"
                "    except Exception as exc:\n"
                "        logger.error(exc)\n"
                "        return []\n",
                encoding="utf-8",
            )
            report = RepoPilotAgent(
                RepoInspector(root),
                _NearbyEvidenceProvider(),
            ).investigate("数据库查询失败被伪装成没有数据")

            self.assertEqual(report.evidence[0].line, 6)
            self.assertEqual(report.evidence[0].snippet.strip(), "return []")
            self.assertTrue(any("relocated" in item.lower() for item in report.limitations))

    def test_evidence_gate_prefers_awaited_call_over_nearby_if_line(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "actor.py").write_text(
                "async def finalize() -> None:\n"
                "    if self.status_message is not None:\n"
                "        await self.set_status_message(self.status_message, is_terminal=True)\n",
                encoding="utf-8",
            )
            report = RepoPilotAgent(
                RepoInspector(root),
                _AwaitCallEvidenceProvider(),
            ).investigate("A terminal status failure aborts cleanup")

            self.assertEqual(report.evidence[0].line, 3)
            self.assertIn("await self.set_status_message", report.evidence[0].snippet)
            self.assertTrue(any("relocated" in item.lower() for item in report.limitations))

    def test_evidence_gate_prefers_nearby_dotted_call_over_definition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "std.py").write_text(
                "def write(s, file=None):\n"
                "    fp = file if file is not None else sys.stdout\n"
                "    fp.write(s)\n",
                encoding="utf-8",
            )
            report = RepoPilotAgent(
                RepoInspector(root),
                _OffByNearbyEvidenceProvider(),
            ).investigate("stdout can be None")

            self.assertEqual(report.evidence[0].line, 3)
            self.assertEqual(report.evidence[0].snippet.strip(), "fp.write(s)")
            self.assertTrue(any("relocated" in item.lower() for item in report.limitations))

    def test_evidence_gate_keeps_exact_grounded_mutation_line(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "multipart.py").write_text(
                "if data_end > data_start and data[data_end - 1] == 0x0D:\n"
                "    data_end -= 1\n"
                "    del_index -= 1\n"
                "return bytes(data[data_start:data_end])\n",
                encoding="utf-8",
            )
            agent = RepoPilotAgent(RepoInspector(root), _HallucinatedEvidenceProvider())
            path, source = agent.inspector.read_evidence_line("multipart.py", 1)

            line, relocated = agent._relocate_evidence_line(
                path,
                2,
                "The mutation drops a valid byte from the returned data.",
                "data_end -= 1",
                agent.inspector.read_evidence_line("multipart.py", 2)[1],
            )

            self.assertEqual(line, 2)
            self.assertEqual(
                relocated,
                agent.inspector.read_evidence_line("multipart.py", 2)[1],
            )

    def test_evidence_gate_expands_guard_with_two_supported_mutations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "multipart.py").write_text(
                "if data_end > data_start and data[data_end - 1] == 0x0D:\n"
                "    data_end -= 1\n"
                "    del_index -= 1\n"
                "return bytes(data[data_start:data_end])\n",
                encoding="utf-8",
            )
            agent = RepoPilotAgent(RepoInspector(root), _HallucinatedEvidenceProvider())
            report = InvestigationReport(
                summary="A valid byte is dropped.",
                issue_type="data_corruption",
                severity="high",
                root_causes=["The guard decrements data_end and del_index."],
                evidence=[
                    Evidence(
                        path="multipart.py",
                        line=1,
                        finding=(
                            "The guard decrements both data_end and del_index, "
                            "dropping payload data."
                        ),
                        snippet=(
                            "if data_end > data_start and "
                            "data[data_end - 1] == 0x0D:"
                        ),
                    )
                ],
            )

            agent._validate_evidence(report)

            self.assertEqual(report.evidence[0].line, 1)
            self.assertEqual(report.evidence[0].end_line, 3)
            self.assertIn("data_end -= 1", report.evidence[0].snippet)
            self.assertIn("del_index -= 1", report.evidence[0].snippet)
            self.assertTrue(
                any("bounded causal source ranges" in item for item in report.limitations)
            )

    def test_evidence_gate_clamps_explicit_range_to_six_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "flow.py").write_text(
                "\n".join(f"value_{index} = {index}" for index in range(1, 10)) + "\n",
                encoding="utf-8",
            )
            agent = RepoPilotAgent(RepoInspector(root), _HallucinatedEvidenceProvider())
            report = InvestigationReport(
                summary="A bounded flow is relevant.",
                issue_type="state_flow",
                severity="medium",
                root_causes=["The assignments form a state transition."],
                evidence=[
                    Evidence(
                        path="flow.py",
                        line=1,
                        end_line=9,
                        finding="The state is assigned repeatedly.",
                        snippet="oversized excerpt",
                    )
                ],
            )

            agent._validate_evidence(report)

            self.assertEqual(len(report.evidence), 1)
            self.assertEqual(report.evidence[0].end_line, 6)
            self.assertEqual(len(report.evidence[0].snippet.splitlines()), 6)
            self.assertTrue(any("strongest 6-line" in item for item in report.limitations))

    def test_evidence_gate_selects_claim_relevant_tail_of_oversized_range(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "response.py").write_text(
                "data = self._raw_read(amt)\n"
                "flush_decoder = amt is None\n"
                "if not data:\n"
                "    break\n"
                "while something:\n"
                "    consume()\n"
                "if other_condition:\n"
                "    prepare()\n"
                "if amt is None:\n"
                "    data = self._decode(data, decode_content, flush_decoder)\n",
                encoding="utf-8",
            )
            agent = RepoPilotAgent(RepoInspector(root), _HallucinatedEvidenceProvider())
            report = InvestigationReport(
                summary="The full read ignores an existing decoded buffer.",
                issue_type="data_loss",
                severity="medium",
                root_causes=["The amt=None branch decodes only newly read data."],
                evidence=[
                    Evidence(
                        path="response.py",
                        line=1,
                        end_line=10,
                        finding=(
                            "The if amt is None branch replaces data with "
                            "self._decode output."
                        ),
                        snippet=(
                            "data = self._raw_read(amt)\n"
                            "if amt is None:\n"
                            "    data = self._decode(data, decode_content, flush_decoder)"
                        ),
                    )
                ],
            )

            agent._validate_evidence(report)

            evidence = report.evidence[0]
            self.assertGreater(evidence.line, 1)
            self.assertEqual(evidence.end_line, 10)
            self.assertIn("if amt is None:", evidence.snippet)
            self.assertIn("self._decode", evidence.snippet)
            self.assertTrue(any("Shifted 1 oversized" in item for item in report.limitations))

    def test_evidence_gate_splits_distant_guard_and_return_into_complementary_ranges(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = (
                "if self._decoder and self._decoder.has_unconsumed_tail:\n"
                "    decoded_data = self._decode(\n"
                "        b\"\",\n"
                "        decode_content=True,\n"
                "        flush_decoder=False,\n"
                "        max_length=amt - len(self._decoded_buffer),\n"
                "    )\n"
                "    self._decoded_buffer.put(decoded_data)\n"
                "if len(self._decoded_buffer) >= amt:\n"
                "    return self._decoded_buffer.get(amt)\n"
            )
            (root / "response.py").write_text(source, encoding="utf-8")
            agent = RepoPilotAgent(RepoInspector(root), _HallucinatedEvidenceProvider())
            report = InvestigationReport(
                summary="Tail decoding precedes the buffer return.",
                issue_type="buffer_order",
                severity="high",
                root_causes=["The tail guard runs before the sufficient-buffer check."],
                evidence=[
                    Evidence(
                        path="response.py",
                        line=1,
                        end_line=10,
                        finding=(
                            "The has_unconsumed_tail guard decodes with max_length "
                            "before the decoded buffer can return amt bytes."
                        ),
                        snippet=source,
                    )
                ],
            )

            agent._validate_evidence(report)

            self.assertEqual(len(report.evidence), 2)
            combined = "\n".join(item.snippet for item in report.evidence)
            self.assertIn(
                "if self._decoder and self._decoder.has_unconsumed_tail:",
                combined,
            )
            self.assertIn("max_length=amt - len(self._decoded_buffer)", combined)
            self.assertIn("return self._decoded_buffer.get(amt)", combined)
            self.assertTrue(any("two complementary" in item for item in report.limitations))

    def test_complementary_window_uses_finding_instead_of_broad_snippet_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_lines = [
                "response.drain_conn()",
                "retries.sleep_for_retry(response)",
                'log.debug("Redirecting %s -> %s", url, redirect_location)',
                "return self.urlopen(",
                "    method,",
                "    redirect_location,",
                "    body,",
                "    headers,",
                "    retries=retries,",
                "    redirect=redirect,",
                "    assert_same_host=assert_same_host,",
                "    timeout=timeout,",
                "    pool_timeout=pool_timeout,",
                "    release_conn=release_conn,",
                "    chunked=chunked,",
                "    body_pos=body_pos,",
                "    preload_content=preload_content,",
                "    decode_content=decode_content,",
                "    **response_kw,",
            ]
            source = "\n".join(source_lines) + "\n"
            (root / "connectionpool.py").write_text(source, encoding="utf-8")
            agent = RepoPilotAgent(RepoInspector(root), _HallucinatedEvidenceProvider())
            report = InvestigationReport(
                summary="Redirect recursion reuses sensitive headers.",
                issue_type="header_leak",
                severity="high",
                root_causes=["The recursive self.urlopen call receives headers unchanged."],
                evidence=[
                    Evidence(
                        path="connectionpool.py",
                        line=1,
                        end_line=19,
                        finding=(
                            "Redirect recursion returns self.urlopen with headers unchanged; "
                            "timeout and body options are incidental."
                        ),
                        snippet=source,
                    )
                ],
            )

            agent._validate_evidence(report)

            self.assertEqual(len(report.evidence), 2)
            combined = "\n".join(item.snippet for item in report.evidence)
            self.assertIn("return self.urlopen(", combined)
            self.assertIn("headers,", combined)
            self.assertNotIn("chunked=chunked", combined)

    def test_claim_coverage_audit_flags_uncited_identifier_from_negative_root_cause(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "response.py").write_text(
                "def stream(amt):\n"
                "    yield from self.read_chunked(amt)\n"
                "    while self._fp:\n"
                "        data = self.read(amt=amt)\n",
                encoding="utf-8",
            )
            agent = RepoPilotAgent(RepoInspector(root), _HallucinatedEvidenceProvider())
            report = InvestigationReport(
                summary="stream(0) can spin.",
                issue_type="infinite_loop",
                severity="high",
                root_causes=[
                    "The amt==0 early return is missing from stream() and read_chunked()."
                ],
                evidence=[
                    Evidence(
                        path="response.py",
                        line=3,
                        end_line=4,
                        finding="stream's non-chunked path repeatedly calls read(0).",
                        snippet=(
                            "    while self._fp:\n"
                            "        data = self.read(amt=amt)"
                        ),
                    )
                ],
            )
            messages = [
                {
                    "role": "tool",
                    "name": "read_file",
                    "content": (
                        "1: def stream(amt):\n"
                        "2:     yield from self.read_chunked(amt)\n"
                        "3:     while self._fp:\n"
                        "4:         data = self.read(amt=amt)"
                    ),
                }
            ]

            prompt = agent._claim_evidence_coverage_audit_prompt(report, messages)

            self.assertIsNotNone(prompt)
            self.assertIn("read_chunked", prompt)

            report.evidence.append(
                Evidence(
                    path="response.py",
                    line=2,
                    finding="The chunked branch delegates amt=0 without an early return.",
                    snippet="    yield from self.read_chunked(amt)",
                )
            )
            self.assertIsNone(
                agent._claim_evidence_coverage_audit_prompt(report, messages)
            )

    def test_recovers_final_report_wrapped_in_json_pseudo_tool(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app.py").write_text("value = 1\n", encoding="utf-8")
            report = RepoPilotAgent(
                RepoInspector(root),
                _PseudoJsonFinalProvider(),
            ).investigate("Missing payment component")

            self.assertEqual(report.outcome, "insufficient_evidence")
            self.assertEqual(report.trace, [])
            self.assertNotIn("required JSON report schema", report.limitations)

    def test_recovers_final_report_wrapped_in_json_content_pseudo_tool(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app.py").write_text("value = 1\n", encoding="utf-8")
            report = RepoPilotAgent(
                RepoInspector(root),
                _PseudoJsonFinalProvider(argument_name="content"),
            ).investigate("Missing payment component")

            self.assertEqual(report.outcome, "insufficient_evidence")
            self.assertEqual(report.trace, [])

    def test_insufficient_evidence_outcome_withholds_diagnostic_claims(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "api").mkdir()
            (root / "api" / "chat.py").write_text(
                "global_session_id = 'one-session'\n",
                encoding="utf-8",
            )
            report = RepoPilotAgent(
                RepoInspector(root),
                _InsufficientEvidenceProvider(),
            ).investigate("Payments are charged twice")

            self.assertEqual(report.outcome, "insufficient_evidence")
            self.assertEqual(report.severity, "unknown")
            self.assertEqual(report.root_causes, [])
            self.assertEqual(report.evidence, [])
            self.assertEqual(report.confidence, 0.35)
            self.assertTrue(any("withheld" in item.lower() for item in report.limitations))

    def test_midpoint_review_prompts_model_to_stop_before_hard_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app.py").write_text(
                "\n".join(f"term_{number} = {number}" for number in range(1, 10)) + "\n",
                encoding="utf-8",
            )
            provider = _CheckpointAwareProvider()
            report = RepoPilotAgent(
                RepoInspector(root),
                provider,
                max_tool_calls=18,
            ).investigate("Missing component fails")

            self.assertEqual(report.outcome, "insufficient_evidence")
            self.assertEqual(len(report.trace), 9)
            self.assertLess(len(report.trace), 18)

    def test_repeated_no_match_searches_force_decision_after_two_verifications(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app.py").write_text("value = 1\n", encoding="utf-8")
            report = RepoPilotAgent(
                RepoInspector(root),
                _IgnoresNoMatchWarningsProvider(),
                max_tool_calls=18,
            ).investigate("Missing payment gateway")

            self.assertEqual(report.outcome, "insufficient_evidence")
            self.assertEqual(len(report.trace), 7)
            self.assertTrue(any("no-match" in item.lower() for item in report.limitations))

    def test_three_no_match_searches_trigger_negative_evidence_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app.py").write_text("value = 1\n", encoding="utf-8")
            provider = _NegativeEvidenceAwareProvider()
            report = RepoPilotAgent(
                RepoInspector(root),
                provider,
                max_tool_calls=18,
            ).investigate("Missing payment gateway")

            self.assertEqual(report.outcome, "insufficient_evidence")
            self.assertEqual(len(report.trace), 3)
            self.assertTrue(provider.calls <= 4)

    def test_positive_evidence_checkpoint_stops_unrelated_browsing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app.py").write_text(
                "global_session_id = 'shared'\ntask_agent = {}\n",
                encoding="utf-8",
            )
            report = RepoPilotAgent(
                RepoInspector(root),
                _PositiveEvidenceAwareProvider(),
                max_tool_calls=18,
            ).investigate("Sessions leak")

            self.assertEqual(report.outcome, "supported")
            self.assertEqual(len(report.trace), 3)
            self.assertEqual(len(report.evidence), 1)

    def test_duplicate_tool_calls_are_suppressed_without_reexecution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app.py").write_text("value = 1\n", encoding="utf-8")
            inspector = RepoInspector(root)
            provider = _DuplicateThenFinalProvider()
            with patch.object(inspector, "execute", wraps=inspector.execute) as execute:
                report = RepoPilotAgent(inspector, provider).investigate("Unknown issue")

            self.assertEqual(report.outcome, "insufficient_evidence")
            self.assertEqual(len(report.trace), 3)
            self.assertEqual(execute.call_count, 1)
            self.assertIn("duplicate", report.trace[1].result_summary.lower())
            self.assertIn("duplicate", report.trace[2].result_summary.lower())

    def test_final_report_revises_when_latest_focused_discovery_is_omitted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pager.py").write_text(
                "def _nullpager(stream):\n    yield stream\n",
                encoding="utf-8",
            )
            provider = _OmitsLatestFocusedDiscoveryProvider()
            report = RepoPilotAgent(RepoInspector(root), provider).investigate(
                "Borrowed pager output is closed"
            )

            self.assertEqual(provider.calls, 4)
            self.assertTrue(provider.audit_prompt_seen)
            self.assertIn("_nullpager", report.summary)
            self.assertTrue(any("coverage audit" in item for item in report.limitations))

    def test_final_report_revises_negative_claim_that_conflicts_with_visible_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "response.py").write_text(
                "if self._decoder and self._decoder.has_unconsumed_tail:\n"
                "    data = self._decode(data, max_length=amt)\n"
                "if len(self._decoded_buffer) >= amt:\n"
                "    return self._decoded_buffer.get(amt)\n",
                encoding="utf-8",
            )
            provider = _ContradictsVisibleSourceProvider()
            report = RepoPilotAgent(RepoInspector(root), provider).investigate(
                "The second Brotli read over-decompresses its tail"
            )

            self.assertEqual(provider.calls, 3)
            self.assertTrue(provider.audit_prompt_seen)
            self.assertIn("before checking", report.root_causes[0])
            self.assertEqual(report.evidence[0].line, 1)
            self.assertEqual(report.evidence[0].end_line, 3)
            self.assertTrue(any("contradiction audit" in item for item in report.limitations))

    def test_forced_batch_finalization_preserves_one_request_for_contradiction_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "response.py").write_text(
                "if self._decoder and self._decoder.has_unconsumed_tail:\n"
                "    data = self._decode(data, max_length=amt)\n"
                "if len(self._decoded_buffer) >= amt:\n",
                encoding="utf-8",
            )
            provider = _ContradictsVisibleSourceProvider()
            provider.calls = 1
            agent = RepoPilotAgent(RepoInspector(root), provider)
            state = InvestigationState(
                max_tool_calls=18,
                max_model_requests=2,
                messages=[
                    {
                        "role": "tool",
                        "name": "search_code",
                        "content": (
                            "1: if self._decoder and "
                            "self._decoder.has_unconsumed_tail:"
                        ),
                    }
                ],
            )

            report = agent._force_final_report(
                state.messages,
                state.trace,
                state,
                limitation="Batched finalization test.",
            )

            self.assertEqual(state.model_request_count, 2)
            self.assertTrue(provider.audit_prompt_seen)
            self.assertIn("before checking", report.root_causes[0])

    def test_claim_coverage_reuses_single_existing_final_audit_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "response.py").write_text(
                "def stream(amt):\n"
                "    yield from self.read_chunked(amt)\n"
                "    while self._fp:\n"
                "        data = self.read(amt=amt)\n",
                encoding="utf-8",
            )
            provider = _MissingClaimEvidenceProvider()

            report = RepoPilotAgent(RepoInspector(root), provider).investigate(
                "stream(amt=0) can loop forever"
            )

            self.assertEqual(provider.calls, 3)
            self.assertTrue(provider.coverage_prompt_seen)
            self.assertTrue(
                any("read_chunked" in item.snippet for item in report.evidence)
            )


if __name__ == "__main__":
    unittest.main()
