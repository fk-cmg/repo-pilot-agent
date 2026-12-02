import json
import unittest

from repopilot.models import TraceEntry
from repopilot.state import InvestigationPhase, InvestigationState


class InvestigationStateTests(unittest.TestCase):
    def test_tracks_focused_discovery_and_round_trips(self):
        state = InvestigationState(
            max_tool_calls=18,
            agent_mode="batched",
            context_mode="sliding",
            recent_tool_groups=3,
            max_model_requests=6,
            max_uncached_prompt_tokens=45000,
            model_request_count=3,
            uncached_prompt_tokens=12345,
            negative_evidence_review_sent=True,
            messages=[{"role": "user", "content": "Investigate pager ownership"}],
        )

        step = state.begin_tool_call()
        self.assertIsNone(state.register_signature("search_code:pager"))
        state.observe_search(
            {
                "query": "def _nullpager",
                "matches": [{"path": "src/click/_termui_impl.py", "line": 424}],
            },
            {"query": "def _nullpager"},
        )
        state.trace.append(
            TraceEntry(
                step=step,
                tool="search_code",
                arguments={"query": "def _nullpager"},
                status="ok",
                duration_ms=3,
            )
        )
        state.begin_tool_call()
        state.observe_read({"path": "src/click/_termui_impl.py"})
        state.phase = InvestigationPhase.VERIFY

        payload = json.loads(json.dumps(state.to_dict()))
        restored = InvestigationState.from_dict(payload)

        self.assertEqual(restored.phase, InvestigationPhase.VERIFY)
        self.assertEqual(restored.tool_call_count, 2)
        self.assertEqual(restored.remaining_tool_calls, 16)
        self.assertEqual(restored.context_mode, "sliding")
        self.assertEqual(restored.agent_mode, "batched")
        self.assertEqual(restored.max_model_requests, 6)
        self.assertEqual(restored.max_uncached_prompt_tokens, 45000)
        self.assertEqual(restored.model_request_count, 3)
        self.assertEqual(restored.uncached_prompt_tokens, 12345)
        self.assertEqual(restored.recent_tool_groups, 3)
        self.assertTrue(restored.negative_evidence_review_sent)
        self.assertEqual(restored.positive_searches, 1)
        self.assertEqual(restored.read_paths, {"src/click/_termui_impl.py"})
        self.assertEqual(
            restored.focused_discovery_tuple(),
            ("def _nullpager", "src/click/_termui_impl.py"),
        )
        self.assertEqual(restored.trace[0].tool, "search_code")

    def test_duplicate_signature_records_original_step(self):
        state = InvestigationState(max_tool_calls=4)

        state.begin_tool_call()
        self.assertIsNone(state.register_signature("read_file:app.py"))
        state.begin_tool_call()
        duplicate_of = state.register_signature("read_file:app.py")

        self.assertEqual(duplicate_of, 1)
        self.assertEqual(state.duplicate_calls, 1)


if __name__ == "__main__":
    unittest.main()
