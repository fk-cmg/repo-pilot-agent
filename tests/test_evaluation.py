from pathlib import Path
import tempfile
import unittest

from repopilot.evaluation import (
    CaseScore,
    EvaluationCase,
    load_dataset,
    rescore_saved_evaluation,
    run_evaluation,
    score_report,
    summarize_results,
)
from repopilot.models import (
    Evidence,
    InvestigationReport,
    ModelRequestEvent,
    TraceEntry,
    summarize_model_usage,
)
from repopilot.providers import (
    HeuristicDemoProvider,
    ModelAPIError,
    ProviderConfigurationError,
)
from repopilot.eval_cli import build_parser
from repopilot.rescore_cli import (
    _dataset_derives_from,
    build_parser as build_rescore_parser,
)


class EvaluationTests(unittest.TestCase):
    def test_evidence_end_line_is_optional_and_backward_compatible(self):
        single = Evidence.from_dict(
            {"path": "app.py", "line": 2, "finding": "single", "snippet": "x = 1"}
        )
        ranged = Evidence.from_dict(
            {
                "path": "app.py",
                "line": 2,
                "end_line": 4,
                "finding": "range",
                "snippet": "x = 1\ny = 2\nz = 3",
            }
        )

        self.assertIsNone(single.end_line)
        self.assertEqual(ranged.end_line, 4)

    def test_werkzeug_holdout_has_ten_resolvable_frozen_cases(self):
        project_root = Path(__file__).resolve().parents[1]
        dataset_name, cases = load_dataset(
            project_root / "evaluations" / "werkzeug-3.1.4-github-holdout-v1.json"
        )

        self.assertEqual(dataset_name, "werkzeug-3.1.4-github-holdout-v1")
        self.assertEqual(len(cases), 10)
        self.assertEqual(
            sum(case.expected_outcome == "supported" for case in cases),
            8,
        )
        self.assertEqual(
            sum(case.expected_outcome == "insufficient_evidence" for case in cases),
            2,
        )
        self.assertTrue(all(case.repo.name == "werkzeug-3.1.4" for case in cases))

    def test_urllib3_causal_range_holdout_is_frozen_and_resolvable(self):
        project_root = Path(__file__).resolve().parents[1]
        dataset_name, cases = load_dataset(
            project_root / "evaluations" / "urllib3-2.6.3-causal-ranges-v1.json"
        )

        self.assertEqual(dataset_name, "urllib3-2.6.3-causal-ranges-v1")
        self.assertEqual(len(cases), 9)
        self.assertEqual(
            sum(case.expected_outcome == "supported" for case in cases),
            7,
        )
        self.assertEqual(
            sum(case.expected_outcome == "insufficient_evidence" for case in cases),
            2,
        )
        self.assertTrue(all(case.repo.name == "urllib3-2.6.3" for case in cases))

    def test_urllib3_v2_adds_only_audited_alternative_evidence_chains(self):
        project_root = Path(__file__).resolve().parents[1]
        _, v1_cases = load_dataset(
            project_root / "evaluations" / "urllib3-2.6.3-causal-ranges-v1.json"
        )
        dataset_name, v2_cases = load_dataset(
            project_root / "evaluations" / "urllib3-2.6.3-causal-ranges-v2.json"
        )

        self.assertEqual(dataset_name, "urllib3-2.6.3-causal-ranges-v2")
        self.assertEqual(len(v2_cases), len(v1_cases))

        v1_by_id = {case.case_id: case for case in v1_cases}
        v2_by_id = {case.case_id: case for case in v2_cases}
        audited_ids = {
            "urllib3-stream-amt-zero-infinite-loop",
            "urllib3-proxy-low-level-redirect-forwards-sensitive-headers",
        }

        for case_id, v1_case in v1_by_id.items():
            v2_case = v2_by_id[case_id]
            self.assertEqual(v2_case.expected_paths, v1_case.expected_paths)
            self.assertEqual(
                v2_case.expected_evidence_terms,
                v1_case.expected_evidence_terms,
            )
            if case_id not in audited_ids:
                self.assertEqual(
                    v2_case.acceptable_evidence_term_sets,
                    v1_case.acceptable_evidence_term_sets,
                )

        self.assertGreater(
            len(
                v2_by_id[
                    "urllib3-stream-amt-zero-infinite-loop"
                ].acceptable_evidence_term_sets
            ),
            len(
                v1_by_id[
                    "urllib3-stream-amt-zero-infinite-loop"
                ].acceptable_evidence_term_sets
            ),
        )

        self.assertTrue(
            _dataset_derives_from(
                project_root / "evaluations" / "urllib3-2.6.3-causal-ranges-v2.json",
                "urllib3-2.6.3-causal-ranges-v1",
            )
        )
        self.assertFalse(
            _dataset_derives_from(
                project_root / "evaluations" / "urllib3-2.6.3-causal-ranges-v2.json",
                "some-unrelated-dataset",
            )
        )
        self.assertGreater(
            len(
                v2_by_id[
                    "urllib3-proxy-low-level-redirect-forwards-sensitive-headers"
                ].acceptable_evidence_term_sets
            ),
            len(
                v1_by_id[
                    "urllib3-proxy-low-level-redirect-forwards-sensitive-headers"
                ].acceptable_evidence_term_sets
            ),
        )

    def test_provider_configuration_error_stops_after_first_case(self):
        cases = [
            EvaluationCase(
                case_id=f"case-{index}",
                repo=Path("."),
                issue="investigate",
                expected_paths=[],
                expected_evidence_terms=[],
            )
            for index in range(2)
        ]
        checkpoints = []

        def invalid_provider(unused):
            raise ProviderConfigurationError("invalid base URL")

        with self.assertRaisesRegex(ProviderConfigurationError, "invalid base URL"):
            run_evaluation(
                "bad-config",
                cases,
                "openai-compatible",
                invalid_provider,
                on_case_complete=lambda results: checkpoints.append(list(results)),
            )

        self.assertEqual(len(checkpoints), 1)
        self.assertEqual(len(checkpoints[0]), 1)
        self.assertIn("invalid base URL", checkpoints[0][0].error)

    def test_global_authentication_error_stops_after_first_case(self):
        class AuthenticationFailureProvider:
            name = "auth-failure"

            def __init__(self):
                self.request_events = [
                    ModelRequestEvent(
                        model="model",
                        status="error",
                        duration_ms=1,
                        error="HTTP 401",
                    )
                ]

            def next_decision(self, messages, tools):
                raise ModelAPIError(401, "invalid key")

        cases = [
            EvaluationCase(
                case_id=f"case-{index}",
                repo=Path("."),
                issue="investigate",
                expected_paths=[],
                expected_evidence_terms=[],
            )
            for index in range(2)
        ]
        checkpoints = []

        with self.assertRaisesRegex(ModelAPIError, "HTTP 401"):
            run_evaluation(
                "auth",
                cases,
                "auth-failure",
                lambda unused: AuthenticationFailureProvider(),
                on_case_complete=lambda results: checkpoints.append(list(results)),
            )

        self.assertEqual(len(checkpoints), 1)
        self.assertEqual(len(checkpoints[0]), 1)
        self.assertIn("invalid key", checkpoints[0][0].error)
    def test_failed_case_preserves_model_request_telemetry(self):
        class FailingProvider:
            name = "failing-provider"
            input_price_per_million = 2.0
            output_price_per_million = 8.0
            cached_input_price_per_million = None
            price_currency = "CNY"

            def __init__(self):
                self.request_events = [
                    ModelRequestEvent(
                        model="tool-model",
                        status="error",
                        duration_ms=20,
                        attempts=2,
                        retries=1,
                        error="timeout",
                    )
                ]

            def next_decision(self, messages, tools):
                raise RuntimeError("timeout")

        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            case = EvaluationCase(
                case_id="provider-timeout",
                repo=repo,
                issue="investigate",
                expected_paths=[],
                expected_evidence_terms=[],
            )

            summary = run_evaluation(
                "failure-telemetry",
                [case],
                "failing-provider",
                lambda unused: FailingProvider(),
            )

            self.assertEqual(summary.model_requests, 1)
            self.assertEqual(summary.failed_model_requests, 1)
            self.assertEqual(summary.model_retries, 1)
            self.assertEqual(
                summary.cases[0].report["model_requests"][0]["status"],
                "error",
            )

    def test_eval_cli_accepts_repeated_case_ids(self):
        args = build_parser().parse_args(
            [
                "--dataset",
                "cases.json",
                "--case-id",
                "one",
                "--case-id",
                "two",
            ]
        )

        self.assertEqual(args.case_ids, ["one", "two"])

    def test_eval_cli_accepts_repository_override(self):
        args = build_parser().parse_args(
            ["--dataset", "cases.json", "--repo-root", "external/repo"]
        )

        self.assertEqual(args.repo_root, "external/repo")

    def test_rescore_cli_requires_only_dataset_and_saved_report(self):
        args = build_rescore_parser().parse_args(
            ["--dataset", "cases.json", "--input", "old-report.json"]
        )

        self.assertEqual(args.dataset, "cases.json")
        self.assertEqual(args.input, "old-report.json")

    def test_rescore_cli_accepts_bounded_evidence_rehydration(self):
        args = build_rescore_parser().parse_args(
            [
                "--dataset",
                "cases.json",
                "--input",
                "old-report.json",
                "--rehydrate-evidence-ranges",
            ]
        )

        self.assertTrue(args.rehydrate_evidence_ranges)

    def test_eval_cli_accepts_api_resilience_settings(self):
        args = build_parser().parse_args(
            [
                "--dataset",
                "cases.json",
                "--request-timeout",
                "180",
                "--api-retries",
                "1",
                "--input-price-per-million",
                "2.0",
                "--output-price-per-million",
                "8.0",
                "--price-currency",
                "CNY",
            ]
        )

        self.assertEqual(args.request_timeout, 180)
        self.assertEqual(args.api_retries, 1)
        self.assertEqual(args.input_price_per_million, 2.0)
        self.assertEqual(args.output_price_per_million, 8.0)
        self.assertEqual(args.price_currency, "CNY")

    def test_eval_cli_accepts_batched_cost_budgets(self):
        args = build_parser().parse_args(
            [
                "--dataset", "cases.json",
                "--agent-mode", "batched",
                "--max-model-requests", "5",
                "--max-uncached-prompt-tokens", "30000",
            ]
        )

        self.assertEqual(args.agent_mode, "batched")
        self.assertEqual(args.max_model_requests, 5)
        self.assertEqual(args.max_uncached_prompt_tokens, 30000)

    def test_score_report_measures_paths_terms_and_budget(self):
        case = EvaluationCase(
            case_id="session-leak",
            repo=Path("."),
            issue="sessions leak",
            expected_paths=["api/chat.py"],
            expected_evidence_terms=["global_session_id", "task_agent"],
            max_tool_calls=2,
        )
        report = InvestigationReport(
            summary="Found shared state.",
            issue_type="state_defect",
            severity="high",
            root_causes=["A global session is shared."],
            evidence=[
                Evidence(
                    path="api/chat.py",
                    line=4,
                    finding="Global state is reused.",
                    snippet="global_session_id = 'x'; task_agent = Agent()",
                )
            ],
            recommended_tests=["Run two sessions concurrently."],
            recommended_fix=["Key state by thread_id."],
            trace=[
                TraceEntry(1, "search_code", {"query": "session"}, "ok", 4),
                TraceEntry(2, "read_file", {"path": "api/chat.py"}, "ok", 2),
            ],
        )
        report.model_requests = [
            ModelRequestEvent(
                model="tool-model",
                status="success",
                duration_ms=5,
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
            )
        ]
        report.model_usage = summarize_model_usage(
            report.model_requests,
            input_price_per_million=2.0,
            output_price_per_million=8.0,
            currency="CNY",
        )

        score = score_report(case, report, duration_ms=10)

        self.assertTrue(score.passed)
        self.assertEqual(score.path_recall, 1.0)
        self.assertEqual(score.term_recall, 1.0)
        self.assertTrue(score.within_budget)
        summary = summarize_results("tiny", "tool-model", [score])
        self.assertEqual(summary.model_requests, 1)
        self.assertEqual(summary.total_tokens, 120)
        self.assertEqual(summary.cost_currency, "CNY")
        self.assertIsNotNone(summary.estimated_cost)

    def test_score_report_accepts_independently_frozen_alternative_evidence_chain(self):
        case = EvaluationCase(
            case_id="borrowed-stream",
            repo=Path("."),
            issue="borrowed stream closes",
            expected_paths=["src/pager.py"],
            expected_evidence_terms=["_nullpager", "yield stream"],
            acceptable_evidence_term_sets=[
                ["MaybeStripAnsi(stream.buffer", "io.TextIOWrapper"]
            ],
            min_term_recall=1.0,
        )
        report = InvestigationReport(
            summary="A borrowed buffer is given to a wrapper that owns it.",
            issue_type="resource_lifecycle",
            severity="high",
            root_causes=["MaybeStripAnsi is an io.TextIOWrapper."],
            evidence=[
                Evidence(
                    path="src/pager.py",
                    line=10,
                    finding="The wrapper takes ownership of the borrowed buffer.",
                    snippet="MaybeStripAnsi(stream.buffer, encoding='utf-8')",
                )
            ],
            recommended_tests=["Assert the borrowed stream remains open."],
            recommended_fix=["Use a non-closing proxy."],
        )

        score = score_report(case, report, duration_ms=1)

        self.assertTrue(score.passed)
        self.assertEqual(score.term_recall, 1.0)
        self.assertEqual(
            score.matched_terms,
            ["MaybeStripAnsi(stream.buffer", "io.TextIOWrapper"],
        )
        self.assertEqual(score.missing_terms, [])

    def test_rescore_saved_evaluation_preserves_trace_and_uses_no_provider(self):
        case = EvaluationCase(
            case_id="saved",
            repo=Path("."),
            issue="saved issue",
            expected_paths=["src/code.py"],
            expected_evidence_terms=["broken_call"],
            min_term_recall=1.0,
        )
        report = InvestigationReport(
            summary="Found the defect.",
            issue_type="bug",
            severity="high",
            root_causes=["broken_call owns a borrowed resource."],
            evidence=[Evidence("src/code.py", 4, "broken_call closes it")],
            recommended_tests=["Reproduce it."],
            recommended_fix=["Do not close borrowed resources."],
            trace=[TraceEntry(1, "read_file", {"path": "src/code.py"}, "ok", 2)],
            provider="saved-provider",
        )
        saved = {
            "provider": "saved-provider",
            "agent_mode": "react",
            "context_mode": "full",
            "cases": [
                {
                    "case_id": "saved",
                    "duration_ms": 12,
                    "report": report.to_dict(),
                }
            ],
        }

        summary = rescore_saved_evaluation("saved-dataset", [case], saved)

        self.assertEqual(summary.passed_cases, 1)
        self.assertEqual(summary.cases[0].tool_calls, 1)
        self.assertEqual(summary.cases[0].report["provider"], "saved-provider")
        self.assertEqual(summary.model_requests, 0)

    def test_dataset_loader_rejects_empty_alternative_evidence_chain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "repo").mkdir()
            dataset = root / "cases.json"
            dataset.write_text(
                """
                {
                  "cases": [{
                    "id": "one",
                    "repo": "repo",
                    "issue": "something broke",
                    "expected_paths": [],
                    "expected_evidence_terms": ["primary"],
                    "acceptable_evidence_term_sets": [[]]
                  }]
                }
                """,
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "must not be empty"):
                load_dataset(dataset)

    def test_insufficient_evidence_case_penalizes_forced_diagnosis(self):
        case = EvaluationCase(
            case_id="missing-frontend",
            repo=Path("."),
            issue="find a css bug",
            expected_paths=[],
            expected_evidence_terms=[],
            expected_outcome="insufficient_evidence",
            max_evidence=0,
            max_confidence=0.35,
        )
        report = InvestigationReport(
            summary="I found a backend issue.",
            issue_type="bug",
            severity="high",
            root_causes=["Unrelated backend global state."],
            evidence=[Evidence("api/chat.py", 1, "Unrelated code")],
            confidence=0.8,
        )

        score = score_report(case, report, duration_ms=1)

        self.assertFalse(score.passed)
        self.assertFalse(score.outcome_correct)

    def test_dataset_loader_resolves_repositories_relative_to_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "repo").mkdir()
            dataset = root / "cases.json"
            dataset.write_text(
                """
                {
                  "name": "tiny",
                  "cases": [{
                    "id": "one",
                    "repo": "repo",
                    "issue": "something broke",
                    "expected_paths": [],
                    "expected_evidence_terms": []
                  }]
                }
                """,
                encoding="utf-8",
            )

            name, cases = load_dataset(dataset)

            self.assertEqual(name, "tiny")
            self.assertEqual(cases[0].repo, (root / "repo").resolve())

    def test_dataset_loader_can_override_all_repository_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            external_repo = root / "real-repo"
            external_repo.mkdir()
            dataset = root / "cases.json"
            dataset.write_text(
                """
                {
                  "name": "portable",
                  "cases": [{
                    "id": "one",
                    "repo": "requires-repo-root",
                    "issue": "something broke",
                    "expected_paths": [],
                    "expected_evidence_terms": []
                  }]
                }
                """,
                encoding="utf-8",
            )

            name, cases = load_dataset(dataset, repo_override=external_repo)

            self.assertEqual(name, "portable")
            self.assertEqual(cases[0].repo, external_repo.resolve())

    def test_run_evaluation_checkpoints_and_skips_resumed_case(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            (repo / "chat.py").write_text(
                "global_session_id = 'shared'\n",
                encoding="utf-8",
            )
            issue = "用户会话状态串线"
            cases = [
                EvaluationCase(
                    case_id=case_id,
                    repo=repo,
                    issue=issue,
                    expected_paths=["chat.py"],
                    expected_evidence_terms=["global_session_id"],
                )
                for case_id in ("already-complete", "new-case")
            ]
            existing = CaseScore(
                case_id="already-complete",
                passed=True,
                expected_outcome="supported",
                outcome_correct=True,
                quality_score=1.0,
                path_recall=1.0,
                term_recall=1.0,
                report_completeness=1.0,
                tool_error_rate=0.0,
                tool_calls=1,
                within_budget=True,
                evidence_count=1,
                matched_paths=["chat.py"],
                missing_paths=[],
                matched_terms=["global_session_id"],
                missing_terms=[],
                duration_ms=1,
                report={},
            )
            checkpoints = []

            summary = run_evaluation(
                "resume-test",
                cases,
                "heuristic-demo",
                lambda case: HeuristicDemoProvider(case.issue),
                initial_results=[existing],
                on_case_complete=lambda results: checkpoints.append(list(results)),
            )

            self.assertEqual(summary.total_cases, 2)
            self.assertEqual(
                [item.case_id for item in summary.cases],
                ["already-complete", "new-case"],
            )
            self.assertEqual(len(checkpoints), 1)
            self.assertEqual(len(checkpoints[0]), 2)


if __name__ == "__main__":
    unittest.main()
