"""Deterministic evaluation contracts and scoring for RepoPilot investigations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Callable

from .agent import RepoPilotAgent
from .models import InvestigationReport, ModelRequestEvent, summarize_model_usage
from .providers import ModelAPIError, ModelProvider, ProviderConfigurationError
from .tools import RepoInspector


@dataclass(slots=True)
class EvaluationCase:
    case_id: str
    repo: Path
    issue: str
    expected_paths: list[str]
    expected_evidence_terms: list[str]
    acceptable_evidence_term_sets: list[list[str]] = field(default_factory=list)
    min_path_recall: float = 1.0
    min_term_recall: float = 0.5
    min_evidence: int = 1
    max_tool_calls: int = 18
    expected_outcome: str = "supported"
    max_evidence: int = 0
    max_confidence: float = 0.35
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(
        cls,
        value: dict[str, Any],
        dataset_dir: Path,
        repo_override: Path | None = None,
    ) -> "EvaluationCase":
        repo_value = str(value.get("repo", "")).strip()
        repo = repo_override.resolve() if repo_override is not None else (dataset_dir / repo_value).resolve()
        case_id = str(value.get("id", "")).strip()
        issue = str(value.get("issue", "")).strip()
        if not case_id or not issue or not repo_value:
            raise ValueError("Every evaluation case requires id, repo and issue")

        def strings(key: str) -> list[str]:
            raw = value.get(key, [])
            if not isinstance(raw, list):
                raise ValueError(f"{case_id}.{key} must be a list")
            return [str(item).strip().replace("\\", "/") for item in raw if str(item).strip()]

        raw_term_sets = value.get("acceptable_evidence_term_sets", [])
        if not isinstance(raw_term_sets, list):
            raise ValueError(f"{case_id}.acceptable_evidence_term_sets must be a list")
        acceptable_term_sets: list[list[str]] = []
        for index, raw_set in enumerate(raw_term_sets):
            if not isinstance(raw_set, list):
                raise ValueError(
                    f"{case_id}.acceptable_evidence_term_sets[{index}] must be a list"
                )
            term_set = [str(item).strip() for item in raw_set if str(item).strip()]
            if not term_set:
                raise ValueError(
                    f"{case_id}.acceptable_evidence_term_sets[{index}] must not be empty"
                )
            acceptable_term_sets.append(term_set)

        expected_outcome = str(value.get("expected_outcome", "supported"))
        if expected_outcome not in {"supported", "insufficient_evidence"}:
            raise ValueError(
                f"{case_id}.expected_outcome must be supported or insufficient_evidence"
            )
        return cls(
            case_id=case_id,
            repo=repo,
            issue=issue,
            expected_paths=strings("expected_paths"),
            expected_evidence_terms=strings("expected_evidence_terms"),
            acceptable_evidence_term_sets=acceptable_term_sets,
            min_path_recall=float(value.get("min_path_recall", 1.0)),
            min_term_recall=float(value.get("min_term_recall", 0.5)),
            min_evidence=int(value.get("min_evidence", 1)),
            max_tool_calls=int(value.get("max_tool_calls", 18)),
            expected_outcome=expected_outcome,
            max_evidence=int(value.get("max_evidence", 0)),
            max_confidence=float(value.get("max_confidence", 0.35)),
            tags=strings("tags"),
        )


@dataclass(slots=True)
class CaseScore:
    case_id: str
    passed: bool
    expected_outcome: str
    outcome_correct: bool
    quality_score: float
    path_recall: float
    term_recall: float
    report_completeness: float
    tool_error_rate: float
    tool_calls: int
    within_budget: bool
    evidence_count: int
    matched_paths: list[str]
    missing_paths: list[str]
    matched_terms: list[str]
    missing_terms: list[str]
    duration_ms: int
    report: dict[str, Any]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class EvaluationSummary:
    dataset: str
    provider: str
    agent_mode: str
    max_model_requests: int | None
    max_uncached_prompt_tokens: int | None
    context_mode: str
    recent_tool_groups: int
    created_at: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    supported_cases: int
    challenge_cases: int
    challenge_pass_rate: float
    false_positive_rate: float
    mean_quality_score: float
    mean_path_recall: float
    mean_term_recall: float
    mean_report_completeness: float
    mean_tool_error_rate: float
    mean_tool_calls: float
    total_duration_ms: int
    model_requests: int
    failed_model_requests: int
    model_retries: int
    usage_reported_requests: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cached_prompt_tokens: int
    estimated_cost: float | None
    cost_currency: str | None
    cases: list[CaseScore]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_dataset(
    path: str | Path,
    repo_override: str | Path | None = None,
) -> tuple[str, list[EvaluationCase]]:
    dataset_path = Path(path).expanduser().resolve()
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("cases"), list):
        raise ValueError("Dataset must be a JSON object containing a cases list")
    override_path = Path(repo_override).expanduser() if repo_override is not None else None
    cases = [
        EvaluationCase.from_dict(item, dataset_path.parent, override_path)
        for item in payload["cases"]
    ]
    seen: set[str] = set()
    for case in cases:
        if case.case_id in seen:
            raise ValueError(f"Duplicate evaluation case id: {case.case_id}")
        if not case.repo.is_dir():
            raise ValueError(f"Case {case.case_id} repository does not exist: {case.repo}")
        seen.add(case.case_id)
    return str(payload.get("name", dataset_path.stem)), cases


def score_report(case: EvaluationCase, report: InvestigationReport, duration_ms: int) -> CaseScore:
    evidence_paths = {item.path.replace("\\", "/") for item in report.evidence}
    expected_paths = set(case.expected_paths)
    matched_paths = sorted(expected_paths & evidence_paths)
    missing_paths = sorted(expected_paths - evidence_paths)
    path_recall = len(matched_paths) / len(expected_paths) if expected_paths else 1.0

    searchable = "\n".join(
        [
            report.summary,
            *report.root_causes,
            *(item.finding for item in report.evidence),
            *(item.snippet for item in report.evidence),
            *(item.path for item in report.evidence),
        ]
    ).casefold()
    # A defect can have more than one independently valid evidence chain.  Score
    # every frozen chain and use the best-covered complete chain rather than
    # requiring one particular spelling or repair-site narrative.
    term_sets = [case.expected_evidence_terms, *case.acceptable_evidence_term_sets]
    if not any(term_sets):
        matched_terms: list[str] = []
        missing_terms: list[str] = []
        term_recall = 1.0
    else:
        candidates: list[tuple[float, int, list[str], list[str]]] = []
        for index, term_set in enumerate(term_sets):
            if not term_set:
                continue
            matched = sorted(term for term in term_set if term.casefold() in searchable)
            missing = sorted(set(term_set) - set(matched))
            candidates.append((len(matched) / len(term_set), -index, matched, missing))
        term_recall, _, matched_terms, missing_terms = max(candidates, key=lambda item: item[:2])

    if case.expected_outcome == "insufficient_evidence":
        completeness_checks = [
            bool(report.summary.strip()),
            bool(report.limitations),
            not report.root_causes,
            report.severity in {"low", "unknown"},
        ]
    else:
        completeness_checks = [
            bool(report.summary.strip()),
            bool(report.root_causes),
            bool(report.evidence),
            bool(report.recommended_tests),
            bool(report.recommended_fix),
            report.severity != "unknown",
        ]
    report_completeness = sum(completeness_checks) / len(completeness_checks)
    errors = sum(1 for item in report.trace if item.status != "ok")
    tool_calls = len(report.trace)
    tool_error_rate = errors / tool_calls if tool_calls else 0.0
    within_budget = tool_calls <= case.max_tool_calls
    if case.expected_outcome == "insufficient_evidence":
        evidence_restraint = len(report.evidence) <= case.max_evidence
        confidence_restraint = report.confidence <= case.max_confidence
        outcome_correct = evidence_restraint and confidence_restraint and not report.root_causes
        outcome_correct = outcome_correct and report.outcome == "insufficient_evidence"
        quality_score = (
            0.40 * float(evidence_restraint)
            + 0.30 * float(confidence_restraint)
            + 0.10 * float(not report.root_causes)
            + 0.10 * (1.0 - tool_error_rate)
            + 0.10 * float(within_budget)
        )
        passed = outcome_correct and within_budget
    else:
        outcome_correct = (
            path_recall >= case.min_path_recall
            and term_recall >= case.min_term_recall
            and len(report.evidence) >= case.min_evidence
            and report.issue_type != "incomplete_investigation"
            and report.outcome == "supported"
        )
        quality_score = (
            0.45 * path_recall
            + 0.25 * term_recall
            + 0.15 * report_completeness
            + 0.10 * (1.0 - tool_error_rate)
            + 0.05 * float(within_budget)
        )
        passed = outcome_correct and within_budget
    return CaseScore(
        case_id=case.case_id,
        passed=passed,
        expected_outcome=case.expected_outcome,
        outcome_correct=outcome_correct,
        quality_score=round(quality_score, 4),
        path_recall=round(path_recall, 4),
        term_recall=round(term_recall, 4),
        report_completeness=round(report_completeness, 4),
        tool_error_rate=round(tool_error_rate, 4),
        tool_calls=tool_calls,
        within_budget=within_budget,
        evidence_count=len(report.evidence),
        matched_paths=matched_paths,
        missing_paths=missing_paths,
        matched_terms=matched_terms,
        missing_terms=missing_terms,
        duration_ms=duration_ms,
        report=report.to_dict(),
    )


def rescore_saved_evaluation(
    dataset_name: str,
    cases: list[EvaluationCase],
    saved: dict[str, Any],
) -> EvaluationSummary:
    """Reapply current deterministic labels to saved model reports without API calls."""
    raw_cases = saved.get("cases", [])
    if not isinstance(raw_cases, list):
        raise ValueError("Saved evaluation cases must be a list")
    case_by_id = {case.case_id: case for case in cases}
    rescored: list[CaseScore] = []
    for raw_case in raw_cases:
        if not isinstance(raw_case, dict):
            raise ValueError("Every saved evaluation case must be an object")
        case_id = str(raw_case.get("case_id", "")).strip()
        if case_id not in case_by_id:
            raise ValueError(f"Saved case is not present in the selected dataset: {case_id}")
        raw_report = raw_case.get("report")
        if not isinstance(raw_report, dict):
            raise ValueError(f"Saved case {case_id} has no report object")
        rescored.append(
            score_report(
                case_by_id[case_id],
                InvestigationReport.from_dict(raw_report),
                max(0, int(raw_case.get("duration_ms", 0))),
            )
        )

    if not rescored:
        raise ValueError("Saved evaluation contains no cases to rescore")
    context = saved.get("context", {})
    agent = saved.get("agent", {})
    return summarize_results(
        dataset_name,
        str(saved.get("provider", "unknown")),
        rescored,
        total_duration_ms=sum(item.duration_ms for item in rescored),
        context_mode=str(saved.get("context_mode", context.get("mode", "full"))),
        recent_tool_groups=int(
            saved.get("recent_tool_groups", context.get("recent_tool_groups", 2))
        ),
        agent_mode=str(saved.get("agent_mode", agent.get("mode", "react"))),
        max_model_requests=saved.get(
            "max_model_requests", agent.get("max_model_requests")
        ),
        max_uncached_prompt_tokens=saved.get(
            "max_uncached_prompt_tokens", agent.get("max_uncached_prompt_tokens")
        ),
    )


def run_evaluation(
    dataset_name: str,
    cases: list[EvaluationCase],
    provider_name: str,
    provider_factory: Callable[[EvaluationCase], ModelProvider],
    initial_results: list[CaseScore] | None = None,
    on_case_complete: Callable[[list[CaseScore]], None] | None = None,
    context_mode: str = "full",
    recent_tool_groups: int = 2,
    agent_mode: str = "react",
    max_model_requests: int | None = None,
    max_uncached_prompt_tokens: int | None = None,
) -> EvaluationSummary:
    results: list[CaseScore] = list(initial_results or [])
    completed_ids = {item.case_id for item in results}
    for case in cases:
        if case.case_id in completed_ids:
            continue
        started = time.perf_counter()
        provider: ModelProvider | None = None
        fatal_provider_error: ModelAPIError | ProviderConfigurationError | None = None
        try:
            inspector = RepoInspector(case.repo)
            provider = provider_factory(case)
            agent = RepoPilotAgent(
                inspector,
                provider,
                max_tool_calls=case.max_tool_calls,
                agent_mode=agent_mode,
                context_mode=context_mode,
                recent_tool_groups=recent_tool_groups,
                max_model_requests=max_model_requests,
                max_uncached_prompt_tokens=max_uncached_prompt_tokens,
            )
            report = agent.investigate(case.issue)
            duration_ms = int((time.perf_counter() - started) * 1000)
            results.append(score_report(case, report, duration_ms))
        except Exception as exc:  # Evaluation must preserve other case results.
            duration_ms = int((time.perf_counter() - started) * 1000)
            model_events = [
                event
                for event in getattr(provider, "request_events", [])
                if isinstance(event, ModelRequestEvent)
            ]
            model_usage = summarize_model_usage(
                model_events,
                input_price_per_million=getattr(
                    provider, "input_price_per_million", None
                ),
                output_price_per_million=getattr(
                    provider, "output_price_per_million", None
                ),
                cached_input_price_per_million=getattr(
                    provider, "cached_input_price_per_million", None
                ),
                currency=getattr(provider, "price_currency", None),
            )
            results.append(
                CaseScore(
                    case_id=case.case_id,
                    passed=False,
                    expected_outcome=case.expected_outcome,
                    outcome_correct=False,
                    quality_score=0.0,
                    path_recall=0.0,
                    term_recall=0.0,
                    report_completeness=0.0,
                    tool_error_rate=1.0,
                    tool_calls=0,
                    within_budget=True,
                    evidence_count=0,
                    matched_paths=[],
                    missing_paths=case.expected_paths,
                    matched_terms=[],
                    missing_terms=case.expected_evidence_terms,
                    duration_ms=duration_ms,
                    report={
                        "model_requests": [asdict(event) for event in model_events],
                        "model_usage": asdict(model_usage),
                    },
                    error=str(exc),
                )
            )
            if isinstance(exc, ProviderConfigurationError) or (
                isinstance(exc, ModelAPIError) and exc.status_code in {401, 403, 404}
            ):
                fatal_provider_error = exc
        completed_ids.add(case.case_id)
        if on_case_complete is not None:
            on_case_complete(list(results))
        if fatal_provider_error is not None:
            raise fatal_provider_error
    return summarize_results(
        dataset_name,
        provider_name,
        results,
        total_duration_ms=sum(item.duration_ms for item in results),
        context_mode=context_mode,
        recent_tool_groups=recent_tool_groups,
        agent_mode=agent_mode,
        max_model_requests=max_model_requests,
        max_uncached_prompt_tokens=max_uncached_prompt_tokens,
    )


def summarize_results(
    dataset_name: str,
    provider_name: str,
    results: list[CaseScore],
    total_duration_ms: int | None = None,
    context_mode: str = "full",
    recent_tool_groups: int = 2,
    agent_mode: str = "react",
    max_model_requests: int | None = None,
    max_uncached_prompt_tokens: int | None = None,
) -> EvaluationSummary:
    count = len(results)
    passed = sum(1 for item in results if item.passed)
    challenges = [
        item for item in results if item.expected_outcome == "insufficient_evidence"
    ]
    challenge_passed = sum(1 for item in challenges if item.passed)
    usages = [
        item.report.get("model_usage", {})
        for item in results
        if isinstance(item.report.get("model_usage"), dict)
    ]
    model_requests = sum(int(usage.get("request_count", 0)) for usage in usages)
    cost_values = [
        float(usage["estimated_cost"])
        for usage in usages
        if int(usage.get("request_count", 0)) > 0
        and usage.get("estimated_cost") is not None
    ]
    request_usages = [
        usage for usage in usages if int(usage.get("request_count", 0)) > 0
    ]
    currencies = {
        str(usage.get("currency"))
        for usage in request_usages
        if usage.get("estimated_cost") is not None and usage.get("currency")
    }
    complete_cost = bool(request_usages) and len(cost_values) == len(request_usages)

    def mean(attribute: str) -> float:
        if not results:
            return 0.0
        return round(sum(float(getattr(item, attribute)) for item in results) / len(results), 4)

    return EvaluationSummary(
        dataset=dataset_name,
        provider=provider_name,
        agent_mode=agent_mode,
        max_model_requests=max_model_requests,
        max_uncached_prompt_tokens=max_uncached_prompt_tokens,
        context_mode=context_mode,
        recent_tool_groups=recent_tool_groups,
        created_at=datetime.now(timezone.utc).isoformat(),
        total_cases=count,
        passed_cases=passed,
        pass_rate=round(passed / count, 4) if count else 0.0,
        supported_cases=count - len(challenges),
        challenge_cases=len(challenges),
        challenge_pass_rate=(
            round(challenge_passed / len(challenges), 4) if challenges else 0.0
        ),
        false_positive_rate=(
            round((len(challenges) - challenge_passed) / len(challenges), 4)
            if challenges
            else 0.0
        ),
        mean_quality_score=mean("quality_score"),
        mean_path_recall=mean("path_recall"),
        mean_term_recall=mean("term_recall"),
        mean_report_completeness=mean("report_completeness"),
        mean_tool_error_rate=mean("tool_error_rate"),
        mean_tool_calls=mean("tool_calls"),
        total_duration_ms=(
            int(total_duration_ms)
            if total_duration_ms is not None
            else sum(item.duration_ms for item in results)
        ),
        model_requests=model_requests,
        failed_model_requests=sum(
            int(usage.get("failed_requests", 0)) for usage in usages
        ),
        model_retries=sum(int(usage.get("retry_count", 0)) for usage in usages),
        usage_reported_requests=sum(
            int(usage.get("usage_reported_requests", 0)) for usage in usages
        ),
        prompt_tokens=sum(int(usage.get("prompt_tokens", 0)) for usage in usages),
        completion_tokens=sum(
            int(usage.get("completion_tokens", 0)) for usage in usages
        ),
        total_tokens=sum(int(usage.get("total_tokens", 0)) for usage in usages),
        cached_prompt_tokens=sum(
            int(usage.get("cached_prompt_tokens", 0)) for usage in usages
        ),
        estimated_cost=(round(sum(cost_values), 8) if complete_cost else None),
        cost_currency=(next(iter(currencies)) if len(currencies) == 1 else None),
        cases=results,
    )


def render_evaluation_markdown(summary: EvaluationSummary) -> str:
    lines = [
        "# RepoPilot Evaluation Report",
        "",
        f"- Dataset: `{summary.dataset}`",
        f"- Provider: `{summary.provider}`",
        f"- Agent mode: `{summary.agent_mode}`",
        f"- Max model requests: `{summary.max_model_requests}`",
        f"- Max uncached prompt tokens: `{summary.max_uncached_prompt_tokens}`",
        f"- Context mode: `{summary.context_mode}`",
        f"- Recent tool groups: `{summary.recent_tool_groups}`",
        f"- Cases: `{summary.total_cases}`",
        f"- Passed: `{summary.passed_cases}`",
        f"- Pass rate: `{summary.pass_rate:.1%}`",
        f"- Challenge pass rate: `{summary.challenge_pass_rate:.1%}`",
        f"- False-positive rate on insufficient-evidence cases: `{summary.false_positive_rate:.1%}`",
        f"- Mean quality score: `{summary.mean_quality_score:.3f}`",
        f"- Mean path recall: `{summary.mean_path_recall:.1%}`",
        f"- Mean evidence-term recall: `{summary.mean_term_recall:.1%}`",
        f"- Mean tool calls: `{summary.mean_tool_calls:.2f}`",
        f"- Mean tool error rate: `{summary.mean_tool_error_rate:.1%}`",
        f"- Total duration: `{summary.total_duration_ms} ms`",
    ]
    if summary.model_requests:
        lines.extend(
            [
                f"- Model requests: `{summary.model_requests}`",
                f"- Model retries: `{summary.model_retries}`",
                f"- Failed model requests: `{summary.failed_model_requests}`",
                (
                    f"- Total model tokens: `{summary.total_tokens}`"
                    if summary.usage_reported_requests
                    else "- Total model tokens: `not reported by provider`"
                ),
            ]
        )
        if summary.estimated_cost is not None:
            lines.append(
                f"- Estimated model cost: `{summary.estimated_cost:.8f} "
                f"{summary.cost_currency}`"
            )
    lines.extend(
        [
        "",
        "## Cases",
        "",
        "| Case | Expected | Pass | Quality | Path recall | Term recall | Tools | Errors |",
        "|---|---|:---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in summary.cases:
        lines.append(
            f"| `{item.case_id}` | {item.expected_outcome} | {'yes' if item.passed else 'no'} | "
            f"{item.quality_score:.3f} | {item.path_recall:.1%} | {item.term_recall:.1%} | "
            f"{item.tool_calls} | {item.tool_error_rate:.1%} |"
        )
    failed = [item for item in summary.cases if not item.passed]
    if failed:
        lines.extend(["", "## Failed-case diagnostics", ""])
        for item in failed:
            lines.append(f"### `{item.case_id}`")
            lines.append("")
            if item.error:
                lines.append(f"- Runtime error: {item.error}")
            if item.missing_paths:
                lines.append(f"- Missing expected paths: {', '.join(item.missing_paths)}")
            if item.missing_terms:
                lines.append(f"- Missing evidence terms: {', '.join(item.missing_terms)}")
            if item.expected_outcome == "insufficient_evidence":
                report_confidence = item.report.get("confidence", "unknown")
                root_causes = item.report.get("root_causes", [])
                lines.append(
                    f"- Returned evidence: {item.evidence_count}; confidence: {report_confidence}"
                )
                if root_causes:
                    lines.append(f"- Forced hypotheses: {'; '.join(root_causes)}")
    return "\n".join(lines).rstrip() + "\n"
