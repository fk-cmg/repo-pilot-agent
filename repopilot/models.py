"""Small dependency-free data contracts used by RepoPilot."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class ModelDecision:
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_text: str | None = None
    raw_message: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class TraceEntry:
    step: int
    tool: str
    arguments: dict[str, Any]
    status: str
    duration_ms: int
    result_summary: str = ""
    error: str | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TraceEntry":
        arguments = value.get("arguments", {})
        return cls(
            step=max(0, int(value.get("step", 0))),
            tool=str(value.get("tool", "unknown")),
            arguments=dict(arguments) if isinstance(arguments, dict) else {},
            status=str(value.get("status", "unknown")),
            duration_ms=max(0, int(value.get("duration_ms", 0))),
            result_summary=str(value.get("result_summary", "")),
            error=(str(value["error"]) if value.get("error") else None),
        )


@dataclass(slots=True)
class ModelRequestEvent:
    model: str
    status: str
    duration_ms: int
    attempts: int = 1
    retries: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cached_prompt_tokens: int | None = None
    error: str | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ModelRequestEvent":
        def optional_int(key: str) -> int | None:
            raw = value.get(key)
            return max(0, int(raw)) if raw is not None else None

        return cls(
            model=str(value.get("model", "unknown")),
            status=str(value.get("status", "unknown")),
            duration_ms=max(0, int(value.get("duration_ms", 0))),
            attempts=max(1, int(value.get("attempts", 1))),
            retries=max(0, int(value.get("retries", 0))),
            prompt_tokens=optional_int("prompt_tokens"),
            completion_tokens=optional_int("completion_tokens"),
            total_tokens=optional_int("total_tokens"),
            cached_prompt_tokens=optional_int("cached_prompt_tokens"),
            error=(str(value["error"]) if value.get("error") else None),
        )


@dataclass(slots=True)
class ModelUsageSummary:
    request_count: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    retry_count: int = 0
    usage_reported_requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_prompt_tokens: int = 0
    estimated_cost: float | None = None
    currency: str | None = None
    input_price_per_million: float | None = None
    output_price_per_million: float | None = None
    cached_input_price_per_million: float | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ModelUsageSummary":
        def optional_float(key: str) -> float | None:
            raw = value.get(key)
            return float(raw) if raw is not None else None

        return cls(
            request_count=int(value.get("request_count", 0)),
            successful_requests=int(value.get("successful_requests", 0)),
            failed_requests=int(value.get("failed_requests", 0)),
            retry_count=int(value.get("retry_count", 0)),
            usage_reported_requests=int(value.get("usage_reported_requests", 0)),
            prompt_tokens=int(value.get("prompt_tokens", 0)),
            completion_tokens=int(value.get("completion_tokens", 0)),
            total_tokens=int(value.get("total_tokens", 0)),
            cached_prompt_tokens=int(value.get("cached_prompt_tokens", 0)),
            estimated_cost=optional_float("estimated_cost"),
            currency=(str(value["currency"]) if value.get("currency") else None),
            input_price_per_million=optional_float("input_price_per_million"),
            output_price_per_million=optional_float("output_price_per_million"),
            cached_input_price_per_million=optional_float(
                "cached_input_price_per_million"
            ),
        )


def summarize_model_usage(
    events: list[ModelRequestEvent],
    input_price_per_million: float | None = None,
    output_price_per_million: float | None = None,
    cached_input_price_per_million: float | None = None,
    currency: str | None = None,
) -> ModelUsageSummary:
    reported = [event for event in events if event.total_tokens is not None]
    prompt_tokens = sum(event.prompt_tokens or 0 for event in reported)
    completion_tokens = sum(event.completion_tokens or 0 for event in reported)
    total_tokens = sum(event.total_tokens or 0 for event in reported)
    cached_tokens = sum(event.cached_prompt_tokens or 0 for event in reported)
    estimated_cost = None
    if input_price_per_million is not None and output_price_per_million is not None:
        cached_rate = (
            cached_input_price_per_million
            if cached_input_price_per_million is not None
            else input_price_per_million
        )
        uncached_tokens = max(0, prompt_tokens - cached_tokens)
        estimated_cost = round(
            (
                uncached_tokens * input_price_per_million
                + cached_tokens * cached_rate
                + completion_tokens * output_price_per_million
            )
            / 1_000_000,
            8,
        )
    return ModelUsageSummary(
        request_count=len(events),
        successful_requests=sum(event.status == "success" for event in events),
        failed_requests=sum(event.status == "error" for event in events),
        retry_count=sum(event.retries for event in events),
        usage_reported_requests=len(reported),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cached_prompt_tokens=cached_tokens,
        estimated_cost=estimated_cost,
        currency=currency if estimated_cost is not None else None,
        input_price_per_million=input_price_per_million,
        output_price_per_million=output_price_per_million,
        cached_input_price_per_million=cached_input_price_per_million,
    )


@dataclass(slots=True)
class Evidence:
    path: str
    line: int
    finding: str
    snippet: str = ""
    end_line: int | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Evidence":
        line = max(1, int(value.get("line", 1) or 1))
        raw_end_line = value.get("end_line")
        end_line = None
        if raw_end_line not in {None, ""}:
            end_line = max(line, int(raw_end_line))
        return cls(
            path=str(value.get("path", "")),
            line=line,
            finding=str(value.get("finding", "")).strip(),
            snippet=str(value.get("snippet", "")).strip(),
            end_line=end_line,
        )


@dataclass(slots=True)
class InvestigationReport:
    summary: str
    outcome: str = "supported"
    issue_type: str = "unknown"
    severity: str = "unknown"
    root_causes: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    recommended_tests: list[str] = field(default_factory=list)
    recommended_fix: list[str] = field(default_factory=list)
    confidence: float = 0.0
    limitations: list[str] = field(default_factory=list)
    trace: list[TraceEntry] = field(default_factory=list)
    model_requests: list[ModelRequestEvent] = field(default_factory=list)
    model_usage: ModelUsageSummary = field(default_factory=ModelUsageSummary)
    provider: str = "unknown"

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "InvestigationReport":
        evidence_values = value.get("evidence", [])
        evidence = [
            Evidence.from_dict(item)
            for item in evidence_values
            if isinstance(item, dict)
        ]
        confidence = value.get("confidence", 0.0)
        try:
            confidence = min(1.0, max(0.0, float(confidence)))
        except (TypeError, ValueError):
            confidence = 0.0

        def strings(key: str) -> list[str]:
            raw = value.get(key, [])
            if isinstance(raw, str):
                return [raw]
            if not isinstance(raw, list):
                return []
            return [str(item).strip() for item in raw if str(item).strip()]

        issue_type = str(value.get("issue_type", "unknown")).strip()
        outcome = str(value.get("outcome", "")).strip().lower()
        if outcome not in {"supported", "insufficient_evidence"}:
            issue_markers = (
                "insufficient",
                "unreproducible",
                "out_of_scope",
                "out of scope",
                "missing_code",
                "missing code",
            )
            outcome = (
                "insufficient_evidence"
                if any(marker in issue_type.casefold() for marker in issue_markers)
                else "supported"
            )

        return cls(
            summary=str(value.get("summary", "Investigation completed.")).strip(),
            outcome=outcome,
            issue_type=issue_type,
            severity=str(value.get("severity", "unknown")).strip(),
            root_causes=strings("root_causes"),
            evidence=evidence,
            missing_information=strings("missing_information"),
            recommended_tests=strings("recommended_tests"),
            recommended_fix=strings("recommended_fix"),
            confidence=confidence,
            limitations=strings("limitations"),
            trace=[
                TraceEntry.from_dict(item)
                for item in value.get("trace", [])
                if isinstance(item, dict)
            ],
            model_requests=[
                ModelRequestEvent.from_dict(item)
                for item in value.get("model_requests", [])
                if isinstance(item, dict)
            ],
            model_usage=(
                ModelUsageSummary.from_dict(value["model_usage"])
                if isinstance(value.get("model_usage"), dict)
                else ModelUsageSummary()
            ),
            provider=str(value.get("provider", "unknown")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
