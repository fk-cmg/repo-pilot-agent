"""Serializable controller state for one bounded repository investigation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from .models import TraceEntry


class InvestigationPhase(str, Enum):
    DISCOVER = "discover"
    TRACE = "trace"
    VERIFY = "verify"
    READBACK = "readback"
    REPORT = "report"
    AUDIT = "audit"
    COMPLETE = "complete"


@dataclass(slots=True)
class FocusedDiscovery:
    query: str
    matched_paths: set[str] = field(default_factory=set)
    read_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "matched_paths": sorted(self.matched_paths),
            "read_path": self.read_path,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "FocusedDiscovery":
        return cls(
            query=str(value.get("query", "")),
            matched_paths={str(item) for item in value.get("matched_paths", [])},
            read_path=(str(value["read_path"]) if value.get("read_path") else None),
        )


@dataclass(slots=True)
class InvestigationState:
    max_tool_calls: int
    agent_mode: str = "react"
    context_mode: str = "full"
    recent_tool_groups: int = 2
    max_model_requests: int | None = None
    max_uncached_prompt_tokens: int | None = None
    model_request_count: int = 0
    uncached_prompt_tokens: int = 0
    messages: list[dict[str, Any]] = field(default_factory=list)
    trace: list[TraceEntry] = field(default_factory=list)
    phase: InvestigationPhase = InvestigationPhase.DISCOVER
    tool_call_count: int = 0
    budget_warning_sent: bool = False
    midpoint_review_sent: bool = False
    diminishing_returns_sent: bool = False
    duplicate_warning_sent: bool = False
    negative_evidence_review_sent: bool = False
    positive_evidence_review_sent: bool = False
    call_signatures: dict[str, int] = field(default_factory=dict)
    duplicate_calls: int = 0
    search_attempts: int = 0
    zero_result_searches: int = 0
    positive_searches: int = 0
    read_paths: set[str] = field(default_factory=set)
    latest_positive_search: FocusedDiscovery | None = None
    latest_focused_discovery: FocusedDiscovery | None = None
    no_match_convergence_step: int | None = None

    @property
    def remaining_tool_calls(self) -> int:
        return self.max_tool_calls - self.tool_call_count

    @property
    def midpoint_at(self) -> int:
        return max(4, self.max_tool_calls // 2)

    def begin_tool_call(self) -> int:
        self.tool_call_count += 1
        return self.tool_call_count

    def register_signature(self, signature: str) -> int | None:
        duplicate_of = self.call_signatures.get(signature)
        if duplicate_of is None:
            self.call_signatures[signature] = self.tool_call_count
        else:
            self.duplicate_calls += 1
        return duplicate_of

    def observe_search(
        self,
        result: dict[str, Any],
        arguments: dict[str, Any],
    ) -> None:
        self.phase = InvestigationPhase.TRACE
        self.search_attempts += 1
        matches = result.get("matches")
        if isinstance(matches, list) and matches:
            self.positive_searches += 1
            self.no_match_convergence_step = None
            paths = {
                str(item.get("path", "")).strip()
                for item in matches
                if isinstance(item, dict) and str(item.get("path", "")).strip()
            }
            self.latest_positive_search = FocusedDiscovery(
                query=str(result.get("query") or arguments.get("query", "")),
                matched_paths=paths,
            )
        elif isinstance(matches, list):
            self.zero_result_searches += 1
            if (
                self.zero_result_searches >= 5
                and self.positive_searches == 0
                and self.no_match_convergence_step is None
            ):
                self.no_match_convergence_step = self.tool_call_count

    def observe_read(self, result: dict[str, Any]) -> None:
        self.phase = InvestigationPhase.TRACE
        result_path = str(result.get("path", "")).strip()
        if not result_path:
            return
        self.read_paths.add(result_path)
        if (
            self.latest_positive_search is not None
            and result_path in self.latest_positive_search.matched_paths
        ):
            self.latest_positive_search.read_path = result_path
            self.latest_focused_discovery = FocusedDiscovery(
                query=self.latest_positive_search.query,
                matched_paths=set(self.latest_positive_search.matched_paths),
                read_path=result_path,
            )

    def focused_discovery_tuple(self) -> tuple[str, str] | None:
        discovery = self.latest_focused_discovery
        if discovery is None or discovery.read_path is None:
            return None
        return discovery.query, discovery.read_path

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_tool_calls": self.max_tool_calls,
            "agent_mode": self.agent_mode,
            "context_mode": self.context_mode,
            "recent_tool_groups": self.recent_tool_groups,
            "max_model_requests": self.max_model_requests,
            "max_uncached_prompt_tokens": self.max_uncached_prompt_tokens,
            "model_request_count": self.model_request_count,
            "uncached_prompt_tokens": self.uncached_prompt_tokens,
            "messages": self.messages,
            "trace": [asdict(item) for item in self.trace],
            "phase": self.phase.value,
            "tool_call_count": self.tool_call_count,
            "budget_warning_sent": self.budget_warning_sent,
            "midpoint_review_sent": self.midpoint_review_sent,
            "diminishing_returns_sent": self.diminishing_returns_sent,
            "duplicate_warning_sent": self.duplicate_warning_sent,
            "negative_evidence_review_sent": self.negative_evidence_review_sent,
            "positive_evidence_review_sent": self.positive_evidence_review_sent,
            "call_signatures": self.call_signatures,
            "duplicate_calls": self.duplicate_calls,
            "search_attempts": self.search_attempts,
            "zero_result_searches": self.zero_result_searches,
            "positive_searches": self.positive_searches,
            "read_paths": sorted(self.read_paths),
            "latest_positive_search": (
                self.latest_positive_search.to_dict()
                if self.latest_positive_search is not None
                else None
            ),
            "latest_focused_discovery": (
                self.latest_focused_discovery.to_dict()
                if self.latest_focused_discovery is not None
                else None
            ),
            "no_match_convergence_step": self.no_match_convergence_step,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "InvestigationState":
        state = cls(
            max_tool_calls=int(value["max_tool_calls"]),
            agent_mode=str(value.get("agent_mode", "react")),
            context_mode=str(value.get("context_mode", "full")),
            recent_tool_groups=int(value.get("recent_tool_groups", 2)),
            max_model_requests=(
                int(value["max_model_requests"])
                if value.get("max_model_requests") is not None
                else None
            ),
            max_uncached_prompt_tokens=(
                int(value["max_uncached_prompt_tokens"])
                if value.get("max_uncached_prompt_tokens") is not None
                else None
            ),
            model_request_count=int(value.get("model_request_count", 0)),
            uncached_prompt_tokens=int(value.get("uncached_prompt_tokens", 0)),
            messages=list(value.get("messages", [])),
            trace=[TraceEntry(**item) for item in value.get("trace", [])],
            phase=InvestigationPhase(value.get("phase", "discover")),
            tool_call_count=int(value.get("tool_call_count", 0)),
            budget_warning_sent=bool(value.get("budget_warning_sent", False)),
            midpoint_review_sent=bool(value.get("midpoint_review_sent", False)),
            diminishing_returns_sent=bool(value.get("diminishing_returns_sent", False)),
            duplicate_warning_sent=bool(value.get("duplicate_warning_sent", False)),
            negative_evidence_review_sent=bool(
                value.get("negative_evidence_review_sent", False)
            ),
            positive_evidence_review_sent=bool(
                value.get("positive_evidence_review_sent", False)
            ),
            call_signatures={
                str(key): int(step)
                for key, step in dict(value.get("call_signatures", {})).items()
            },
            duplicate_calls=int(value.get("duplicate_calls", 0)),
            search_attempts=int(value.get("search_attempts", 0)),
            zero_result_searches=int(value.get("zero_result_searches", 0)),
            positive_searches=int(value.get("positive_searches", 0)),
            read_paths={str(item) for item in value.get("read_paths", [])},
            no_match_convergence_step=value.get("no_match_convergence_step"),
        )
        if isinstance(value.get("latest_positive_search"), dict):
            state.latest_positive_search = FocusedDiscovery.from_dict(
                value["latest_positive_search"]
            )
        if isinstance(value.get("latest_focused_discovery"), dict):
            state.latest_focused_discovery = FocusedDiscovery.from_dict(
                value["latest_focused_discovery"]
            )
        return state
