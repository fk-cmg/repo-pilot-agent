"""Human-readable report rendering."""

from __future__ import annotations

from .models import InvestigationReport


def render_markdown(report: InvestigationReport, run_id: str | None = None) -> str:
    lines = [
        "# RepoPilot Investigation Report",
        "",
        f"- Provider: `{report.provider}`",
        f"- Outcome: `{report.outcome}`",
        f"- Severity: `{report.severity}`",
        f"- Confidence: `{report.confidence:.2f}`",
        f"- Validated evidence: `{len(report.evidence)}`",
        f"- Tool calls: `{len(report.trace)}`",
    ]
    if run_id:
        lines.append(f"- Run ID: `{run_id}`")
    usage = report.model_usage
    if usage.request_count:
        lines.extend(
            [
                f"- Model requests: `{usage.request_count}`",
                f"- Model retries: `{usage.retry_count}`",
                (
                    f"- Model tokens: `{usage.total_tokens}`"
                    if usage.usage_reported_requests
                    else "- Model tokens: `not reported by provider`"
                ),
            ]
        )
        if usage.estimated_cost is not None:
            lines.append(
                f"- Estimated model cost: `{usage.estimated_cost:.8f} {usage.currency}`"
            )
    lines.extend(["", "## Summary", "", report.summary or "No summary."])

    _list_section(lines, "Root-cause hypotheses", report.root_causes)
    if report.evidence:
        lines.extend(["", "## Evidence", ""])
        for item in report.evidence:
            location = (
                f"{item.line}-{item.end_line}"
                if item.end_line is not None and item.end_line > item.line
                else str(item.line)
            )
            lines.append(f"### `{item.path}:{location}`")
            lines.extend(["", item.finding])
            if item.snippet:
                lines.extend(["", "```text", item.snippet, "```"])
    _list_section(lines, "Missing information", report.missing_information)
    _list_section(lines, "Recommended tests", report.recommended_tests)
    _list_section(lines, "Recommended fix", report.recommended_fix)
    _list_section(lines, "Limitations", report.limitations)

    if report.model_requests:
        lines.extend(
            [
                "",
                "## Model requests",
                "",
                "| Request | Model | Status | Attempts | Retries | Duration | Tokens |",
                "|---:|---|---|---:|---:|---:|---:|",
            ]
        )
        for index, item in enumerate(report.model_requests, start=1):
            tokens = item.total_tokens if item.total_tokens is not None else "n/a"
            lines.append(
                f"| {index} | `{item.model}` | {item.status} | {item.attempts} | "
                f"{item.retries} | {item.duration_ms} ms | {tokens} |"
            )

    if report.trace:
        lines.extend(
            [
                "",
                "## Tool trace",
                "",
                "| Step | Tool | Status | Duration | Result |",
                "|---:|---|---|---:|---|",
            ]
        )
        for item in report.trace:
            summary = item.result_summary.replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {item.step} | `{item.tool}` | {item.status} | {item.duration_ms} ms | {summary} |"
            )
    return "\n".join(lines).rstrip() + "\n"


def _list_section(lines: list[str], title: str, values: list[str]) -> None:
    if not values:
        return
    lines.extend(["", f"## {title}", ""])
    lines.extend(f"- {value}" for value in values)
