"""Offline rescoring for existing RepoPilot evaluation JSON reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .agent import RepoPilotAgent
from .evaluation import load_dataset, render_evaluation_markdown, rescore_saved_evaluation
from .models import InvestigationReport
from .providers import HeuristicDemoProvider
from .tools import RepoInspector


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="repopilot-rescore")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input", required=True, help="Existing evaluation JSON report")
    parser.add_argument("--repo-root")
    parser.add_argument(
        "--rehydrate-evidence-ranges",
        action="store_true",
        help=(
            "Revalidate saved citations against the frozen repository and hydrate "
            "bounded causal source ranges before rescoring."
        ),
    )
    parser.add_argument("--output")
    parser.add_argument("--markdown-output")
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_console()
    args = build_parser().parse_args(argv)
    try:
        input_path = Path(args.input).expanduser().resolve()
        saved = json.loads(input_path.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError("Saved evaluation must be a JSON object")
        dataset_name, cases = load_dataset(args.dataset, repo_override=args.repo_root)
        saved_dataset = saved.get("dataset")
        if saved_dataset not in {None, dataset_name} and not _dataset_derives_from(
            args.dataset,
            str(saved_dataset),
        ):
            raise ValueError("Saved evaluation dataset does not match --dataset")
        if args.rehydrate_evidence_ranges:
            _rehydrate_evidence_ranges(saved, cases)
        summary = rescore_saved_evaluation(dataset_name, cases, saved)

        output = (
            Path(args.output).expanduser().resolve()
            if args.output
            else input_path.with_name(f"{input_path.stem}.rescored.json")
        )
        markdown_output = (
            Path(args.markdown_output).expanduser().resolve()
            if args.markdown_output
            else output.with_suffix(".md")
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        markdown_output.parent.mkdir(parents=True, exist_ok=True)
        output_payload = summary.to_dict()
        if saved_dataset not in {None, dataset_name}:
            output_payload["rescoring"] = {
                "mode": "offline-label-audit",
                "source_dataset": saved_dataset,
                "target_dataset": dataset_name,
                "model_requests": 0,
            }
        output.write_text(
            json.dumps(output_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        markdown = render_evaluation_markdown(summary)
        if saved_dataset not in {None, dataset_name}:
            markdown = (
                f"> Offline label-audit rescore: `{saved_dataset}` -> "
                f"`{dataset_name}`. No model requests were made.\n\n"
                + markdown
            )
        markdown_output.write_text(markdown, encoding="utf-8")
        print(
            f"Rescored: {summary.passed_cases}/{summary.total_cases} "
            f"({summary.pass_rate:.1%})"
        )
        print(f"JSON report: {output}")
        print(f"Markdown report: {markdown_output}")
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _dataset_derives_from(dataset_path: str | Path, saved_dataset: str) -> bool:
    """Allow cross-name rescoring only for an explicitly declared label audit."""
    payload = json.loads(Path(dataset_path).expanduser().resolve().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return False
    audit = payload.get("label_audit")
    return isinstance(audit, dict) and audit.get("derived_from") == saved_dataset


def _rehydrate_evidence_ranges(saved: dict, cases: list) -> None:
    raw_cases = saved.get("cases", [])
    if not isinstance(raw_cases, list):
        raise ValueError("Saved evaluation cases must be a list")
    case_by_id = {case.case_id: case for case in cases}
    for raw_case in raw_cases:
        if not isinstance(raw_case, dict):
            raise ValueError("Every saved evaluation case must be an object")
        case_id = str(raw_case.get("case_id", "")).strip()
        case = case_by_id.get(case_id)
        if case is None:
            raise ValueError(f"Saved case is not present in the selected dataset: {case_id}")
        raw_report = raw_case.get("report")
        if not isinstance(raw_report, dict):
            raise ValueError(f"Saved case {case_id} has no report object")
        report = InvestigationReport.from_dict(raw_report)
        validator = RepoPilotAgent(
            RepoInspector(case.repo),
            HeuristicDemoProvider(case.issue),
        )
        validator._validate_evidence(report)
        raw_case["report"] = report.to_dict()


def _configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


if __name__ == "__main__":
    raise SystemExit(main())
