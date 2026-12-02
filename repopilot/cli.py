"""Command-line interface for RepoPilot."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from .agent import AGENT_MODES, RepoPilotAgent
from .context import CONTEXT_MODES
from .models import summarize_model_usage
from .providers import HeuristicDemoProvider, OpenAICompatibleProvider
from .render import render_markdown
from .store import RunStore
from .tools import RepoInspector


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="repopilot",
        description="Investigate a software issue with bounded, read-only repository tools.",
    )
    parser.add_argument("--repo", help="Path to the local repository to inspect.")
    issue = parser.add_mutually_exclusive_group()
    issue.add_argument("--issue", help="Issue text.")
    issue.add_argument("--issue-file", help="UTF-8 file containing issue text.")
    parser.add_argument(
        "--resume-run",
        help="Continue one interrupted run from its persisted investigation checkpoint.",
    )
    parser.add_argument(
        "--provider",
        choices=("heuristic", "openai"),
        default=None,
        help="heuristic is an explicit offline demo; openai uses a compatible Chat Completions API.",
    )
    parser.add_argument("--base-url", help="OpenAI-compatible base URL; defaults to REPOPILOT_BASE_URL.")
    parser.add_argument("--model", help="Model name; defaults to REPOPILOT_MODEL.")
    parser.add_argument(
        "--reasoning",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Send reasoning.enabled=true to a compatible model API.",
    )
    parser.add_argument(
        "--api-key-env",
        default="REPOPILOT_API_KEY",
        help="Environment variable containing the API key.",
    )
    parser.add_argument("--max-tool-calls", type=int)
    parser.add_argument(
        "--agent-mode",
        choices=AGENT_MODES,
        help="react is the stable turn-by-turn loop; batched groups discovery and evidence calls to reduce requests.",
    )
    parser.add_argument(
        "--max-model-requests",
        type=int,
        help="Hard model-request budget for batched mode (4-30; default 7).",
    )
    parser.add_argument(
        "--max-uncached-prompt-tokens",
        type=int,
        help="Stop batched investigation when reported uncached prompt tokens reach this threshold (default 45000).",
    )
    parser.add_argument(
        "--context-mode",
        choices=CONTEXT_MODES,
        help="full preserves every exchange; sliding sends a bounded evidence-aware model view.",
    )
    parser.add_argument(
        "--recent-tool-groups",
        type=int,
        help="Complete recent tool exchanges retained in sliding mode (1-6; default 2).",
    )
    parser.add_argument(
        "--request-timeout",
        type=int,
        help="Timeout per model request in seconds (1-600).",
    )
    parser.add_argument(
        "--api-retries",
        type=int,
        help="Retries for timeout, connection, HTTP 429 and 5xx failures (0-3).",
    )
    parser.add_argument(
        "--input-price-per-million",
        type=float,
        help="Input-token price per one million tokens for cost estimation.",
    )
    parser.add_argument(
        "--output-price-per-million",
        type=float,
        help="Output-token price per one million tokens for cost estimation.",
    )
    parser.add_argument(
        "--cached-input-price-per-million",
        type=float,
        help="Cached-input price per one million tokens; defaults to the input rate.",
    )
    parser.add_argument(
        "--price-currency",
        help="Currency label for estimated cost, such as CNY or USD.",
    )
    parser.add_argument(
        "--allow-tests",
        action="store_true",
        help="Expose constrained Python test execution. Repository tests are code; use only for trusted repos.",
    )
    parser.add_argument("--test-timeout", type=int, help="Test timeout in seconds (1-300).")
    parser.add_argument("--output", help="Write the full report to this path.")
    parser.add_argument("--output-format", choices=("json", "markdown"), default="json")
    parser.add_argument("--show-trace", action="store_true", help="Print tool-call trace rows.")
    parser.add_argument(
        "--history-db",
        default=".repopilot/runs.sqlite3",
        help="SQLite run-history path, written outside the inspected repository unless explicitly placed there.",
    )
    parser.add_argument("--no-history", action="store_true", help="Disable SQLite run persistence.")
    return parser


def _configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    _configure_console()
    args = build_parser().parse_args(argv)
    store: RunStore | None = None
    run_id: str | None = None
    try:
        if args.resume_run and args.no_history:
            raise ValueError("--resume-run cannot be used with --no-history")
        if args.resume_run and (args.repo or args.issue or args.issue_file):
            raise ValueError("--resume-run restores --repo and issue; do not provide them again")
        if not args.resume_run and not args.repo:
            raise ValueError("--repo is required for a new investigation")
        if not args.resume_run and not (args.issue or args.issue_file):
            raise ValueError("--issue or --issue-file is required for a new investigation")

        if not args.no_history:
            store = RunStore(args.history_db)

        resume_state = None
        saved_config: dict[str, object] = {}
        saved_provider: str | None = None
        if args.resume_run:
            assert store is not None
            run_id = args.resume_run
            saved_run = store.get_run(run_id)
            if saved_run is None:
                raise ValueError(f"Unknown run ID: {run_id}")
            saved_config = saved_run.get("config") or {}
            saved_provider = str(saved_run["provider"])
            issue = str(saved_run["issue"])
            repo_root = str(saved_run["repo_root"])
            resume_state = store.resume_run(run_id)
            max_tool_calls = resume_state.max_tool_calls
            if (
                args.max_tool_calls is not None
                and args.max_tool_calls != max_tool_calls
            ):
                raise ValueError("--max-tool-calls cannot change when resuming a run")
        else:
            issue = args.issue
            if args.issue_file:
                issue = Path(args.issue_file).read_text(encoding="utf-8")
            assert issue is not None
            assert args.repo is not None
            repo_root = args.repo
            max_tool_calls = (
                args.max_tool_calls if args.max_tool_calls is not None else 18
            )

        saved_context_mode = str(
            saved_config.get(
                "context_mode",
                resume_state.context_mode if resume_state is not None else "full",
            )
        )
        if args.resume_run and args.context_mode and args.context_mode != saved_context_mode:
            raise ValueError("--context-mode cannot change when resuming a run")
        context_mode = (
            saved_context_mode
            if args.resume_run
            else (
                args.context_mode
                or os.getenv("REPOPILOT_CONTEXT_MODE", "").strip()
                or "full"
            )
        )
        saved_recent_groups = int(
            saved_config.get(
                "recent_tool_groups",
                resume_state.recent_tool_groups if resume_state is not None else 2,
            )
        )
        if (
            args.resume_run
            and args.recent_tool_groups is not None
            and args.recent_tool_groups != saved_recent_groups
        ):
            raise ValueError("--recent-tool-groups cannot change when resuming a run")
        recent_tool_groups = (
            saved_recent_groups
            if args.resume_run
            else (
                args.recent_tool_groups
                if args.recent_tool_groups is not None
                else int(os.getenv("REPOPILOT_RECENT_TOOL_GROUPS", "2"))
            )
        )
        if recent_tool_groups < 1 or recent_tool_groups > 6:
            raise ValueError("--recent-tool-groups must be between 1 and 6")

        saved_agent_mode = str(
            saved_config.get(
                "agent_mode",
                resume_state.agent_mode if resume_state is not None else "react",
            )
        )
        if args.resume_run and args.agent_mode and args.agent_mode != saved_agent_mode:
            raise ValueError("--agent-mode cannot change when resuming a run")
        agent_mode = (
            saved_agent_mode
            if args.resume_run
            else (
                args.agent_mode
                or os.getenv("REPOPILOT_AGENT_MODE", "").strip()
                or "react"
            )
        )
        saved_max_model_requests = saved_config.get(
            "max_model_requests",
            resume_state.max_model_requests if resume_state is not None else None,
        )
        if (
            args.resume_run
            and args.max_model_requests is not None
            and args.max_model_requests != saved_max_model_requests
        ):
            raise ValueError("--max-model-requests cannot change when resuming a run")
        if args.resume_run:
            max_model_requests = (
                int(saved_max_model_requests)
                if saved_max_model_requests is not None
                else None
            )
        else:
            raw_request_budget = os.getenv("REPOPILOT_MAX_MODEL_REQUESTS", "").strip()
            max_model_requests = (
                args.max_model_requests
                if args.max_model_requests is not None
                else (int(raw_request_budget) if raw_request_budget else None)
            )
            if agent_mode == "batched" and max_model_requests is None:
                max_model_requests = 7

        saved_uncached_budget = saved_config.get(
            "max_uncached_prompt_tokens",
            resume_state.max_uncached_prompt_tokens if resume_state is not None else None,
        )
        if (
            args.resume_run
            and args.max_uncached_prompt_tokens is not None
            and args.max_uncached_prompt_tokens != saved_uncached_budget
        ):
            raise ValueError("--max-uncached-prompt-tokens cannot change when resuming a run")
        if args.resume_run:
            max_uncached_prompt_tokens = (
                int(saved_uncached_budget)
                if saved_uncached_budget is not None
                else None
            )
        else:
            raw_uncached_budget = os.getenv(
                "REPOPILOT_MAX_UNCACHED_PROMPT_TOKENS", ""
            ).strip()
            max_uncached_prompt_tokens = (
                args.max_uncached_prompt_tokens
                if args.max_uncached_prompt_tokens is not None
                else (int(raw_uncached_budget) if raw_uncached_budget else None)
            )
            if agent_mode == "batched" and max_uncached_prompt_tokens is None:
                max_uncached_prompt_tokens = 45_000
        if agent_mode == "batched":
            if max_model_requests is None or not 4 <= max_model_requests <= 30:
                raise ValueError("--max-model-requests must be between 4 and 30")
            if (
                max_uncached_prompt_tokens is None
                or max_uncached_prompt_tokens < 1_000
            ):
                raise ValueError("--max-uncached-prompt-tokens must be at least 1000")
        elif max_model_requests is not None or max_uncached_prompt_tokens is not None:
            raise ValueError(
                "model-request and uncached-token budgets require --agent-mode batched"
            )

        saved_allow_tests = bool(saved_config.get("allow_tests", False))
        if args.resume_run and args.allow_tests and not saved_allow_tests:
            raise ValueError("test execution permission cannot be added while resuming")
        allow_tests = saved_allow_tests if args.resume_run else args.allow_tests
        saved_test_timeout = int(saved_config.get("test_timeout", 60))
        if (
            args.resume_run
            and args.test_timeout is not None
            and args.test_timeout != saved_test_timeout
        ):
            raise ValueError("--test-timeout cannot change when resuming a run")
        test_timeout = (
            saved_test_timeout
            if args.resume_run
            else (args.test_timeout if args.test_timeout is not None else 60)
        )

        inspector = RepoInspector(
            repo_root,
            allow_tests=allow_tests,
            test_timeout_seconds=test_timeout,
        )
        repository_signature = inspector.workspace_signature()
        saved_signature = str(saved_config.get("repository_signature", ""))
        if args.resume_run and saved_signature and repository_signature != saved_signature:
            raise ValueError(
                "Repository files changed after the checkpoint; start a new investigation"
            )
        saved_provider_type = str(saved_config.get("provider_type", ""))
        if not saved_provider_type and saved_provider:
            saved_provider_type = (
                "openai" if saved_provider.startswith("openai-compatible") else "heuristic"
            )
        provider_type = args.provider or saved_provider_type or "heuristic"
        if args.resume_run and args.provider and args.provider != saved_provider_type:
            raise ValueError("--provider cannot change when resuming a run")

        saved_reasoning = bool(saved_config.get("reasoning_enabled", False))
        if (
            args.resume_run
            and args.reasoning is not None
            and args.reasoning != saved_reasoning
        ):
            raise ValueError("--reasoning cannot change when resuming a run")
        reasoning_enabled = (
            saved_reasoning
            if args.resume_run
            else (
                args.reasoning
                if args.reasoning is not None
                else os.getenv("REPOPILOT_REASONING", "").strip().casefold()
                in {"1", "true", "yes", "on"}
            )
        )

        base_url = ""
        model = ""
        request_timeout = (
            args.request_timeout
            if args.request_timeout is not None
            else int(
                saved_config.get(
                    "request_timeout",
                    os.getenv("REPOPILOT_REQUEST_TIMEOUT", "90"),
                )
            )
        )
        api_retries = (
            args.api_retries
            if args.api_retries is not None
            else int(saved_config.get("api_retries", os.getenv("REPOPILOT_API_RETRIES", "1")))
        )

        def price_value(argument: float | None, config_key: str, env_key: str) -> float | None:
            if argument is not None:
                return argument
            saved_value = saved_config.get(config_key)
            if saved_value is not None:
                return float(saved_value)
            environment_value = os.getenv(env_key, "").strip()
            return float(environment_value) if environment_value else None

        input_price = price_value(
            args.input_price_per_million,
            "input_price_per_million",
            "REPOPILOT_INPUT_PRICE_PER_MILLION",
        )
        output_price = price_value(
            args.output_price_per_million,
            "output_price_per_million",
            "REPOPILOT_OUTPUT_PRICE_PER_MILLION",
        )
        cached_input_price = price_value(
            args.cached_input_price_per_million,
            "cached_input_price_per_million",
            "REPOPILOT_CACHED_INPUT_PRICE_PER_MILLION",
        )
        for name, value in (
            ("input price", input_price),
            ("output price", output_price),
            ("cached input price", cached_input_price),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} must not be negative")
        price_currency = (
            args.price_currency
            or str(saved_config.get("price_currency", ""))
            or os.getenv("REPOPILOT_PRICE_CURRENCY", "")
            or "USD"
        ).upper()
        if provider_type == "openai":
            base_url = (
                args.base_url
                or str(saved_config.get("base_url", ""))
                or os.getenv("REPOPILOT_BASE_URL", "")
                or os.getenv("LLM_BASE_URL", "")
                or os.getenv("OPENAI_BASE_URL", "")
            )
            saved_model = str(saved_config.get("model", ""))
            if args.resume_run and args.model and saved_model and args.model != saved_model:
                raise ValueError("--model cannot change when resuming a run")
            model = (
                args.model
                or saved_model
                or os.getenv("REPOPILOT_MODEL", "")
                or os.getenv("LLM_MODEL", "")
            )
            api_key = (
                os.getenv(args.api_key_env, "")
                or os.getenv("LLM_API_KEY", "")
                or os.getenv("OPENAI_API_KEY", "")
            )
            provider = OpenAICompatibleProvider(
                base_url,
                api_key,
                model,
                timeout_seconds=request_timeout,
                max_retries=api_retries,
                input_price_per_million=input_price,
                output_price_per_million=output_price,
                cached_input_price_per_million=cached_input_price,
                price_currency=price_currency,
                reasoning_enabled=reasoning_enabled,
            )
        else:
            provider = HeuristicDemoProvider(issue)

        if saved_provider is not None and provider.name != saved_provider:
            raise ValueError("Configured provider does not match the persisted run")
        if store is not None and run_id is None:
            run_id = store.start_run(
                inspector.root,
                issue,
                provider.name,
                config={
                    "provider_type": provider_type,
                    "base_url": base_url,
                    "model": model,
                    "reasoning_enabled": reasoning_enabled,
                    "request_timeout": request_timeout,
                    "api_retries": api_retries,
                    "max_tool_calls": max_tool_calls,
                    "agent_mode": agent_mode,
                    "max_model_requests": max_model_requests,
                    "max_uncached_prompt_tokens": max_uncached_prompt_tokens,
                    "context_mode": context_mode,
                    "recent_tool_groups": recent_tool_groups,
                    "allow_tests": allow_tests,
                    "test_timeout": test_timeout,
                    "repository_signature": repository_signature,
                    "input_price_per_million": input_price,
                    "output_price_per_million": output_price,
                    "cached_input_price_per_million": cached_input_price,
                    "price_currency": price_currency,
                },
            )
        if run_id:
            print(f"Run ID: {run_id}", flush=True)
        trace_callback = None
        checkpoint_callback = None
        if store is not None and run_id is not None:
            trace_callback = lambda entry: store.record_trace(run_id, entry)
            checkpoint_callback = lambda state: store.save_state(run_id, state)
            set_request_callback = getattr(provider, "set_request_callback", None)
            if callable(set_request_callback):
                set_request_callback(
                    lambda event: store.record_model_event(run_id, event)
                )
        agent = RepoPilotAgent(
            inspector,
            provider,
            max_tool_calls=max_tool_calls,
            agent_mode=agent_mode,
            context_mode=context_mode,
            recent_tool_groups=recent_tool_groups,
            max_model_requests=max_model_requests,
            max_uncached_prompt_tokens=max_uncached_prompt_tokens,
            on_trace=trace_callback,
            on_checkpoint=checkpoint_callback,
        )
        report = agent.investigate(issue, resume_state=resume_state)
        if store is not None and run_id is not None:
            report.model_requests = store.get_model_events(run_id)
            report.model_usage = summarize_model_usage(
                report.model_requests,
                input_price_per_million=input_price,
                output_price_per_million=output_price,
                cached_input_price_per_million=cached_input_price,
                currency=price_currency,
            )
            store.complete_run(run_id, report, state=agent.last_state)
        payload = report.to_dict()
        rendered = (
            render_markdown(report, run_id=run_id)
            if args.output_format == "markdown"
            else json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        )

        print(f"RepoPilot provider: {report.provider}")
        print(
            f"Agent: {agent_mode}"
            + (
                f" (max requests: {max_model_requests}, uncached prompt budget: "
                f"{max_uncached_prompt_tokens})"
                if agent_mode == "batched"
                else ""
            )
        )
        print(
            f"Context: {context_mode}"
            + (
                f" (recent tool groups: {recent_tool_groups})"
                if context_mode == "sliding"
                else ""
            )
        )
        print(f"Summary: {report.summary}")
        print(f"Outcome: {report.outcome}")
        print(f"Severity: {report.severity} | Confidence: {report.confidence:.2f}")
        print(f"Validated evidence: {len(report.evidence)} | Tool calls: {len(report.trace)}")
        if report.model_usage.request_count:
            usage = report.model_usage
            print(
                f"Model requests: {usage.request_count} | Retries: {usage.retry_count} | "
                f"Tokens: {usage.total_tokens if usage.usage_reported_requests else 'not reported'}"
            )
            if usage.estimated_cost is not None:
                print(
                    f"Estimated model cost: {usage.estimated_cost:.8f} "
                    f"{usage.currency}"
                )
        if args.show_trace:
            for item in report.trace:
                print(
                    f"  [{item.step:02d}] {item.tool:<18} {item.status:<5} "
                    f"{item.duration_ms:>5}ms  {item.result_summary}"
                )
        if args.output:
            output = Path(args.output).expanduser().resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered, encoding="utf-8")
            print(f"Report written to: {output}")
        else:
            print(rendered, end="")
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        if store is not None and run_id is not None:
            store.fail_run(run_id, str(exc))
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
