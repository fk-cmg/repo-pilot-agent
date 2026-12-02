"""CLI for reproducible RepoPilot evaluation datasets."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from .agent import AGENT_MODES
from .context import CONTEXT_MODES
from .evaluation import CaseScore, load_dataset, render_evaluation_markdown, run_evaluation
from .providers import HeuristicDemoProvider, OpenAICompatibleProvider


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="repopilot-eval")
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--repo-root",
        help="Override every case repository, for running a portable dataset against a local checkout.",
    )
    parser.add_argument("--provider", choices=("heuristic", "openai"), default="heuristic")
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument(
        "--reasoning",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Send the OpenAI-compatible reasoning.enabled request option.",
    )
    parser.add_argument(
        "--agent-mode",
        choices=AGENT_MODES,
        help="react is the stable loop; batched groups tool calls into bounded phases.",
    )
    parser.add_argument(
        "--max-model-requests",
        type=int,
        help="Hard request budget for batched mode (default 7).",
    )
    parser.add_argument(
        "--max-uncached-prompt-tokens",
        type=int,
        help="Reported uncached prompt-token budget for batched mode (default 45000).",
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
    parser.add_argument("--api-key-env", default="REPOPILOT_API_KEY")
    parser.add_argument(
        "--request-timeout",
        type=int,
        help="Timeout per model request in seconds (1-600; env REPOPILOT_REQUEST_TIMEOUT).",
    )
    parser.add_argument(
        "--api-retries",
        type=int,
        help="Retries for timeouts, connection failures, HTTP 429 and 5xx (0-3; default 1).",
    )
    parser.add_argument("--input-price-per-million", type=float)
    parser.add_argument("--output-price-per-million", type=float)
    parser.add_argument("--cached-input-price-per-million", type=float)
    parser.add_argument("--price-currency")
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
        help="Run one case ID; repeat the option to select multiple cases.",
    )
    parser.add_argument("--max-cases", type=int)
    parser.add_argument(
        "--checkpoint",
        help="Write completed cases after every case; defaults to <output>.partial.json.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume completed cases from the checkpoint without calling the model again.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="With --resume, call the model again only for previously failed cases.",
    )
    parser.add_argument("--output", default="reports/evaluation.json")
    parser.add_argument("--markdown-output", default="reports/evaluation.md")
    parser.add_argument("--fail-under", type=float, default=0.0, help="Exit 1 below this pass rate (0-1).")
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_console()
    args = build_parser().parse_args(argv)
    try:
        if args.fail_under < 0 or args.fail_under > 1:
            raise ValueError("--fail-under must be between 0 and 1")
        if args.retry_failed and not args.resume:
            raise ValueError("--retry-failed requires --resume")
        request_timeout = (
            args.request_timeout
            if args.request_timeout is not None
            else int(os.getenv("REPOPILOT_REQUEST_TIMEOUT", "90"))
        )
        api_retries = (
            args.api_retries
            if args.api_retries is not None
            else int(os.getenv("REPOPILOT_API_RETRIES", "1"))
        )
        reasoning_enabled = (
            args.reasoning
            if args.reasoning is not None
            else os.getenv("REPOPILOT_REASONING", "").strip().casefold()
            in {"1", "true", "yes", "on"}
        )
        if request_timeout < 1 or request_timeout > 600:
            raise ValueError("--request-timeout must be between 1 and 600")
        if api_retries < 0 or api_retries > 3:
            raise ValueError("--api-retries must be between 0 and 3")
        context_mode = (
            args.context_mode
            or os.getenv("REPOPILOT_CONTEXT_MODE", "").strip()
            or "full"
        )
        recent_tool_groups = (
            args.recent_tool_groups
            if args.recent_tool_groups is not None
            else int(os.getenv("REPOPILOT_RECENT_TOOL_GROUPS", "2"))
        )
        if recent_tool_groups < 1 or recent_tool_groups > 6:
            raise ValueError("--recent-tool-groups must be between 1 and 6")
        agent_mode = (
            args.agent_mode
            or os.getenv("REPOPILOT_AGENT_MODE", "").strip()
            or "react"
        )
        raw_request_budget = os.getenv("REPOPILOT_MAX_MODEL_REQUESTS", "").strip()
        max_model_requests = (
            args.max_model_requests
            if args.max_model_requests is not None
            else (int(raw_request_budget) if raw_request_budget else None)
        )
        raw_uncached_budget = os.getenv(
            "REPOPILOT_MAX_UNCACHED_PROMPT_TOKENS", ""
        ).strip()
        max_uncached_prompt_tokens = (
            args.max_uncached_prompt_tokens
            if args.max_uncached_prompt_tokens is not None
            else (int(raw_uncached_budget) if raw_uncached_budget else None)
        )
        if agent_mode == "batched":
            if max_model_requests is None:
                max_model_requests = 7
            if max_uncached_prompt_tokens is None:
                max_uncached_prompt_tokens = 45_000
        elif max_model_requests is not None or max_uncached_prompt_tokens is not None:
            raise ValueError("model-request and uncached-token budgets require --agent-mode batched")
        if max_model_requests is not None and not 4 <= max_model_requests <= 30:
            raise ValueError("--max-model-requests must be between 4 and 30")
        if (
            max_uncached_prompt_tokens is not None
            and max_uncached_prompt_tokens < 1_000
        ):
            raise ValueError("--max-uncached-prompt-tokens must be at least 1000")
        context_config = {
            "mode": context_mode,
            "recent_tool_groups": recent_tool_groups,
        }
        agent_config = {
            "mode": agent_mode,
            "max_model_requests": max_model_requests,
            "max_uncached_prompt_tokens": max_uncached_prompt_tokens,
        }

        def price_value(argument: float | None, env_key: str) -> float | None:
            if argument is not None:
                return argument
            environment_value = os.getenv(env_key, "").strip()
            return float(environment_value) if environment_value else None

        input_price = price_value(
            args.input_price_per_million,
            "REPOPILOT_INPUT_PRICE_PER_MILLION",
        )
        output_price = price_value(
            args.output_price_per_million,
            "REPOPILOT_OUTPUT_PRICE_PER_MILLION",
        )
        cached_input_price = price_value(
            args.cached_input_price_per_million,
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
            or os.getenv("REPOPILOT_PRICE_CURRENCY", "")
            or "USD"
        ).upper()
        pricing = {
            "input_price_per_million": input_price,
            "output_price_per_million": output_price,
            "cached_input_price_per_million": cached_input_price,
            "price_currency": price_currency,
        }
        dataset_name, cases = load_dataset(args.dataset, repo_override=args.repo_root)
        if args.case_ids:
            requested = set(args.case_ids)
            available = {case.case_id for case in cases}
            unknown = sorted(requested - available)
            if unknown:
                raise ValueError(f"Unknown --case-id value(s): {', '.join(unknown)}")
            cases = [case for case in cases if case.case_id in requested]
        if args.max_cases is not None:
            if args.max_cases < 1:
                raise ValueError("--max-cases must be positive")
            cases = cases[: args.max_cases]

        if args.provider == "openai":
            base_url = (
                args.base_url
                or os.getenv("REPOPILOT_BASE_URL", "")
                or os.getenv("LLM_BASE_URL", "")
                or os.getenv("OPENAI_BASE_URL", "")
            )
            model = args.model or os.getenv("REPOPILOT_MODEL", "") or os.getenv("LLM_MODEL", "")
            api_key = (
                os.getenv(args.api_key_env, "")
                or os.getenv("LLM_API_KEY", "")
                or os.getenv("OPENAI_API_KEY", "")
            )
            provider_factory = lambda case: OpenAICompatibleProvider(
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
            provider_name = f"openai-compatible:{model}" + (
                ":reasoning" if reasoning_enabled else ""
            )
        else:
            provider_factory = lambda case: HeuristicDemoProvider(case.issue)
            provider_name = "heuristic-demo"

        output = Path(args.output).expanduser().resolve()
        markdown_output = Path(args.markdown_output).expanduser().resolve()
        checkpoint = (
            Path(args.checkpoint).expanduser().resolve()
            if args.checkpoint
            else output.with_suffix(output.suffix + ".partial.json")
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        markdown_output.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)

        initial_results: list[CaseScore] = []
        if args.resume:
            if not checkpoint.is_file():
                raise ValueError(f"Checkpoint does not exist: {checkpoint}")
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            if saved.get("dataset") != dataset_name:
                raise ValueError("Checkpoint dataset does not match --dataset")
            if saved.get("provider") != provider_name:
                raise ValueError("Checkpoint provider does not match the selected model/provider")
            if saved.get("pricing") is not None and saved.get("pricing") != pricing:
                raise ValueError("Checkpoint pricing does not match the selected pricing")
            saved_context = saved.get(
                "context",
                {"mode": "full", "recent_tool_groups": 2},
            )
            if saved_context != context_config:
                raise ValueError("Checkpoint context configuration does not match")
            saved_agent = saved.get(
                "agent",
                {
                    "mode": "react",
                    "max_model_requests": None,
                    "max_uncached_prompt_tokens": None,
                },
            )
            if saved_agent != agent_config:
                raise ValueError("Checkpoint agent configuration does not match")
            raw_cases = saved.get("cases", [])
            if not isinstance(raw_cases, list):
                raise ValueError("Checkpoint cases must be a list")
            initial_results = [CaseScore(**item) for item in raw_cases]
            if args.retry_failed:
                initial_results = [item for item in initial_results if item.passed]

        def save_checkpoint(results: list[CaseScore]) -> None:
            payload = {
                "dataset": dataset_name,
                "provider": provider_name,
                "pricing": pricing,
                "context": context_config,
                "agent": agent_config,
                "completed_cases": len(results),
                "cases": [item.to_dict() for item in results],
            }
            temporary = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            temporary.replace(checkpoint)
            latest = results[-1]
            print(
                f"Case {len(results):02d}: {latest.case_id} "
                f"{'PASS' if latest.passed else 'FAIL'} "
                f"({latest.tool_calls} tools, {latest.duration_ms} ms)",
                flush=True,
            )

        summary = run_evaluation(
            dataset_name,
            cases,
            provider_name,
            provider_factory,
            initial_results=initial_results,
            on_case_complete=save_checkpoint,
            context_mode=context_mode,
            recent_tool_groups=recent_tool_groups,
            agent_mode=agent_mode,
            max_model_requests=max_model_requests,
            max_uncached_prompt_tokens=max_uncached_prompt_tokens,
        )
        output.write_text(
            json.dumps(summary.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        markdown_output.write_text(render_evaluation_markdown(summary), encoding="utf-8")

        print(f"Dataset: {summary.dataset}")
        print(f"Provider: {summary.provider}")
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
        print(f"Pass rate: {summary.passed_cases}/{summary.total_cases} ({summary.pass_rate:.1%})")
        print(f"Challenge pass rate: {summary.challenge_pass_rate:.1%}")
        print(f"False-positive rate: {summary.false_positive_rate:.1%}")
        print(f"Mean path recall: {summary.mean_path_recall:.1%}")
        print(f"Mean evidence-term recall: {summary.mean_term_recall:.1%}")
        print(f"Mean quality score: {summary.mean_quality_score:.3f}")
        if summary.model_requests:
            token_text = (
                str(summary.total_tokens)
                if summary.usage_reported_requests
                else "not reported"
            )
            print(
                f"Model requests: {summary.model_requests} | "
                f"Retries: {summary.model_retries} | Tokens: {token_text}"
            )
            if summary.estimated_cost is not None:
                print(
                    f"Estimated model cost: {summary.estimated_cost:.8f} "
                    f"{summary.cost_currency}"
                )
        print(f"JSON report: {output}")
        print(f"Markdown report: {markdown_output}")
        print(f"Checkpoint: {checkpoint}")
        return 1 if summary.pass_rate < args.fail_under else 0
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


if __name__ == "__main__":
    raise SystemExit(main())
