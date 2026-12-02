"""Model providers: a real OpenAI-compatible client and an explicit offline demo."""

from __future__ import annotations

from collections import Counter
import json
import re
import time
from typing import Any, Callable, Protocol
from urllib import error, parse, request
import uuid

from .models import ModelDecision, ModelRequestEvent, ToolCall


class ModelAPIError(RuntimeError):
    """Structured HTTP failure from a model endpoint."""

    def __init__(self, status_code: int, details: str, retryable: bool = False):
        self.status_code = int(status_code)
        self.details = details
        self.retryable = bool(retryable)
        super().__init__(f"Model API returned HTTP {self.status_code}: {details}")


class ProviderConfigurationError(ValueError):
    """Invalid provider settings that cannot succeed without user correction."""


class ModelProvider(Protocol):
    name: str

    def next_decision(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelDecision: ...


class OpenAICompatibleProvider:
    """Minimal Chat Completions tool-calling client using the Python standard library."""

    name = "openai-compatible"
    RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: int = 90,
        max_retries: int = 1,
        retry_backoff_seconds: float = 1.0,
        input_price_per_million: float | None = None,
        output_price_per_million: float | None = None,
        cached_input_price_per_million: float | None = None,
        price_currency: str = "USD",
        reasoning_enabled: bool = False,
        on_request: Callable[[ModelRequestEvent], None] | None = None,
    ):
        if not base_url or not model:
            raise ValueError("base_url and model are required")
        if timeout_seconds < 1 or timeout_seconds > 600:
            raise ValueError("timeout_seconds must be between 1 and 600")
        if max_retries < 0 or max_retries > 3:
            raise ValueError("max_retries must be between 0 and 3")
        if retry_backoff_seconds < 0 or retry_backoff_seconds > 30:
            raise ValueError("retry_backoff_seconds must be between 0 and 30")
        for name, value in (
            ("input_price_per_million", input_price_per_million),
            ("output_price_per_million", output_price_per_million),
            ("cached_input_price_per_million", cached_input_price_per_million),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} must not be negative")
        api_key = api_key.strip()
        if api_key and any(not 33 <= ord(character) <= 126 for character in api_key):
            raise ProviderConfigurationError(
                "api_key must contain only printable ASCII characters; replace any "
                "Chinese placeholder text, full-width punctuation or embedded whitespace"
            )
        self.endpoint = self._chat_endpoint(base_url)
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.input_price_per_million = input_price_per_million
        self.output_price_per_million = output_price_per_million
        self.cached_input_price_per_million = cached_input_price_per_million
        self.price_currency = price_currency.strip().upper() or "USD"
        self.reasoning_enabled = reasoning_enabled
        self.on_request = on_request
        self.request_events: list[ModelRequestEvent] = []
        self._last_attempts = 0

    def set_request_callback(
        self,
        callback: Callable[[ModelRequestEvent], None] | None,
    ) -> None:
        self.on_request = callback

    @staticmethod
    def _chat_endpoint(base_url: str) -> str:
        cleaned = base_url.strip().rstrip("/")
        try:
            parsed = parse.urlsplit(cleaned)
        except ValueError as exc:
            raise ProviderConfigurationError(
                "base_url must be a plain http(s) URL without Markdown link syntax; "
                f"received {base_url!r}"
            ) from exc
        if (
            parsed.scheme.lower() not in {"http", "https"}
            or not parsed.netloc
            or parsed.query
            or parsed.fragment
        ):
            raise ProviderConfigurationError(
                "base_url must be a plain http(s) URL without Markdown link syntax; "
                f"received {base_url!r}"
            )
        if cleaned.endswith("/chat/completions"):
            return cleaned
        return f"{cleaned}/chat/completions"

    def next_decision(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelDecision:
        payload_data: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
        }
        if self.reasoning_enabled:
            payload_data["reasoning"] = {"enabled": True}
        if tools:
            payload_data["tools"] = tools
            payload_data["tool_choice"] = "auto"
        payload = json.dumps(payload_data, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        outbound = request.Request(self.endpoint, data=payload, headers=headers, method="POST")
        started = time.perf_counter()
        self._last_attempts = 0
        body: dict[str, Any] | None = None
        try:
            body = self._send_with_retry(outbound)
            message = body["choices"][0]["message"]
            if not isinstance(message, dict):
                raise TypeError("message must be an object")
        except Exception as exc:
            if isinstance(exc, RuntimeError):
                failure = exc
            else:
                failure = RuntimeError(
                    "Model request/response handling failed before a valid assistant "
                    f"message was available ({type(exc).__name__}: {exc}); "
                    f"response body: {str(body)[:1000]}"
                )
            self._record_request(
                self._request_event(
                    body,
                    status="error",
                    duration_ms=int((time.perf_counter() - started) * 1000),
                    error_text=str(failure),
                )
            )
            if failure is exc:
                raise
            raise failure from exc

        calls = []
        for item in message.get("tool_calls") or []:
            function = item.get("function", {})
            raw_arguments = function.get("arguments", "{}")
            try:
                arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
            except json.JSONDecodeError:
                arguments = {"_invalid_json": raw_arguments}
            calls.append(
                ToolCall(
                    id=item.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                    name=str(function.get("name", "")),
                    arguments=arguments if isinstance(arguments, dict) else {},
                )
            )
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
        self._record_request(
            self._request_event(
                body,
                status="success",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return ModelDecision(tool_calls=calls, final_text=content if not calls else None, raw_message=message)

    def _send_with_retry(self, outbound: request.Request) -> dict[str, Any]:
        for attempt in range(self.max_retries + 1):
            self._last_attempts = attempt + 1
            try:
                with request.urlopen(outbound, timeout=self.timeout_seconds) as response:
                    return json.loads(response.read().decode("utf-8"))
            except error.HTTPError as exc:
                retryable = exc.code in self.RETRYABLE_HTTP_CODES
                if retryable and attempt < self.max_retries:
                    retry_after = self._retry_after_seconds(exc)
                    exc.close()
                    self._wait_before_retry(attempt, minimum_seconds=retry_after)
                    continue
                details = exc.read().decode("utf-8", errors="replace")[:1000]
                raise ModelAPIError(exc.code, details, retryable=retryable) from exc
            except (error.URLError, TimeoutError) as exc:
                if attempt < self.max_retries:
                    self._wait_before_retry(attempt)
                    continue
                raise RuntimeError(
                    f"Model API request failed after {attempt + 1} attempt(s): {exc}"
                ) from exc
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Model API returned invalid JSON: {exc}") from exc
        raise RuntimeError("Model API request failed without a response")

    def _request_event(
        self,
        body: dict[str, Any] | None,
        status: str,
        duration_ms: int,
        error_text: str | None = None,
    ) -> ModelRequestEvent:
        usage = body.get("usage", {}) if isinstance(body, dict) else {}
        if not isinstance(usage, dict):
            usage = {}

        def optional_int(*keys: str) -> int | None:
            for key in keys:
                value = usage.get(key)
                if value is not None:
                    try:
                        return max(0, int(value))
                    except (TypeError, ValueError):
                        return None
            return None

        prompt_tokens = optional_int("prompt_tokens", "input_tokens")
        completion_tokens = optional_int("completion_tokens", "output_tokens")
        total_tokens = optional_int("total_tokens")
        if total_tokens is None and (
            prompt_tokens is not None or completion_tokens is not None
        ):
            total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
        cached_tokens = None
        if isinstance(details, dict) and details.get("cached_tokens") is not None:
            try:
                cached_tokens = max(0, int(details["cached_tokens"]))
            except (TypeError, ValueError):
                cached_tokens = None
        attempts = max(1, self._last_attempts)
        return ModelRequestEvent(
            model=self.model,
            status=status,
            duration_ms=max(0, duration_ms),
            attempts=attempts,
            retries=max(0, attempts - 1),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cached_prompt_tokens=cached_tokens,
            error=error_text[:1000] if error_text else None,
        )

    def _record_request(self, event: ModelRequestEvent) -> None:
        self.request_events.append(event)
        if self.on_request is not None:
            self.on_request(event)

    @staticmethod
    def _retry_after_seconds(exc: error.HTTPError) -> float:
        raw = exc.headers.get("Retry-After") if exc.headers is not None else None
        if raw is None:
            return 0.0
        try:
            # Bound provider-controlled delays so a malformed or extreme header
            # cannot stall one model request indefinitely.
            return min(30.0, max(0.0, float(raw)))
        except (TypeError, ValueError):
            return 0.0

    def _wait_before_retry(self, attempt: int, minimum_seconds: float = 0.0) -> None:
        delay = max(minimum_seconds, self.retry_backoff_seconds * (2**attempt))
        if delay:
            time.sleep(delay)


class HeuristicDemoProvider:
    """Deterministic offline investigator used for smoke tests and first-run demos.

    This is intentionally named and reported as a heuristic provider; it does not
    pretend to offer LLM reasoning.
    """

    name = "heuristic-demo"

    CHINESE_HINTS = {
        "用户": ["user_id", "default_user", "session_id"],
        "会话": ["session_id", "chat_history", "global_session_id"],
        "聊天": ["chat_history", "global_session_id", "task_agent"],
        "状态": ["SharedState", "appointment_history", "state"],
        "串": ["global_session_id", "SharedState", "default_user"],
        "互相影响": ["global_session_id", "appointment_history", "SharedState"],
        "预约": ["appointment_history", "AppointmentAgent", "save_appointment"],
        "天气": ["weather", "api_key", "晴朗"],
        "推荐": ["recommendation", "TODO", "recommendations = []"],
        "偏好": ["PreferenceManager", "default_user", "user_preferences"],
        "记忆": ["InMemoryChatMessageHistory", "chat_history", "session_id"],
        "重启": ["InMemoryChatMessageHistory", "chat_history", "clear()"],
        "测试": ["test_session", "session_id", "test_"],
        "异常": ["except Exception", "return None", "pass"],
        "吞掉": ["except Exception", "return None", "pass"],
        "取消": ["cancel_appointment", "user_id", "authorization"],
        "权限": ["authorization", "user_id", "cancel_appointment"],
        "SQL": ["execute(", "SELECT", "query"],
        "注入": ["execute(", "SELECT", "f\""],
        "密钥": ["api_key", "logger", "print("],
        "日志": ["logger", "api_key", "password"],
        "未实现": ["TODO", "recommendations = []", "return []"],
    }
    STOPWORDS = {
        "this",
        "that",
        "with",
        "from",
        "when",
        "then",
        "issue",
        "bug",
        "using",
        "可能",
        "问题",
    }
    GENERIC_MARKERS = {"用户", "预约"}
    QUERY_PRIORITY = {
        "global_session_id": 0,
        "task_agent": 1,
        "SharedState": 2,
        "appointment_history": 3,
        "session_id": 4,
        "chat_history": 5,
        "InMemoryChatMessageHistory": 6,
        "default_user": 7,
        "user_id": 8,
        "TODO": 9,
        "except Exception": 10,
        "cancel_appointment": 10,
        "authorization": 10,
        "execute(": 10,
        "api_key": 10,
        "test_session": 10,
    }

    def __init__(self, issue: str):
        self.issue = issue
        self.phase = "overview"
        self.queries, self.primary_queries = self._extract_query_groups(issue)
        self.query_index = 0
        self.matches: list[dict[str, Any]] = []
        self.read_queue: list[tuple[str, int]] = []
        self.read_results: list[dict[str, Any]] = []
        self.test_result: dict[str, Any] | None = None
        self.test_execution_result: dict[str, Any] | None = None
        self._last_consumed_tool_call_id: str | None = None

    def restore_from_messages(self, messages: list[dict[str, Any]]) -> None:
        """Rebuild demo-provider cursors from persisted tool observations."""
        self.phase = "overview"
        self.query_index = 0
        self.matches = []
        self.read_queue = []
        self.read_results = []
        self.test_result = None
        self.test_execution_result = None
        self._last_consumed_tool_call_id = None
        tool_names: list[str] = []
        for message in messages:
            if message.get("role") != "tool":
                continue
            tool_names.append(str(message.get("name", "")))
            self._consume_tool_message(message)

        search_count = tool_names.count("search_code")
        self.query_index = min(search_count, len(self.queries))
        if "git_log" in tool_names:
            self.phase = "finish"
        elif "run_tests" in tool_names:
            self.phase = "git"
        elif "find_tests" in tool_names:
            self.phase = "maybe_run_tests"
        elif "read_file" in tool_names:
            self._prepare_reads()
            read_paths = {
                str(result.get("path", ""))
                for result in self.read_results
                if result.get("path")
            }
            self.read_queue = [
                item for item in self.read_queue if item[0] not in read_paths
            ]
            self.phase = "read"
        elif search_count:
            self.phase = "search"
        elif "list_files" in tool_names:
            self.phase = "search"
        elif "project_overview" in tool_names:
            self.phase = "files"

    def next_decision(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelDecision:
        self._consume_latest_tool_result(messages)
        if self.phase == "overview":
            self.phase = "files"
            return self._call("project_overview", {})
        if self.phase == "files":
            self.phase = "search"
            return self._call("list_files", {"pattern": "*", "max_results": 120})
        if self.phase == "search":
            if self.query_index < len(self.queries):
                query = self.queries[self.query_index]
                self.query_index += 1
                return self._call("search_code", {"query": query, "max_results": 20})
            self._prepare_reads()
            self.phase = "read"
        if self.phase == "read":
            if self.read_queue:
                path, line = self.read_queue.pop(0)
                return self._call(
                    "read_file",
                    {"path": path, "start_line": max(1, line - 12), "end_line": line + 24},
                )
            self.phase = "tests"
        if self.phase == "tests":
            self.phase = "maybe_run_tests"
            test_query = next(
                (preferred for preferred in ("session_id", "state", "appointment_history") if preferred in self.queries),
                self.queries[0],
            )
            return self._call("find_tests", {"query": test_query, "max_results": 20})
        if self.phase == "maybe_run_tests":
            self.phase = "git"
            available = {
                item.get("function", {}).get("name")
                for item in tools
                if isinstance(item, dict)
            }
            test_matches = (self.test_result or {}).get("matches", [])
            if "run_tests" in available and test_matches:
                target = str(test_matches[0].get("path", ""))
                if target:
                    return self._call("run_tests", {"target": target, "framework": "auto"})
        if self.phase == "git":
            self.phase = "finish"
            return self._call("git_log", {"max_count": 8})
        return ModelDecision(final_text=json.dumps(self._build_report(), ensure_ascii=False))

    @staticmethod
    def _call(name: str, arguments: dict[str, Any]) -> ModelDecision:
        call_id = f"demo_{uuid.uuid4().hex[:10]}"
        raw = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
                }
            ],
        }
        return ModelDecision(tool_calls=[ToolCall(call_id, name, arguments)], raw_message=raw)

    def _consume_latest_tool_result(self, messages: list[dict[str, Any]]) -> None:
        if not messages or messages[-1].get("role") != "tool":
            return
        self._consume_tool_message(messages[-1])

    def _consume_tool_message(self, message: dict[str, Any]) -> None:
        tool_call_id = str(message.get("tool_call_id", ""))
        if tool_call_id and tool_call_id == self._last_consumed_tool_call_id:
            return
        if tool_call_id:
            self._last_consumed_tool_call_id = tool_call_id
        try:
            result = json.loads(message.get("content", "{}"))
        except json.JSONDecodeError:
            return
        name = message.get("name")
        if name == "search_code":
            query = result.get("query", "")
            for match in result.get("matches", []):
                if isinstance(match, dict):
                    self.matches.append({**match, "query": query})
        elif name == "read_file":
            self.read_results.append(result)
        elif name == "find_tests":
            self.test_result = result
        elif name == "run_tests":
            self.test_execution_result = result

    def _prepare_reads(self) -> None:
        counts = Counter(match.get("path", "") for match in self.matches if match.get("path"))
        ranked_paths: list[str] = []
        for match in sorted(
            self.matches,
            key=lambda item: (
                self.QUERY_PRIORITY.get(str(item.get("query", "")), 100),
                0 if str(item.get("path", "")).startswith(("api/", "agents/")) else 1,
                str(item.get("path", "")),
                int(item.get("line", 1)),
            ),
        ):
            path = str(match.get("path", ""))
            if path and path not in ranked_paths:
                ranked_paths.append(path)
        for path, _ in counts.most_common():
            if path and path not in ranked_paths:
                ranked_paths.append(path)
        selected = ranked_paths[:4]
        for path in selected:
            first = next(match for match in self.matches if match.get("path") == path)
            self.read_queue.append((path, int(first.get("line", 1))))

    def _extract_query_groups(self, issue: str) -> tuple[list[str], list[str]]:
        queries: list[str] = []
        primary: list[str] = []
        for marker, hints in self.CHINESE_HINTS.items():
            if marker in issue:
                queries.extend(hints)
                if marker not in self.GENERIC_MARKERS:
                    primary.extend(hints)
        identifiers = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", issue)
        identifiers = [
            identifier for identifier in identifiers if identifier.lower() not in self.STOPWORDS
        ]
        queries.extend(identifiers)
        primary.extend(identifiers)
        deduplicated = []
        for query in queries:
            if query not in deduplicated:
                deduplicated.append(query)
        deduplicated.sort(key=lambda query: self.QUERY_PRIORITY.get(query, 50))
        selected = deduplicated[:6] or ["TODO", "session_id", "state"]
        selected_primary = [query for query in selected if query in primary]
        return selected, selected_primary

    def _build_report(self) -> dict[str, Any]:
        supported_queries = {
            str(match.get("query", ""))
            for match in self.matches
            if match.get("path")
        }
        if not self.primary_queries or not supported_queries.intersection(self.primary_queries):
            return {
                "summary": "No repository evidence matched the issue-specific concepts strongly enough to support a diagnosis.",
                "outcome": "insufficient_evidence",
                "issue_type": "insufficient_evidence",
                "severity": "unknown",
                "root_causes": [],
                "evidence": [],
                "missing_information": [
                    "The referenced component may be absent from this repository or described using different terminology."
                ],
                "recommended_tests": [],
                "recommended_fix": [],
                "confidence": 0.2,
                "limitations": [
                    "Generic repository matches were intentionally rejected as unrelated evidence.",
                    "This report was generated by the explicit heuristic-demo provider, not an LLM."
                ],
            }
        evidence = []
        seen: set[tuple[str, int]] = set()
        ranked_matches = sorted(
            self.matches,
            key=lambda item: (
                self.QUERY_PRIORITY.get(str(item.get("query", "")), 100),
                0 if str(item.get("path", "")).startswith(("api/", "agents/")) else 1,
                str(item.get("path", "")),
                int(item.get("line", 1)),
            ),
        )
        query_counts: Counter[str] = Counter()
        path_counts: Counter[str] = Counter()
        for match in ranked_matches:
            key = (str(match.get("path", "")), int(match.get("line", 1)))
            if not key[0] or key in seen:
                continue
            query = str(match.get("query", ""))
            if query_counts[query] >= 2 or path_counts[key[0]] >= 3:
                continue
            seen.add(key)
            query_counts[query] += 1
            path_counts[key[0]] += 1
            finding = self._finding_for_query(query)
            evidence.append(
                {
                    "path": key[0],
                    "line": key[1],
                    "finding": finding,
                    "snippet": str(match.get("text", ""))[:300],
                }
            )
            if len(evidence) >= 8:
                break

        all_text = "\n".join(str(match.get("text", "")) for match in self.matches)
        causes = []
        fixes = []
        if "global_session_id" in all_text or "task_agent =" in all_text:
            causes.append("A process-global session or agent instance may share mutable state across users.")
            fixes.append("Resolve the agent and state by authenticated user_id and thread_id instead of a global session.")
        if "default_user" in all_text:
            causes.append("Long-term records may collapse multiple users into the default_user profile.")
            fixes.append("Persist the real user_id and enforce user-scoped reads and writes.")
        if "InMemoryChatMessageHistory" in all_text or "appointment_history" in all_text:
            causes.append("Conversation or task state is held in process memory and cannot be reliably isolated or resumed.")
            fixes.append("Persist thread messages and task state, keyed by thread_id, with explicit reset semantics.")
        if "TODO" in all_text or "recommendations = []" in all_text:
            causes.append("The reported behavior may depend on an unfinished code path.")
            fixes.append("Complete the code path and add an integration test that proves its observable behavior.")
        if "except Exception" in all_text and "return None" in all_text:
            causes.append("A broad exception handler may hide failures by returning an ambiguous fallback value.")
            fixes.append("Catch expected exceptions explicitly and preserve error context in logs or typed results.")
        if "cancel_appointment" in all_text and "authorization" not in all_text:
            causes.append("The cancellation path may not perform an explicit authorization check.")
            fixes.append("Require authenticated user identity and verify appointment ownership before cancellation.")
        if "execute(" in all_text and "SELECT" in all_text:
            causes.append("The database query path should be checked for string interpolation and SQL injection.")
            fixes.append("Use parameterized SQL and add hostile-input regression tests.")
        if "api_key" in all_text and ("logger" in all_text or "print(" in all_text):
            causes.append("A credential may be included in application logs.")
            fixes.append("Redact secrets and test that logs never contain configured credentials.")
        if not causes:
            causes.append("The offline investigator found related code, but an LLM-backed investigation is needed for semantic diagnosis.")
            fixes.append("Review the cited files and rerun with an OpenAI-compatible provider for deeper analysis.")

        test_matches = (self.test_result or {}).get("matches", [])
        recommended_tests = [
            "Add a regression test that reproduces the issue before applying a fix.",
            "Add a two-session isolation test and assert final persisted state independently.",
        ]
        if not test_matches:
            recommended_tests.append("No directly related test was found; add an integration test around the affected entry point.")
        return {
            "summary": "Offline bounded investigation found code paths related to the reported issue.",
            "outcome": "supported",
            "issue_type": "state_or_behavior_defect",
            "severity": "high" if any("global" in cause.lower() or "multiple users" in cause.lower() for cause in causes) else "medium",
            "root_causes": causes,
            "evidence": evidence,
            "missing_information": ["Runtime logs and an exact reproduction sequence were not supplied."],
            "recommended_tests": recommended_tests,
            "recommended_fix": fixes,
            "confidence": 0.72 if evidence else 0.25,
            "limitations": [
                "This report was generated by the explicit heuristic-demo provider, not an LLM.",
                (
                    "A specifically authorized test target was executed; no arbitrary shell command was available."
                    if self.test_execution_result is not None
                    else "No tests or arbitrary shell commands were executed; all repository tools were read-only."
                ),
            ],
        }

    @staticmethod
    def _finding_for_query(query: str) -> str:
        findings = {
            "global_session_id": "A process-global session identifier participates in request handling.",
            "task_agent": "A shared task-agent instance participates in request handling.",
            "SharedState": "The routing state is represented by a mutable shared-state object.",
            "appointment_history": "Appointment task slots are stored in mutable in-process state.",
            "session_id": "Session identity is used by this code path and must be checked for isolation.",
            "chat_history": "Conversation history is held or accessed by this code path.",
            "InMemoryChatMessageHistory": "Conversation history uses an in-memory implementation.",
            "default_user": "User data is associated with a hard-coded default profile.",
            "user_id": "This code path reads or writes user identity.",
            "TODO": "The related code path is explicitly marked unfinished.",
            "except Exception": "A broad exception handler is present in the related code path.",
            "return None": "The failure path returns an ambiguous None value.",
            "cancel_appointment": "This code path performs appointment cancellation.",
            "authorization": "This code path refers to an authorization control.",
            "execute(": "This code path executes a database query.",
            "SELECT": "A SQL SELECT statement is constructed in this code path.",
            "api_key": "This code path accesses an API credential.",
            "logger": "This code path writes application logs.",
            "test_session": "This test code refers to session behavior.",
        }
        return findings.get(query, f"Code matched investigation term '{query}'.")
