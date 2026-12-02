"""Constrained, read-only repository inspection tools."""

from __future__ import annotations

from collections import Counter
import fnmatch
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Iterable


class ToolError(RuntimeError):
    """A rejected or failed repository-tool request."""


_IGNORED_DIRECTORIES = {
    ".git",
    ".hg",
    ".svn",
    ".repopilot",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "venv",
}
_BINARY_SUFFIXES = {
    ".7z", ".avi", ".bin", ".bmp", ".class", ".db", ".dll", ".doc",
    ".docx", ".dylib", ".exe", ".gif", ".gz", ".ico", ".jar", ".jpeg",
    ".jpg", ".lockb", ".mov", ".mp3", ".mp4", ".o", ".obj", ".pdf",
    ".png", ".pyc", ".so", ".sqlite", ".sqlite3", ".tar", ".tif",
    ".tiff", ".ttf", ".wav", ".webm", ".woff", ".woff2", ".xlsx", ".zip",
}
_MAX_TEXT_BYTES = 2 * 1024 * 1024
_MAX_OUTPUT_CHARS = 24_000


class RepoInspector:
    """Expose a small allowlist of repository-local, read-only operations."""

    def __init__(
        self,
        root: str | Path,
        *,
        allow_tests: bool = False,
        test_timeout_seconds: int = 60,
    ) -> None:
        candidate = Path(root).expanduser().resolve()
        if not candidate.exists() or not candidate.is_dir():
            raise ValueError(f"Repository root is not a directory: {candidate}")
        if not 1 <= test_timeout_seconds <= 300:
            raise ValueError("test_timeout_seconds must be between 1 and 300")
        self.root = candidate
        self.allow_tests = allow_tests
        self.test_timeout_seconds = test_timeout_seconds
        self.definitions = self._build_definitions()

    def _build_definitions(self) -> list[dict[str, Any]]:
        definitions: list[dict[str, Any]] = [
            self._definition(
                "project_overview",
                "Summarize repository shape, extensions, top-level entries, and Git presence.",
                {},
            ),
            self._definition(
                "list_files",
                "List repository-relative file paths matching one glob pattern.",
                {
                    "pattern": {"type": "string", "description": "Glob such as src/**/*.py; default *."},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 500},
                },
            ),
            self._definition(
                "search_code",
                "Search text files for a literal code term, optionally returning bounded surrounding context.",
                {
                    "query": {"type": "string", "minLength": 1},
                    "path_glob": {"type": "string", "description": "Optional repository-relative glob."},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 100},
                    "context_lines": {"type": "integer", "minimum": 0, "maximum": 12},
                },
                required=["query"],
            ),
            self._definition(
                "read_file",
                "Read a bounded line range from one repository text file.",
                {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                required=["path"],
            ),
            self._definition(
                "find_tests",
                "Find test files and optional literal matches related to a term.",
                {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 100},
                },
            ),
            self._definition(
                "git_log",
                "Read a bounded recent Git commit log when the repository has Git metadata.",
                {"max_count": {"type": "integer", "minimum": 1, "maximum": 30}},
            ),
        ]
        if self.allow_tests:
            definitions.append(
                self._definition(
                    "run_tests",
                    "Run one explicit repository test file using pytest or unittest. No shell command is accepted.",
                    {
                        "target": {"type": "string"},
                        "framework": {"type": "string", "enum": ["auto", "pytest", "unittest"]},
                    },
                    required=["target"],
                )
            )
        return definitions

    @staticmethod
    def _definition(
        name: str,
        description: str,
        properties: dict[str, Any],
        *,
        required: list[str] | None = None,
    ) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required or [],
                    "additionalProperties": False,
                },
            },
        }

    def execute(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            raise ToolError("Tool arguments must be a JSON object")
        try:
            if name == "project_overview":
                return self.project_overview()
            if name == "list_files":
                return self.list_files(
                    pattern=str(arguments.get("pattern", "*")),
                    max_results=int(arguments.get("max_results", 120)),
                )
            if name == "search_code":
                return self.search_code(
                    query=str(arguments.get("query", "")),
                    path_glob=(
                        str(arguments["path_glob"])
                        if arguments.get("path_glob")
                        else None
                    ),
                    max_results=int(arguments.get("max_results", 20)),
                    context_lines=int(arguments.get("context_lines", 0)),
                )
            if name == "read_file":
                return self.read_file(
                    path=str(arguments.get("path", "")),
                    start_line=int(arguments.get("start_line", 1)),
                    end_line=(
                        int(arguments["end_line"])
                        if arguments.get("end_line") is not None
                        else None
                    ),
                )
            if name == "find_tests":
                return self.find_tests(
                    query=str(arguments.get("query", "")),
                    max_results=int(arguments.get("max_results", 20)),
                )
            if name == "git_log":
                return self.git_log(max_count=int(arguments.get("max_count", 8)))
            if name == "run_tests" and self.allow_tests:
                return self.run_tests(
                    target=str(arguments.get("target", "")),
                    framework=str(arguments.get("framework", "auto")),
                )
        except (TypeError, ValueError) as exc:
            raise ToolError(f"Invalid arguments for {name}: {exc}") from exc
        raise ToolError(f"Unknown or unavailable tool: {name}")

    def project_overview(self) -> dict[str, Any]:
        files = list(self._iter_files())[:500]
        extensions = Counter(path.suffix.casefold() or "<none>" for path, _ in files)
        top_level = sorted(
            item.name for item in self.root.iterdir() if item.name not in _IGNORED_DIRECTORIES
        )[:80]
        return {
            "root_name": self.root.name,
            "file_count_sampled": len(files),
            "extensions": dict(sorted(extensions.items(), key=lambda pair: (-pair[1], pair[0]))),
            "top_level": top_level,
            "has_git": (self.root / ".git").exists(),
        }

    def list_files(self, pattern: str = "*", max_results: int = 120) -> dict[str, Any]:
        self._bounded(max_results, 1, 500, "max_results")
        pattern = pattern.strip() or "*"
        matches = [relative for _, relative in self._iter_files() if self._glob(relative, pattern)]
        return {
            "pattern": pattern,
            "files": matches[:max_results],
            "truncated": len(matches) > max_results,
        }

    def search_code(
        self,
        query: str,
        path_glob: str | None = None,
        max_results: int = 20,
        context_lines: int = 0,
    ) -> dict[str, Any]:
        query = query.strip()
        if not query:
            raise ToolError("search_code query must not be empty")
        self._bounded(max_results, 1, 100, "max_results")
        self._bounded(context_lines, 0, 12, "context_lines")
        if context_lines:
            max_results = min(max_results, 20)
        matches: list[dict[str, Any]] = []
        for path, relative in self._iter_files():
            if path_glob and not self._glob(relative, path_glob):
                continue
            lines = self._read_text_lines(path)
            if lines is None:
                continue
            for number, line in enumerate(lines, 1):
                if query not in line:
                    continue
                match: dict[str, Any] = {
                    "path": relative,
                    "line": number,
                    "text": line[:500],
                }
                if context_lines:
                    start = max(1, number - context_lines)
                    end = min(len(lines), number + context_lines)
                    match.update(
                        {
                            "context_start_line": start,
                            "context_end_line": end,
                            "context": "\n".join(
                                f"{line_number}: {lines[line_number - 1]}"
                                for line_number in range(start, end + 1)
                            )[:4_000],
                        }
                    )
                matches.append(match)
                if len(matches) >= max_results:
                    return {
                        "query": query,
                        "path_glob": path_glob,
                        "context_lines": context_lines,
                        "matches": matches,
                        "truncated": True,
                    }
        return {
            "query": query,
            "path_glob": path_glob,
            "context_lines": context_lines,
            "matches": matches,
            "truncated": False,
        }

    def read_file(
        self,
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> dict[str, Any]:
        source, relative = self._resolve_file(path)
        self._bounded(start_line, 1, 10_000_000, "start_line")
        if end_line is None:
            end_line = start_line + 199
        if end_line < start_line:
            raise ToolError("end_line must be greater than or equal to start_line")
        if end_line - start_line + 1 > 400:
            raise ToolError("read_file is limited to 400 lines per call")
        lines = self._read_text_lines(source)
        if lines is None:
            raise ToolError(f"File is binary or too large to read: {relative}")
        if start_line > max(1, len(lines)):
            raise ToolError(f"start_line {start_line} is beyond end of file ({len(lines)} lines)")
        actual_end = min(end_line, len(lines))
        content = "\n".join(
            f"{number}: {lines[number - 1]}"
            for number in range(start_line, actual_end + 1)
        )
        return {
            "path": relative,
            "start_line": start_line,
            "end_line": actual_end,
            "total_lines": len(lines),
            "content": content[:_MAX_OUTPUT_CHARS],
            "truncated": len(content) > _MAX_OUTPUT_CHARS or actual_end < end_line,
        }

    def read_evidence_line(self, path: str, line: int) -> tuple[str, str]:
        source, relative = self._resolve_file(path)
        lines = self._read_text_lines(source)
        if lines is None:
            raise ToolError(f"File is binary or too large to read: {relative}")
        if line < 1 or line > len(lines):
            raise ToolError(f"Evidence line {line} is outside {relative} (1-{len(lines)})")
        return relative, lines[line - 1]

    def read_evidence_range(
        self,
        path: str,
        start_line: int,
        end_line: int,
        max_lines: int = 6,
    ) -> tuple[str, str]:
        if end_line < start_line:
            raise ToolError("Evidence end_line must be greater than or equal to line")
        if end_line - start_line + 1 > max_lines:
            raise ToolError(f"Evidence ranges are limited to {max_lines} lines")
        source, relative = self._resolve_file(path)
        lines = self._read_text_lines(source)
        if lines is None:
            raise ToolError(f"File is binary or too large to read: {relative}")
        if start_line < 1 or end_line > len(lines):
            raise ToolError(
                f"Evidence range {start_line}-{end_line} is outside {relative} "
                f"(1-{len(lines)})"
            )
        return relative, "\n".join(lines[start_line - 1 : end_line])

    def find_tests(self, query: str = "", max_results: int = 20) -> dict[str, Any]:
        self._bounded(max_results, 1, 100, "max_results")
        term = query.strip()
        matches: list[dict[str, Any]] = []
        for path, relative in self._iter_files():
            if not self._is_test_path(relative):
                continue
            lines = self._read_text_lines(path)
            if lines is None:
                continue
            if term:
                for number, line in enumerate(lines, 1):
                    if term in line:
                        matches.append({"path": relative, "line": number, "text": line[:500]})
                        break
            else:
                matches.append({"path": relative, "line": 1, "text": "test file"})
            if len(matches) >= max_results:
                break
        return {"query": query, "matches": matches, "truncated": len(matches) >= max_results}

    def git_log(self, max_count: int = 8) -> dict[str, Any]:
        self._bounded(max_count, 1, 30, "max_count")
        if not (self.root / ".git").exists():
            return {"has_git": False, "commits": []}
        completed = subprocess.run(
            ["git", "log", f"--max-count={max_count}", "--date=short", "--pretty=format:%h%x09%ad%x09%s"],
            cwd=self.root,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=15,
            check=False,
        )
        if completed.returncode != 0:
            raise ToolError(completed.stderr.strip() or "git log failed")
        commits = []
        for row in completed.stdout.splitlines():
            parts = row.split("\t", 2)
            if len(parts) == 3:
                commits.append({"commit": parts[0], "date": parts[1], "subject": parts[2]})
        return {"has_git": True, "commits": commits}

    def run_tests(self, target: str, framework: str = "auto") -> dict[str, Any]:
        if not self.allow_tests:
            raise ToolError("Test execution is disabled")
        source, relative = self._resolve_file(target)
        if not self._is_test_path(relative) or source.suffix.casefold() != ".py":
            raise ToolError("run_tests accepts only an explicit Python test file")
        if framework not in {"auto", "pytest", "unittest"}:
            raise ToolError("framework must be auto, pytest, or unittest")
        selected = framework
        if selected == "auto":
            text = source.read_text(encoding="utf-8", errors="replace")
            selected = "unittest" if "unittest" in text else "pytest"
        command = (
            [sys.executable, relative]
            if selected == "unittest"
            else [sys.executable, "-m", "pytest", relative]
        )
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                cwd=self.root,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=self.test_timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ToolError(f"Test timed out after {self.test_timeout_seconds}s") from exc
        return {
            "target": relative,
            "framework": selected,
            "passed": completed.returncode == 0,
            "returncode": completed.returncode,
            "duration_ms": int((time.perf_counter() - started) * 1000),
            "stdout": completed.stdout[-_MAX_OUTPUT_CHARS:],
            "stderr": completed.stderr[-_MAX_OUTPUT_CHARS:],
        }

    def workspace_signature(self) -> str:
        digest = hashlib.sha256()
        for path, relative in self._iter_files():
            digest.update(relative.encode("utf-8", errors="surrogatepass"))
            digest.update(b"\0")
            try:
                with path.open("rb") as handle:
                    while chunk := handle.read(64 * 1024):
                        digest.update(chunk)
            except OSError as exc:
                raise ToolError(f"Unable to hash {relative}: {exc}") from exc
            digest.update(b"\0")
        return digest.hexdigest()

    @staticmethod
    def summarize_result(result: dict[str, Any]) -> str:
        if "error" in result:
            return str(result["error"])[:300]
        if result.get("duplicate_suppressed"):
            return f"duplicate suppressed (step {result.get('duplicate_of_step')})"
        if "file_count_sampled" in result:
            return f"{result['file_count_sampled']} file(s) sampled"
        if isinstance(result.get("files"), list):
            return f"{len(result['files'])} file(s)"
        if isinstance(result.get("matches"), list):
            return f"{len(result['matches'])} match(es)"
        if "content" in result and "path" in result:
            return f"read {result['path']}:{result.get('start_line')}-{result.get('end_line')}"
        if isinstance(result.get("commits"), list):
            return f"{len(result['commits'])} commit(s)"
        if "passed" in result:
            return "tests passed" if result["passed"] else "tests failed"
        return str(result)[:300]

    def _iter_files(self) -> Iterable[tuple[Path, str]]:
        for current, directories, filenames in os.walk(self.root, followlinks=False):
            directories[:] = sorted(
                name
                for name in directories
                if name not in _IGNORED_DIRECTORIES
                and not (Path(current) / name).is_symlink()
            )
            for filename in sorted(filenames):
                path = Path(current) / filename
                if path.is_symlink():
                    continue
                try:
                    relative = path.relative_to(self.root).as_posix()
                except ValueError:
                    continue
                yield path, relative

    def _resolve_file(self, supplied: str) -> tuple[Path, str]:
        if not supplied.strip():
            raise ToolError("A repository-relative file path is required")
        raw = Path(supplied.replace("\\", "/"))
        if raw.is_absolute():
            raise ToolError("Absolute paths are not allowed")
        candidate = (self.root / raw).resolve()
        try:
            relative = candidate.relative_to(self.root).as_posix()
        except ValueError as exc:
            raise ToolError("Path escapes the repository root") from exc
        if not candidate.exists() or not candidate.is_file():
            raise ToolError(f"Repository file does not exist: {relative}")
        if any(part in _IGNORED_DIRECTORIES for part in Path(relative).parts):
            raise ToolError(f"Path is excluded from repository inspection: {relative}")
        return candidate, relative

    @staticmethod
    def _read_text_lines(path: Path) -> list[str] | None:
        try:
            if path.suffix.casefold() in _BINARY_SUFFIXES or path.stat().st_size > _MAX_TEXT_BYTES:
                return None
            raw = path.read_bytes()
        except OSError:
            return None
        if b"\x00" in raw[:8_192]:
            return None
        return raw.decode("utf-8", errors="replace").splitlines()

    @staticmethod
    def _glob(relative: str, pattern: str) -> bool:
        normalized = pattern.replace("\\", "/")
        # ``fnmatch`` treats ``**/`` as one-or-more directory components, while
        # users and model-generated tool calls expect recursive-glob semantics:
        # ``src/**/*.py`` must also match ``src/module.py``.  Try every form in
        # which a recursive directory segment consumes zero directories.
        patterns = {normalized}
        pending = [normalized]
        while pending:
            candidate = pending.pop()
            start = 0
            while (index := candidate.find("**/", start)) >= 0:
                collapsed = candidate[:index] + candidate[index + 3 :]
                if collapsed not in patterns:
                    patterns.add(collapsed)
                    pending.append(collapsed)
                start = index + 3
        name = Path(relative).name
        return any(
            fnmatch.fnmatch(relative, candidate) or fnmatch.fnmatch(name, candidate)
            for candidate in patterns
        )

    @staticmethod
    def _is_test_path(relative: str) -> bool:
        path = Path(relative)
        folded_parts = {part.casefold() for part in path.parts}
        name = path.name.casefold()
        return (
            bool(folded_parts.intersection({"test", "tests", "testing", "spec", "specs"}))
            or name.startswith("test_")
            or name.endswith(("_test.py", ".test.js", ".test.ts", ".spec.js", ".spec.ts"))
        )

    @staticmethod
    def _bounded(value: int, minimum: int, maximum: int, name: str) -> None:
        if value < minimum or value > maximum:
            raise ToolError(f"{name} must be between {minimum} and {maximum}")
