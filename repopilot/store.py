"""SQLite persistence for investigation runs and incremental tool traces."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator
import uuid

from .models import InvestigationReport, ModelRequestEvent, TraceEntry
from .state import InvestigationState


class RunStore:
    """Persist run metadata before work starts and tool traces as they happen."""

    def __init__(self, database_path: str | Path):
        self.path = Path(database_path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS investigation_runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    repo_root TEXT NOT NULL,
                    issue TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    status TEXT NOT NULL,
                    config_json TEXT,
                    state_json TEXT,
                    updated_at TEXT,
                    report_json TEXT,
                    error TEXT
                );

                CREATE TABLE IF NOT EXISTS tool_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    tool TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    duration_ms INTEGER NOT NULL,
                    result_summary TEXT NOT NULL,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE(run_id, step),
                    FOREIGN KEY(run_id) REFERENCES investigation_runs(run_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS model_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    duration_ms INTEGER NOT NULL,
                    attempts INTEGER NOT NULL,
                    retries INTEGER NOT NULL,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    total_tokens INTEGER,
                    cached_prompt_tokens INTEGER,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES investigation_runs(run_id) ON DELETE CASCADE
                );
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(investigation_runs)")
            }
            for name, definition in (
                ("config_json", "TEXT"),
                ("state_json", "TEXT"),
                ("updated_at", "TEXT"),
            ):
                if name not in columns:
                    connection.execute(
                        f"ALTER TABLE investigation_runs ADD COLUMN {name} {definition}"
                    )

    def start_run(
        self,
        repo_root: str | Path,
        issue: str,
        provider: str,
        config: dict[str, Any] | None = None,
    ) -> str:
        run_id = uuid.uuid4().hex
        now = self._now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO investigation_runs
                    (run_id, created_at, repo_root, issue, provider, status,
                     config_json, updated_at)
                VALUES (?, ?, ?, ?, ?, 'running', ?, ?)
                """,
                (
                    run_id,
                    now,
                    str(Path(repo_root).resolve()),
                    issue,
                    provider,
                    json.dumps(config or {}, ensure_ascii=False),
                    now,
                ),
            )
        return run_id

    def save_state(self, run_id: str, state: InvestigationState) -> None:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE investigation_runs
                SET state_json=?, updated_at=?
                WHERE run_id=? AND status IN ('running', 'failed')
                """,
                (
                    json.dumps(state.to_dict(), ensure_ascii=False),
                    self._now(),
                    run_id,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError(f"Run is not resumable: {run_id}")

    def resume_run(self, run_id: str) -> InvestigationState:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT status, state_json FROM investigation_runs WHERE run_id=?",
                (run_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Unknown run ID: {run_id}")
            if row["status"] == "completed":
                raise ValueError(f"Run is already completed: {run_id}")
            if not row["state_json"]:
                raise ValueError(
                    "Run has no investigation checkpoint and cannot be resumed"
                )
            state = InvestigationState.from_dict(json.loads(row["state_json"]))
            connection.execute(
                """
                UPDATE investigation_runs
                SET status='running', completed_at=NULL, error=NULL, updated_at=?
                WHERE run_id=?
                """,
                (self._now(), run_id),
            )
        return state

    def record_trace(self, run_id: str, entry: TraceEntry) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO tool_events
                    (run_id, step, tool, arguments_json, status, duration_ms,
                     result_summary, error, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, step) DO UPDATE SET
                    tool=excluded.tool,
                    arguments_json=excluded.arguments_json,
                    status=excluded.status,
                    duration_ms=excluded.duration_ms,
                    result_summary=excluded.result_summary,
                    error=excluded.error
                """,
                (
                    run_id,
                    entry.step,
                    entry.tool,
                    json.dumps(entry.arguments, ensure_ascii=False),
                    entry.status,
                    entry.duration_ms,
                    entry.result_summary,
                    entry.error,
                    self._now(),
                ),
            )

    def record_model_event(self, run_id: str, event: ModelRequestEvent) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO model_events
                    (run_id, model, status, duration_ms, attempts, retries,
                     prompt_tokens, completion_tokens, total_tokens,
                     cached_prompt_tokens, error, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    event.model,
                    event.status,
                    event.duration_ms,
                    event.attempts,
                    event.retries,
                    event.prompt_tokens,
                    event.completion_tokens,
                    event.total_tokens,
                    event.cached_prompt_tokens,
                    event.error,
                    self._now(),
                ),
            )

    def get_model_events(self, run_id: str) -> list[ModelRequestEvent]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT model, status, duration_ms, attempts, retries,
                       prompt_tokens, completion_tokens, total_tokens,
                       cached_prompt_tokens, error
                FROM model_events
                WHERE run_id=?
                ORDER BY id
                """,
                (run_id,),
            ).fetchall()
        return [ModelRequestEvent.from_dict(dict(row)) for row in rows]

    def complete_run(
        self,
        run_id: str,
        report: InvestigationReport,
        state: InvestigationState | None = None,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE investigation_runs
                SET status='completed', completed_at=?, updated_at=?, report_json=?,
                    state_json=COALESCE(?, state_json), error=NULL
                WHERE run_id=?
                """,
                (
                    self._now(),
                    self._now(),
                    json.dumps(report.to_dict(), ensure_ascii=False),
                    json.dumps(state.to_dict(), ensure_ascii=False) if state else None,
                    run_id,
                ),
            )

    def fail_run(self, run_id: str, error: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE investigation_runs
                SET status='failed', completed_at=?, updated_at=?, error=?
                WHERE run_id=? AND status!='completed'
                """,
                (self._now(), self._now(), error[:4000], run_id),
            )

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        limit = min(100, max(1, int(limit)))
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT run_id, created_at, completed_at, repo_root, provider, status,
                       substr(issue, 1, 160) AS issue,
                       (SELECT COUNT(*) FROM tool_events e WHERE e.run_id=r.run_id) AS tool_calls,
                       (SELECT COUNT(*) FROM model_events m WHERE m.run_id=r.run_id) AS model_requests,
                       (SELECT COALESCE(SUM(retries), 0) FROM model_events m WHERE m.run_id=r.run_id) AS retries,
                       (SELECT COALESCE(SUM(total_tokens), 0) FROM model_events m WHERE m.run_id=r.run_id) AS total_tokens
                FROM investigation_runs r
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        results = [dict(row) for row in rows]
        for item in results:
            item["issue"] = " ".join(str(item.get("issue", "")).split())
        return results

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM investigation_runs WHERE run_id=?",
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            events = connection.execute(
                "SELECT * FROM tool_events WHERE run_id=? ORDER BY step",
                (run_id,),
            ).fetchall()
        result = dict(row)
        for source, target in (("config_json", "config"), ("state_json", "state")):
            if result.get(source):
                result[target] = json.loads(result.pop(source))
            else:
                result.pop(source, None)
                result[target] = None
        if result.get("report_json"):
            result["report"] = json.loads(result.pop("report_json"))
        else:
            result.pop("report_json", None)
            result["report"] = None
        result["tool_events"] = []
        for event in events:
            item = dict(event)
            item["arguments"] = json.loads(item.pop("arguments_json"))
            result["tool_events"].append(item)
        result["model_events"] = [
            event.__dict__ if hasattr(event, "__dict__") else {
                "model": event.model,
                "status": event.status,
                "duration_ms": event.duration_ms,
                "attempts": event.attempts,
                "retries": event.retries,
                "prompt_tokens": event.prompt_tokens,
                "completion_tokens": event.completion_tokens,
                "total_tokens": event.total_tokens,
                "cached_prompt_tokens": event.cached_prompt_tokens,
                "error": event.error,
            }
            for event in self.get_model_events(run_id)
        ]
        return result

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()
