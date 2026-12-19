"""Lightweight SQLite store for research runs and stage outputs."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    query TEXT NOT NULL,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stage_outputs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    stage_name TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    model_used TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    latency_ms REAL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_stage_outputs_run_id
    ON stage_outputs(run_id);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class EvidenceStore:
    """SQLite persistence with WAL mode and enforced foreign keys."""

    def __init__(self, db_path: str | Path = "evidencelens.db") -> None:
        self.db_path = str(db_path)
        if self.db_path == ":memory:":
            raise ValueError(
                "':memory:' is not supported with per-call connections; "
                "use a file path"
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        parent = Path(self.db_path).parent
        if str(parent) not in ("", "."):
            parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 5000")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(_SCHEMA)

    def create_run(
        self,
        run_id: str,
        query: str,
        mode: str | Enum,
        status: str = "pending",
    ) -> str:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (run_id, query, mode, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    query,
                    str(mode.value) if isinstance(mode, Enum) else str(mode),
                    status,
                    now,
                    now,
                ),
            )
        return run_id

    def save_stage_output(
        self,
        run_id: str,
        stage_name: str,
        payload: BaseModel,
        *,
        model_used: str | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        latency_ms: float | None = None,
    ) -> int:
        if not isinstance(payload, BaseModel):
            raise TypeError("payload must be a Pydantic BaseModel")
        if model_used is None:
            model_used = getattr(payload, "model_used", None)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO stage_outputs (
                    run_id, stage_name, payload_json, model_used,
                    prompt_tokens, completion_tokens, latency_ms, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    stage_name,
                    payload.model_dump_json(),
                    model_used,
                    prompt_tokens,
                    completion_tokens,
                    latency_ms,
                    _utc_now(),
                ),
            )
            return int(cursor.lastrowid)

    def get_run_stages(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, run_id, stage_name, payload_json, model_used,
                       prompt_tokens, completion_tokens, latency_ms, created_at
                FROM stage_outputs
                WHERE run_id = ?
                ORDER BY id ASC
                """,
                (run_id,),
            ).fetchall()
        stages: list[dict[str, Any]] = []
        for row in rows:
            record = dict(row)
            record["payload"] = json.loads(record["payload_json"])
            stages.append(record)
        return stages

    def update_run_status(self, run_id: str, status: str) -> None:
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE runs SET status = ?, updated_at = ? WHERE run_id = ?",
                (status, _utc_now(), run_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"Run not found: {run_id}")
