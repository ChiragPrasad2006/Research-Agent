"""Phase 4 FastAPI REST and SSE layer for EvidenceLens."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import sqlite3
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from evidencelens.config import Settings, get_settings
from evidencelens.evidence_gate import GatedBrief
from evidencelens.export import render_run_markdown
from evidencelens.llm_client import HybridLLMClient, LLMUsage
from evidencelens.pipeline import (
    FullPipelineResult,
    collect_secret_values,
    run_full_research_pipeline,
    sanitize_error,
)
from evidencelens.schemas import (
    JudgeVerdict,
    ResearchFrame,
    ResearchMode,
)
from evidencelens.storage import EvidenceStore as Storage
from evidencelens.tools.web import WebToolkit


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResearchRequest(_StrictModel):
    query: str
    mode: ResearchMode = ResearchMode.STANDARD

    @field_validator("query")
    @classmethod
    def _reject_blank_query(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("query must be a non-empty string")
        return value


class ResearchResponse(_StrictModel):
    run_id: str
    status: str
    mode: ResearchMode
    is_debatable: bool
    frame: ResearchFrame
    verdict: JudgeVerdict | None = None
    blinding_map: dict[str, str] | None = None
    fast_path_brief: GatedBrief | None = None
    errors: dict[str, str] = Field(default_factory=dict)
    usage: LLMUsage


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )


def _secrets_for(settings: Settings, client: HybridLLMClient) -> list[str]:
    secrets = collect_secret_values(settings)
    client_settings = getattr(client, "settings", None)
    if client_settings is not None and client_settings is not settings:
        secrets.extend(collect_secret_values(client_settings))
    return list(dict.fromkeys(secrets))


def _build_response(
    result: FullPipelineResult, secrets: list[str]
) -> ResearchResponse:
    errors: dict[str, str] = {}
    if result.pro_error:
        errors["PRO"] = sanitize_error(result.pro_error, secrets=secrets)
    if result.con_error:
        errors["CON"] = sanitize_error(result.con_error, secrets=secrets)
    if result.cross_exam is not None:
        for side, message in result.cross_exam.errors.items():
            errors[f"cross_exam_{side}"] = sanitize_error(
                message, secrets=secrets
            )

    fast_path_brief = (
        result.fast_result.brief if result.fast_result is not None else None
    )
    judge_result = result.judge_result
    return ResearchResponse(
        run_id=result.run_id,
        status=result.status,
        mode=result.mode,
        is_debatable=result.frame.is_debatable,
        frame=result.frame,
        verdict=judge_result.verdict if judge_result is not None else None,
        blinding_map=(
            dict(judge_result.blinding_map)
            if judge_result is not None
            else None
        ),
        fast_path_brief=fast_path_brief,
        errors=errors,
        usage=result.total_usage,
    )


def _format_sse(event: dict[str, Any]) -> str:
    event_type = str(event.get("type", "message"))
    data = json.dumps(event, ensure_ascii=False, default=str)
    return f"event: {event_type}\ndata: {data}\n\n"


def _read_run_record(
    storage: Storage, run_id: str
) -> dict[str, Any] | None:
    getter = getattr(storage, "get_run", None)
    if callable(getter):
        record = getter(run_id)
        return dict(record) if record is not None else None
    db_path = getattr(storage, "db_path", None)
    if not db_path:
        return None
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        row = conn.execute(
            """
            SELECT run_id, query, mode, status, created_at, updated_at
            FROM runs WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def create_app(
    settings: Settings | None = None,
    *,
    client: HybridLLMClient | None = None,
    toolkit: WebToolkit | None = None,
    storage: Storage | None = None,
) -> FastAPI:
    """Build the Phase 4 FastAPI application."""
    resolved_settings = settings if settings is not None else get_settings()
    owns_client = client is None
    owns_toolkit = toolkit is None
    resolved_client = (
        client if client is not None else HybridLLMClient(resolved_settings)
    )
    resolved_toolkit = (
        toolkit if toolkit is not None else WebToolkit(resolved_settings)
    )
    resolved_storage = (
        storage
        if storage is not None
        else Storage(resolved_settings.db_path)
    )
    if hasattr(resolved_storage, "init_db"):
        resolved_storage.init_db()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if owns_toolkit:
                await resolved_toolkit.aclose()

    app = FastAPI(title="EvidenceLens", version="0.1.0", lifespan=lifespan)
    app.state.settings = resolved_settings
    app.state.client = resolved_client
    app.state.toolkit = resolved_toolkit
    app.state.storage = resolved_storage
    app.state.owns_client = owns_client
    app.state.owns_toolkit = owns_toolkit

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/research", response_model=ResearchResponse)
    async def research(payload: ResearchRequest) -> Any:
        secrets = _secrets_for(resolved_settings, resolved_client)
        try:
            result = await run_full_research_pipeline(
                payload.query,
                mode=payload.mode,
                client=resolved_client,
                toolkit=resolved_toolkit,
                storage=resolved_storage,
            )
        except Exception as exc:  # noqa: BLE001 - sanitized at boundary
            return _error_response(
                500,
                "RESEARCH_FAILED",
                sanitize_error(exc, secrets=secrets),
            )
        return _build_response(result, secrets)

    @app.post("/api/research/stream")
    async def research_stream(payload: ResearchRequest) -> StreamingResponse:
        secrets = _secrets_for(resolved_settings, resolved_client)
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        state = {"failed_emitted": False}

        def on_event(event: dict[str, Any]) -> None:
            sanitized = event
            for key in ("error", "pro_error", "con_error"):
                if isinstance(sanitized.get(key), str):
                    sanitized = {
                        **sanitized,
                        key: sanitize_error(sanitized[key], secrets=secrets),
                    }
            if isinstance(sanitized.get("errors"), dict):
                sanitized = {
                    **sanitized,
                    "errors": {
                        k: sanitize_error(v, secrets=secrets)
                        for k, v in sanitized["errors"].items()
                    },
                }
            if sanitized.get("type") == "run_failed":
                state["failed_emitted"] = True
            queue.put_nowait(sanitized)

        async def runner() -> None:
            try:
                await run_full_research_pipeline(
                    payload.query,
                    mode=payload.mode,
                    client=resolved_client,
                    toolkit=resolved_toolkit,
                    storage=resolved_storage,
                    on_event=on_event,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - sanitized at boundary
                if not state["failed_emitted"]:
                    queue.put_nowait(
                        {
                            "type": "run_failed",
                            "error": sanitize_error(exc, secrets=secrets),
                        }
                    )
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(runner())

        async def event_stream():
            try:
                while True:
                    event = await queue.get()
                    if event is None:
                        break
                    yield _format_sse(event)
            finally:
                if not task.done():
                    task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str) -> Any:
        record = _read_run_record(resolved_storage, run_id)
        if record is None:
            return _error_response(404, "NOT_FOUND", "Run not found")
        stage_outputs = resolved_storage.get_run_stages(run_id)
        return {
            **record,
            "run": record,
            "stage_outputs": stage_outputs,
        }

    @app.get("/api/runs/{run_id}/export")
    async def export_run(run_id: str) -> Any:
        record = _read_run_record(resolved_storage, run_id)
        if record is None:
            return _error_response(404, "NOT_FOUND", "Run not found")
        stage_outputs = resolved_storage.get_run_stages(run_id)
        markdown = render_run_markdown(record, stage_outputs)
        safe_run_id = re.sub(r"[^A-Za-z0-9._-]+", "_", run_id).strip("._")
        if not safe_run_id:
            safe_run_id = "run"
        return PlainTextResponse(
            markdown,
            media_type="text/markdown; charset=utf-8",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="evidencelens-{safe_run_id}.md"'
                )
            },
        )

    return app
