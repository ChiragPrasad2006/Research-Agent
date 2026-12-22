"""Stdlib argparse CLI for EvidenceLens Phase 5."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence, TextIO

from evidencelens.config import get_settings
from evidencelens.evals.dataset import DEFAULT_EVAL_CASES
from evidencelens.evals.runner import render_eval_markdown, run_eval_suite
from evidencelens.export import render_run_markdown
from evidencelens.llm_client import HybridLLMClient
from evidencelens.pipeline import (
    collect_secret_values,
    run_full_research_pipeline,
    sanitize_error,
)
from evidencelens.schemas import ResearchMode
from evidencelens.storage import EvidenceStore
from evidencelens.tools.web import WebToolkit

_DEFAULT_DB = "evidencelens.db"
_RUN_MODES: dict[str, ResearchMode] = {
    "quick": ResearchMode.QUICK,
    "standard": ResearchMode.STANDARD,
    "deep": ResearchMode.DEEP,
}
_EVAL_MODES: dict[str, ResearchMode] = {
    "standard": ResearchMode.STANDARD,
    "deep": ResearchMode.DEEP,
}


def build_parser() -> argparse.ArgumentParser:
    """Build the EvidenceLens command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="evidencelens",
        description="Adversarial research engine with deterministic quote verification.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run", help="Run a research query through the full pipeline."
    )
    run_parser.add_argument("query", help="Research question to investigate.")
    run_parser.add_argument(
        "--mode",
        choices=("quick", "standard", "deep"),
        default="standard",
        help="Research mode (default: standard).",
    )
    run_parser.add_argument(
        "--db",
        default=_DEFAULT_DB,
        help="SQLite database path (default: evidencelens.db).",
    )
    run_parser.add_argument(
        "--export",
        dest="export_path",
        default=None,
        help="Optional path to write a Markdown report.",
    )

    export_parser = subparsers.add_parser(
        "export", help="Export a stored run as Markdown."
    )
    export_parser.add_argument("run_id", help="Run ID stored in SQLite.")
    export_parser.add_argument(
        "--db",
        default=_DEFAULT_DB,
        help="SQLite database path (default: evidencelens.db).",
    )
    export_parser.add_argument(
        "--out",
        default=None,
        help="Optional output file path (stdout when omitted).",
    )

    eval_parser = subparsers.add_parser(
        "eval", help="Run the baseline-versus-debate evaluation suite."
    )
    eval_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N evaluation cases.",
    )
    eval_parser.add_argument(
        "--mode",
        choices=("standard", "deep"),
        default="standard",
        help="Debate mode for the evaluation (default: standard).",
    )
    eval_parser.add_argument(
        "--db",
        default=_DEFAULT_DB,
        help="SQLite database path (default: evidencelens.db).",
    )
    eval_parser.add_argument(
        "--out-dir",
        default="outputs/evals",
        help="Directory for eval_report.json and eval_report.md.",
    )
    return parser


def _progress_line(event: dict[str, Any]) -> str | None:
    event_type = str(event.get("type") or "")
    if event_type == "run_started":
        return (
            f"[run_started] run_id={event.get('run_id', '')} "
            f"mode={event.get('mode', '')}"
        )
    if event_type == "framing_done":
        frame = event.get("frame")
        debatable = (
            frame.get("is_debatable") if isinstance(frame, dict) else None
        )
        return f"[framer] done debatable={debatable}"
    if event_type == "agents_started":
        return f"[agents] started path={event.get('path', '')}"
    if event_type == "agents_done":
        return f"[agents] done path={event.get('path', '')}"
    if event_type == "evidence_gated":
        return (
            "[evidence_gate] verified="
            f"{event.get('total_claims_verified', 0)} dropped="
            f"{event.get('total_claims_dropped', 0)}"
        )
    if event_type == "cross_exam_started":
        return "[cross_exam] started"
    if event_type == "cross_exam_done":
        return "[cross_exam] done"
    if event_type == "judging_started":
        return "[judge] started"
    if event_type == "verdict_ready":
        verdict = event.get("verdict")
        outcome = verdict.get("outcome", "") if isinstance(verdict, dict) else ""
        return f"[judge] verdict={outcome}"
    if event_type == "run_completed":
        return f"[run_completed] status={event.get('status', '')}"
    if event_type == "run_failed":
        return f"[run_failed] {event.get('error', '')}"
    return None


def _read_run_record(storage: Any, run_id: str) -> dict[str, Any] | None:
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


def _resolve_storage(storage: Any | None, db_path: str) -> Any:
    resolved = storage if storage is not None else EvidenceStore(db_path)
    if hasattr(resolved, "init_db"):
        resolved.init_db()
    return resolved


def _write_text(path: Path, content: str) -> None:
    if str(path.parent) not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _export_command(
    args: argparse.Namespace,
    *,
    storage: Any | None,
    out: TextIO,
    err: TextIO,
) -> int:
    try:
        store = _resolve_storage(storage, args.db)
        record = _read_run_record(store, args.run_id)
        if record is None:
            err.write(f"Error: Run not found: {args.run_id}\n")
            return 1
        stages = store.get_run_stages(args.run_id)
        markdown = render_run_markdown(record, stages)
        if args.out:
            path = Path(args.out)
            _write_text(path, markdown)
            out.write(f"Markdown written to {path}\n")
        else:
            out.write(markdown)
            if not markdown.endswith("\n"):
                out.write("\n")
        return 0
    except Exception as exc:  # noqa: BLE001 - sanitized at boundary
        err.write(f"Error: {sanitize_error(exc)}\n")
        return 1


async def _run_command(
    args: argparse.Namespace,
    *,
    client: Any | None,
    toolkit: Any | None,
    storage: Any | None,
    runner: Callable[..., Awaitable[Any]],
    out: TextIO,
    err: TextIO,
) -> int:
    owned_toolkit = False
    try:
        if client is None:
            settings = get_settings()
            client = HybridLLMClient(settings)
        else:
            settings = getattr(client, "settings", None) or get_settings()
        if toolkit is None:
            toolkit = WebToolkit(settings)
            owned_toolkit = True
        store = _resolve_storage(storage, args.db)
    except Exception as exc:  # noqa: BLE001 - sanitized at boundary
        err.write(f"Error: {sanitize_error(exc)}\n")
        return 1

    secrets = collect_secret_values(getattr(client, "settings", None))
    mode = _RUN_MODES[args.mode]

    def on_event(event: dict[str, Any]) -> None:
        line = _progress_line(event)
        if line:
            out.write(line + "\n")
            out.flush()

    try:
        result = await runner(
            args.query,
            mode=mode,
            client=client,
            toolkit=toolkit,
            storage=store,
            on_event=on_event,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - sanitized at boundary
        err.write(f"Error: {sanitize_error(exc, secrets=secrets)}\n")
        return 1
    finally:
        if owned_toolkit:
            with contextlib.suppress(Exception):
                await toolkit.aclose()

    run_id = str(getattr(result, "run_id", ""))
    out.write(f"\nRun ID: {run_id}\n")
    judge_result = getattr(result, "judge_result", None)
    fast_result = getattr(result, "fast_result", None)
    if judge_result is not None:
        verdict = judge_result.verdict
        outcome = getattr(verdict.outcome, "value", verdict.outcome)
        out.write(
            f"Verdict: {outcome} "
            f"(confidence {float(verdict.confidence):.2f}, "
            f"verified primary sources {verdict.verified_primary_source_count})\n"
        )
    elif fast_result is not None:
        brief = fast_result.brief
        out.write(
            f"FAST path: {len(brief.verified_claims)} verified claims, "
            f"{len(brief.dropped_claims)} dropped\n"
        )
    else:
        out.write(f"Status: {getattr(result, 'status', 'unknown')}\n")

    if args.export_path:
        try:
            record = _read_run_record(store, run_id)
            if record is None:
                err.write(f"Error: Run not found: {run_id}\n")
                return 1
            stages = store.get_run_stages(run_id)
            markdown = render_run_markdown(record, stages)
            path = Path(args.export_path)
            _write_text(path, markdown)
            out.write(f"Markdown exported to {path}\n")
        except Exception as exc:  # noqa: BLE001 - sanitized at boundary
            err.write(f"Error: {sanitize_error(exc, secrets=secrets)}\n")
            return 1
    return 0


async def _eval_command(
    args: argparse.Namespace,
    *,
    client: Any | None,
    toolkit: Any | None,
    storage: Any | None,
    runner: Callable[..., Awaitable[Any]],
    out: TextIO,
    err: TextIO,
) -> int:
    owned_toolkit = False
    try:
        if client is None:
            settings = get_settings()
            client = HybridLLMClient(settings)
        else:
            settings = getattr(client, "settings", None) or get_settings()
        if toolkit is None:
            toolkit = WebToolkit(settings)
            owned_toolkit = True
        store = _resolve_storage(storage, args.db)
    except Exception as exc:  # noqa: BLE001 - sanitized at boundary
        err.write(f"Error: {sanitize_error(exc)}\n")
        return 1

    if args.limit is not None and args.limit < 0:
        err.write("Error: --limit must be non-negative\n")
        return 1
    selected = list(DEFAULT_EVAL_CASES)
    if args.limit is not None:
        selected = selected[: args.limit]

    secrets = collect_secret_values(getattr(client, "settings", None))
    try:
        report = await runner(
            cases=selected,
            client=client,
            toolkit=toolkit,
            storage=store,
            debate_mode=_EVAL_MODES[args.mode],
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - sanitized at boundary
        err.write(f"Error: {sanitize_error(exc, secrets=secrets)}\n")
        return 1
    finally:
        if owned_toolkit:
            with contextlib.suppress(Exception):
                await toolkit.aclose()

    try:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "eval_report.json"
        md_path = out_dir / "eval_report.md"
        if hasattr(report, "model_dump_json"):
            json_text = report.model_dump_json(indent=2)
        else:
            json_text = json.dumps(report, indent=2, default=str)
        _write_text(json_path, json_text)
        _write_text(md_path, render_eval_markdown(report))
        out.write(f"Eval reports written to {json_path} and {md_path}\n")
        return 0
    except Exception as exc:  # noqa: BLE001 - sanitized at boundary
        err.write(f"Error: {sanitize_error(exc, secrets=secrets)}\n")
        return 1


def main(
    argv: Sequence[str] | None = None,
    *,
    client: Any | None = None,
    toolkit: Any | None = None,
    storage: Any | None = None,
    pipeline_runner: Callable[..., Awaitable[Any]] | None = None,
    eval_runner: Callable[..., Awaitable[Any]] | None = None,
    output_stream: TextIO | None = None,
    error_stream: TextIO | None = None,
) -> int:
    """Run the EvidenceLens CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    out = output_stream if output_stream is not None else sys.stdout
    err = error_stream if error_stream is not None else sys.stderr

    if args.command == "export":
        return _export_command(args, storage=storage, out=out, err=err)

    try:
        if args.command == "run":
            return asyncio.run(
                _run_command(
                    args,
                    client=client,
                    toolkit=toolkit,
                    storage=storage,
                    runner=pipeline_runner or run_full_research_pipeline,
                    out=out,
                    err=err,
                )
            )
        if args.command == "eval":
            return asyncio.run(
                _eval_command(
                    args,
                    client=client,
                    toolkit=toolkit,
                    storage=storage,
                    runner=eval_runner or run_eval_suite,
                    out=out,
                    err=err,
                )
            )
    except Exception as exc:  # noqa: BLE001 - sanitized at boundary
        err.write(f"Error: {sanitize_error(exc)}\n")
        return 1
    parser.print_help(out)
    return 1
