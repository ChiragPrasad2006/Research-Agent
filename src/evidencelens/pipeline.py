"""Phase 3/4 orchestration: Framer, Fast Path, agents, gate, cross-exam, Judge."""

from __future__ import annotations

import asyncio
import inspect
import random
import re
from typing import Any, Awaitable, Callable, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from evidencelens.agent import AgentRunResult, run_research_agent
from evidencelens.evidence_gate import (
    EvidenceGateResult,
    GatedBrief,
    gate_brief,
    normalize_url,
    run_evidence_gate,
)
from evidencelens.framer import frame_query
from evidencelens.judge import JudgeResult, judge_debate
from evidencelens.llm_client import HybridLLMClient, LLMUsage
from evidencelens.rebuttal import CrossExamResult, run_cross_examination
from evidencelens.schemas import (
    ArgumentBrief,
    ResearchFrame,
    ResearchMode,
    SourceTier,
)
from evidencelens.storage import EvidenceStore as Storage
from evidencelens.tools.web import FetchedPage, WebToolkit

EventCallback = Callable[[dict[str, Any]], Awaitable[None] | None]

_SECRET_TOKEN_RE = re.compile(
    r"(sk-[A-Za-z0-9_\-]{4,}|nvapi-[A-Za-z0-9_\-]{4,}|"
    r"Bearer\s+[A-Za-z0-9_\-\.]{4,})",
    re.IGNORECASE,
)
_KEY_VALUE_RE = re.compile(
    r"(?i)\b(api[_-]?key|token|secret)\s*[:=]\s*\S+"
)
_WIN_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s\"']+")
_UNIX_PATH_RE = re.compile(
    r"(?<![\w/:])/(?:[^\s/\"']+/)+[^\s\"',);]+"
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FastPathResult(_StrictModel):
    query: str
    brief: GatedBrief
    total_usage: LLMUsage


class Stage3PipelineResult(_StrictModel):
    run_id: str
    mode: ResearchMode
    frame: ResearchFrame
    path: Literal["FAST", "DEBATE"]
    fast_result: FastPathResult | None = None
    gate_result: EvidenceGateResult | None = None
    pro_error: str | None = None
    con_error: str | None = None
    total_usage: LLMUsage


class FullPipelineResult(_StrictModel):
    run_id: str
    status: str = "completed"
    mode: ResearchMode
    frame: ResearchFrame
    path: Literal["FAST", "DEBATE"]
    fast_result: FastPathResult | None = None
    gate_result: EvidenceGateResult | None = None
    cross_exam: CrossExamResult | None = None
    judge_result: JudgeResult | None = None
    pro_error: str | None = None
    con_error: str | None = None
    total_usage: LLMUsage


def collect_secret_values(settings: Any) -> list[str]:
    """Extract non-empty secret strings from a Settings-like object."""
    if settings is None:
        return []
    values: list[str] = []
    for name in (
        "nvidia_nim_api_key",
        "openrouter_api_key",
        "exa_api_key",
        "tavily_api_key",
    ):
        item = getattr(settings, name, None)
        if item is None:
            continue
        getter = getattr(item, "get_secret_value", None)
        raw = getter() if callable(getter) else str(item)
        if raw and str(raw).strip():
            values.append(str(raw).strip())
    return values


def sanitize_error(
    error: BaseException | str, *, secrets: list[str] | None = None
) -> str:
    """Remove secrets, file paths, and newlines from an error message."""
    if isinstance(error, BaseException):
        message = f"{type(error).__name__}: {error}"
    else:
        message = str(error)
    for secret in secrets or []:
        if secret and len(secret) >= 3:
            message = message.replace(secret, "[REDACTED]")
    message = _KEY_VALUE_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", message)
    message = _SECRET_TOKEN_RE.sub("[REDACTED]", message)
    message = _WIN_PATH_RE.sub("[PATH]", message)
    message = _UNIX_PATH_RE.sub("[PATH]", message)
    message = message.replace("\r", " ").replace("\n", " ")
    message = re.sub(r"\s+", " ", message).strip()
    if len(message) > 300:
        message = message[:297] + "..."
    return message


def _event(event_type: str, run_id: str, **fields: Any) -> dict[str, Any]:
    return {"type": event_type, "run_id": run_id, **fields}


async def _emit_event(
    on_event: EventCallback | None, event: dict[str, Any]
) -> None:
    if on_event is None:
        return
    try:
        outcome = on_event(event)
        if inspect.isawaitable(outcome):
            await outcome
    except Exception:  # noqa: BLE001 - event consumer errors do not stop work
        pass


def _combine_usage(models: str, *usages: LLMUsage) -> LLMUsage:
    combined = LLMUsage(model=models)
    for usage in usages:
        combined.prompt_tokens += usage.prompt_tokens
        combined.completion_tokens += usage.completion_tokens
        combined.latency_ms += usage.latency_ms
    return combined


def _empty_brief(side: Literal["PRO", "CON"], model_used: str) -> ArgumentBrief:
    return ArgumentBrief(
        side=side,
        model_used=model_used,
        claims=[],
        strongest_point="",
        acknowledged_limitations=[],
    )


def _describe_error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _save_stage(
    storage: Storage | None,
    run_id: str,
    stage_name: str,
    payload: BaseModel,
    usage: LLMUsage,
) -> None:
    if storage is None:
        return
    storage.save_stage_output(
        run_id,
        stage_name,
        payload,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        latency_ms=usage.latency_ms,
    )


def _argument_brief_from_gated(gated: GatedBrief) -> ArgumentBrief:
    return ArgumentBrief(
        side=gated.side,
        model_used=gated.model_used,
        claims=list(gated.verified_claims),
        strongest_point=gated.strongest_point,
        acknowledged_limitations=list(gated.acknowledged_limitations),
    )


async def run_research_pipeline(
    query: str,
    *,
    mode: ResearchMode = ResearchMode.STANDARD,
    client: HybridLLMClient,
    toolkit: WebToolkit,
    storage: Storage | None = None,
    max_steps: int | None = None,
) -> Stage3PipelineResult:
    """Run Stage 1-3 for one query in FAST or DEBATE path."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if not isinstance(mode, ResearchMode):
        mode = ResearchMode(mode)

    step_limit = (
        max_steps if max_steps is not None else client.settings.max_agent_steps
    )
    if (
        not isinstance(step_limit, int)
        or isinstance(step_limit, bool)
        or step_limit < 1
    ):
        raise ValueError("max_steps must be a positive integer")

    run_id = uuid4().hex
    if storage is not None:
        storage.create_run(run_id, query.strip(), mode)

    try:
        frame, framer_usage = await frame_query(
            query, client, storage=storage, run_id=run_id
        )

        # -- Fast path: quick mode or non-debatable factual lookup -----------
        if mode == ResearchMode.QUICK or not frame.is_debatable:
            agent_result = await run_research_agent(
                "advocate",
                frame,
                client,
                toolkit,
                max_steps=min(2, step_limit),
                storage=storage,
                run_id=run_id,
            )
            gated = gate_brief(agent_result.brief, agent_result.fetched_pages)
            total_usage = _combine_usage(
                framer_usage.model, framer_usage, agent_result.total_usage
            )
            fast_result = FastPathResult(
                query=frame.query, brief=gated, total_usage=total_usage
            )
            _save_stage(storage, run_id, "fast_path", fast_result, total_usage)
            if storage is not None:
                storage.update_run_status(run_id, "fast_completed")
            return Stage3PipelineResult(
                run_id=run_id,
                mode=mode,
                frame=frame,
                path="FAST",
                fast_result=fast_result,
                total_usage=total_usage,
            )
    except Exception:
        if storage is not None:
            storage.update_run_status(run_id, "failed")
        raise

    # -- Debate path: parallel Pro/Con fan-out ---------------------------
    pro_outcome, con_outcome = await asyncio.gather(
        run_research_agent(
            "advocate",
            frame,
            client,
            toolkit,
            max_steps=step_limit,
            storage=storage,
            run_id=run_id,
        ),
        run_research_agent(
            "skeptic",
            frame,
            client,
            toolkit,
            max_steps=step_limit,
            storage=storage,
            run_id=run_id,
        ),
        return_exceptions=True,
    )

    for outcome in (pro_outcome, con_outcome):
        if isinstance(outcome, BaseException) and not isinstance(outcome, Exception):
            raise outcome

    pro_error: str | None = None
    con_error: str | None = None
    pro_result: AgentRunResult | None = None
    con_result: AgentRunResult | None = None

    if isinstance(pro_outcome, Exception):
        pro_error = _describe_error(pro_outcome)
    else:
        pro_result = pro_outcome
    if isinstance(con_outcome, Exception):
        con_error = _describe_error(con_outcome)
    else:
        con_result = con_outcome

    if pro_result is None and con_result is None:
        if storage is not None:
            storage.update_run_status(run_id, "failed")
        raise RuntimeError(
            f"Both research agents failed: PRO: {pro_error}; CON: {con_error}"
        )

    pro_brief = (
        pro_result.brief
        if pro_result is not None
        else _empty_brief("PRO", client.model_for_role("advocate"))
    )
    con_brief = (
        con_result.brief
        if con_result is not None
        else _empty_brief("CON", client.model_for_role("skeptic"))
    )

    combined_pages: dict[str, FetchedPage] = {}
    if pro_result is not None:
        combined_pages.update(pro_result.fetched_pages)
    if con_result is not None:
        combined_pages.update(con_result.fetched_pages)

    gate_result = run_evidence_gate(pro_brief, con_brief, combined_pages)

    usages: list[LLMUsage] = [framer_usage]
    if pro_result is not None:
        usages.append(pro_result.total_usage)
    if con_result is not None:
        usages.append(con_result.total_usage)
    total_usage = _combine_usage(framer_usage.model, *usages)

    _save_stage(storage, run_id, "evidence_gate", gate_result, total_usage)
    if storage is not None:
        storage.update_run_status(run_id, "gated")

    return Stage3PipelineResult(
        run_id=run_id,
        mode=mode,
        frame=frame,
        path="DEBATE",
        gate_result=gate_result,
        pro_error=pro_error,
        con_error=con_error,
        total_usage=total_usage,
    )


async def run_full_research_pipeline(
    query: str,
    *,
    mode: ResearchMode = ResearchMode.STANDARD,
    client: HybridLLMClient,
    toolkit: WebToolkit,
    storage: Storage | None = None,
    max_steps: int | None = None,
    on_event: EventCallback | None = None,
    rng: random.Random | None = None,
) -> FullPipelineResult:
    """Run the full Phase 4 pipeline with structured stage events."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if not isinstance(mode, ResearchMode):
        mode = ResearchMode(mode)

    step_limit = (
        max_steps if max_steps is not None else client.settings.max_agent_steps
    )
    if (
        not isinstance(step_limit, int)
        or isinstance(step_limit, bool)
        or step_limit < 1
    ):
        raise ValueError("max_steps must be a positive integer")

    cleaned_query = query.strip()
    secrets = collect_secret_values(getattr(client, "settings", None))
    run_id = uuid4().hex
    if storage is not None:
        storage.create_run(run_id, cleaned_query, mode)

    await _emit_event(
        on_event,
        _event(
            "run_started",
            run_id,
            query=cleaned_query,
            mode=mode.value,
        ),
    )

    try:
        frame, framer_usage = await frame_query(
            query, client, storage=storage, run_id=run_id
        )
        await _emit_event(
            on_event,
            _event(
                "framing_done",
                run_id,
                frame=frame.model_dump(mode="json"),
            ),
        )

        # -- Fast path: quick mode or non-debatable factual lookup ----------
        if mode == ResearchMode.QUICK or not frame.is_debatable:
            await _emit_event(
                on_event,
                _event(
                    "agents_started",
                    run_id,
                    path="FAST",
                    sides=["PRO"],
                ),
            )
            agent_result = await run_research_agent(
                "advocate",
                frame,
                client,
                toolkit,
                max_steps=min(2, step_limit),
                storage=storage,
                run_id=run_id,
            )
            await _emit_event(
                on_event,
                _event(
                    "agents_done",
                    run_id,
                    path="FAST",
                    pro_error=None,
                    con_error=None,
                ),
            )
            gated = gate_brief(agent_result.brief, agent_result.fetched_pages)
            fast_result_usage = _combine_usage(
                framer_usage.model, framer_usage, agent_result.total_usage
            )
            fast_result = FastPathResult(
                query=frame.query,
                brief=gated,
                total_usage=fast_result_usage,
            )
            _save_stage(
                storage, run_id, "fast_path", fast_result, fast_result_usage
            )
            await _emit_event(
                on_event,
                _event(
                    "evidence_gated",
                    run_id,
                    path="FAST",
                    total_claims_verified=len(gated.verified_claims),
                    total_claims_dropped=len(gated.dropped_claims),
                    verified_primary_source_count=len(
                        {
                            normalize_url(claim.source_url)
                            for claim in gated.verified_claims
                            if claim.source_tier == SourceTier.TIER_1_PRIMARY
                        }
                    ),
                ),
            )
            if storage is not None:
                storage.update_run_status(run_id, "completed")
            await _emit_event(
                on_event,
                _event(
                    "run_completed",
                    run_id,
                    path="FAST",
                    status="completed",
                ),
            )
            return FullPipelineResult(
                run_id=run_id,
                mode=mode,
                frame=frame,
                path="FAST",
                fast_result=fast_result,
                total_usage=fast_result_usage,
            )

        # -- Debate path ----------------------------------------------------
        await _emit_event(
            on_event,
            _event(
                "agents_started",
                run_id,
                path="DEBATE",
                sides=["PRO", "CON"],
            ),
        )
        pro_outcome, con_outcome = await asyncio.gather(
            run_research_agent(
                "advocate",
                frame,
                client,
                toolkit,
                max_steps=step_limit,
                storage=storage,
                run_id=run_id,
            ),
            run_research_agent(
                "skeptic",
                frame,
                client,
                toolkit,
                max_steps=step_limit,
                storage=storage,
                run_id=run_id,
            ),
            return_exceptions=True,
        )

        for outcome in (pro_outcome, con_outcome):
            if isinstance(outcome, BaseException) and not isinstance(
                outcome, Exception
            ):
                raise outcome

        pro_error: str | None = None
        con_error: str | None = None
        pro_result: AgentRunResult | None = None
        con_result: AgentRunResult | None = None

        if isinstance(pro_outcome, Exception):
            pro_error = sanitize_error(pro_outcome, secrets=secrets)
        else:
            pro_result = pro_outcome
        if isinstance(con_outcome, Exception):
            con_error = sanitize_error(con_outcome, secrets=secrets)
        else:
            con_result = con_outcome

        if pro_result is None and con_result is None:
            raise RuntimeError(
                "Both research agents failed: "
                f"PRO: {pro_error}; CON: {con_error}"
            )

        await _emit_event(
            on_event,
            _event(
                "agents_done",
                run_id,
                path="DEBATE",
                pro_error=pro_error,
                con_error=con_error,
            ),
        )

        pro_brief = (
            pro_result.brief
            if pro_result is not None
            else _empty_brief("PRO", client.model_for_role("advocate"))
        )
        con_brief = (
            con_result.brief
            if con_result is not None
            else _empty_brief("CON", client.model_for_role("skeptic"))
        )
        combined_pages: dict[str, FetchedPage] = {}
        if pro_result is not None:
            combined_pages.update(pro_result.fetched_pages)
        if con_result is not None:
            combined_pages.update(con_result.fetched_pages)

        gate_result = run_evidence_gate(pro_brief, con_brief, combined_pages)
        usages: list[LLMUsage] = [framer_usage]
        if pro_result is not None:
            usages.append(pro_result.total_usage)
        if con_result is not None:
            usages.append(con_result.total_usage)
        pre_judge_usage = _combine_usage(framer_usage.model, *usages)
        _save_stage(
            storage, run_id, "evidence_gate", gate_result, pre_judge_usage
        )
        await _emit_event(
            on_event,
            _event(
                "evidence_gated",
                run_id,
                path="DEBATE",
                verified_primary_source_count=(
                    gate_result.verified_primary_source_count
                ),
                total_claims_verified=gate_result.total_claims_verified,
                total_claims_dropped=gate_result.total_claims_dropped,
            ),
        )

        pro_argument = _argument_brief_from_gated(gate_result.pro_brief)
        con_argument = _argument_brief_from_gated(gate_result.con_brief)

        cross_exam: CrossExamResult | None = None
        if mode == ResearchMode.DEEP:
            await _emit_event(
                on_event, _event("cross_exam_started", run_id)
            )
            cross_exam = await run_cross_examination(
                frame,
                pro_argument,
                con_argument,
                client,
                storage=storage,
                run_id=run_id,
            )
            await _emit_event(
                on_event,
                _event(
                    "cross_exam_done",
                    run_id,
                    pro_critique=cross_exam.pro_critique is not None,
                    con_critique=cross_exam.con_critique is not None,
                    errors={
                        side: sanitize_error(msg, secrets=secrets)
                        for side, msg in cross_exam.errors.items()
                    },
                ),
            )

        await _emit_event(
            on_event,
            _event(
                "judging_started",
                run_id,
                verified_primary_source_count=(
                    gate_result.verified_primary_source_count
                ),
            ),
        )
        judge_result = await judge_debate(
            frame,
            pro_argument,
            con_argument,
            client,
            verified_primary_source_count=(
                gate_result.verified_primary_source_count
            ),
            rebuttals=cross_exam,
            rng=rng,
            storage=storage,
            run_id=run_id,
        )

        final_usages = [*usages, judge_result.usage]
        if cross_exam is not None:
            final_usages.append(cross_exam.total_usage)
        total_usage = _combine_usage(framer_usage.model, *final_usages)

        if storage is not None:
            storage.update_run_status(run_id, "completed")

        await _emit_event(
            on_event,
            _event(
                "verdict_ready",
                run_id,
                verdict=judge_result.verdict.model_dump(mode="json"),
                blinding_map=dict(judge_result.blinding_map),
                short_circuited=judge_result.short_circuited,
            ),
        )
        await _emit_event(
            on_event,
            _event(
                "run_completed",
                run_id,
                path="DEBATE",
                status="completed",
            ),
        )
        return FullPipelineResult(
            run_id=run_id,
            mode=mode,
            frame=frame,
            path="DEBATE",
            gate_result=gate_result,
            cross_exam=cross_exam,
            judge_result=judge_result,
            pro_error=pro_error,
            con_error=con_error,
            total_usage=total_usage,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        if storage is not None:
            try:
                storage.update_run_status(run_id, "failed")
            except Exception:  # noqa: BLE001 - status update is best effort
                pass
        await _emit_event(
            on_event,
            _event(
                "run_failed",
                run_id,
                error=sanitize_error(exc, secrets=secrets),
            ),
        )
        raise
