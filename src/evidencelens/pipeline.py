"""Phase 3 orchestration: Framer, Fast Path, parallel Pro/Con, Evidence Gate."""

from __future__ import annotations

import asyncio
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from evidencelens.agent import AgentRunResult, run_research_agent
from evidencelens.evidence_gate import (
    EvidenceGateResult,
    GatedBrief,
    gate_brief,
    run_evidence_gate,
)
from evidencelens.framer import frame_query
from evidencelens.llm_client import HybridLLMClient, LLMUsage
from evidencelens.schemas import ArgumentBrief, ResearchFrame, ResearchMode
from evidencelens.storage import EvidenceStore as Storage
from evidencelens.tools.web import FetchedPage, WebToolkit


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
