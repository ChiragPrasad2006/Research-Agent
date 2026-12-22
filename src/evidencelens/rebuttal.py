"""Deep Mode Stage 4: one-round parallel cross-examination (zero new claims)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from evidencelens.llm_client import HybridLLMClient, LLMUsage
from evidencelens.schemas import ArgumentBrief, ResearchFrame
from evidencelens.storage import EvidenceStore as Storage


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CrossExamCritique(_StrictModel):
    reviewer_side: Literal["PRO", "CON"]
    target_claim_ids: list[str]
    methodology_flaws: list[str]
    source_quality_notes: list[str]
    summary: str


class CrossExamResult(_StrictModel):
    pro_critique: CrossExamCritique | None
    con_critique: CrossExamCritique | None
    errors: dict[str, str]
    total_usage: LLMUsage


def _claim_payload(brief: ArgumentBrief) -> list[dict[str, object]]:
    return [
        {
            "claim_id": claim.claim_id,
            "claim_text": claim.claim_text,
            "source_url": claim.source_url,
            "exact_excerpt": claim.exact_excerpt,
            "published_at": claim.published_at,
            "retrieved_at": claim.retrieved_at.isoformat(),
            "source_tier": claim.source_tier.value,
            "quote_verified": claim.quote_verified,
        }
        for claim in brief.claims
    ]


def _critique_prompts(
    frame: ResearchFrame,
    reviewer_side: Literal["PRO", "CON"],
    target_brief: ArgumentBrief,
) -> tuple[str, str]:
    target_side = target_brief.side
    system_prompt = (
        f"You are the {reviewer_side} CROSS-EXAMINATION reviewer for EvidenceLens. "
        f"Your job is to attack the opposing {target_side} brief. "
        "Attack ONLY: methodology flaws, outdated versions, cherry-picked "
        "benchmarks, and source quality weaknesses. Do NOT introduce any new "
        "claims, facts, or unverified sources. Return ONLY one JSON object that "
        "matches the CrossExamCritique schema. Do not include markdown fences "
        "or extra text. "
        f"reviewer_side must be '{reviewer_side}'. "
        "Keep the critique concise: at most 3 items per list and a short summary. "
        "Every target_claim_ids entry must be a claim_id that appears in the "
        "target brief."
    )
    schema = json.dumps(CrossExamCritique.model_json_schema(), ensure_ascii=False)
    target_thesis = (
        frame.con_thesis if target_side == "CON" else frame.pro_thesis
    )
    payload = {
        "query": frame.query,
        "rubric_criteria": frame.rubric_criteria,
        "target_side": target_side,
        "target_thesis": target_thesis,
        "target_strongest_point": target_brief.strongest_point,
        "target_acknowledged_limitations": target_brief.acknowledged_limitations,
        "target_claims": _claim_payload(target_brief),
    }
    user_prompt = (
        "Target brief to cross-examine:\n"
        f"{json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2)}\n\n"
        "CrossExamCritique JSON schema:\n"
        f"{schema}\n\n"
        "Write the concise cross-examination critique now."
    )
    return system_prompt, user_prompt


def _accumulate_usage(total: LLMUsage, usage: LLMUsage) -> None:
    total.prompt_tokens += usage.prompt_tokens
    total.completion_tokens += usage.completion_tokens
    total.latency_ms += usage.latency_ms


async def run_cross_examination(
    frame: ResearchFrame,
    pro_brief: ArgumentBrief,
    con_brief: ArgumentBrief,
    client: HybridLLMClient,
    *,
    storage: Storage | None = None,
    run_id: str | None = None,
) -> CrossExamResult:
    """Run one parallel round of cross-examination in DEEP mode.

    Both briefs must have at least one claim. Otherwise zero LLM calls are made.
    Normal per-side failures are captured in ``errors``; cancellation propagates.
    """
    combined_model = (
        f"{client.model_for_role('advocate')}+{client.model_for_role('skeptic')}"
    )
    total_usage = LLMUsage(model=combined_model)

    verified_pro = [c for c in pro_brief.claims if c.quote_verified]
    verified_con = [c for c in con_brief.claims if c.quote_verified]
    if not verified_pro or not verified_con:
        return CrossExamResult(
            pro_critique=None,
            con_critique=None,
            errors={},
            total_usage=total_usage,
        )

    pro_brief = pro_brief.model_copy(update={"claims": verified_pro})
    con_brief = con_brief.model_copy(update={"claims": verified_con})
    pro_system, pro_user = _critique_prompts(frame, "PRO", con_brief)
    con_system, con_user = _critique_prompts(frame, "CON", pro_brief)

    async def _run_side(
        role: Literal["advocate", "skeptic"],
        reviewer_side: Literal["PRO", "CON"],
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[CrossExamCritique, LLMUsage]:
        resolved_model = client.model_for_role(role)
        sampling_overrides: dict[str, Any] = {"max_tokens": 512}
        if "nemotron-3.5-super-vl" in resolved_model.lower():
            sampling_overrides["extra_body"] = {"reasoning_effort": "none"}
        critique, usage = await client.complete_structured(
            role=role,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=CrossExamCritique,
            sampling_overrides=sampling_overrides,
        )
        if critique.reviewer_side != reviewer_side:
            critique = critique.model_copy(
                update={"reviewer_side": reviewer_side}
            )
        return critique, usage

    outcomes = await asyncio.gather(
        _run_side("advocate", "PRO", pro_system, pro_user),
        _run_side("skeptic", "CON", con_system, con_user),
        return_exceptions=True,
    )

    for outcome in outcomes:
        if isinstance(outcome, BaseException) and not isinstance(
            outcome, Exception
        ):
            raise outcome

    errors: dict[str, str] = {}
    pro_critique: CrossExamCritique | None = None
    con_critique: CrossExamCritique | None = None
    side_usages: dict[str, LLMUsage] = {}

    pro_outcome, con_outcome = outcomes
    if isinstance(pro_outcome, Exception):
        errors["PRO"] = f"{type(pro_outcome).__name__}: {pro_outcome}"
    else:
        pro_critique, pro_usage = pro_outcome
        side_usages["PRO"] = pro_usage
        _accumulate_usage(total_usage, pro_usage)

    if isinstance(con_outcome, Exception):
        errors["CON"] = f"{type(con_outcome).__name__}: {con_outcome}"
    else:
        con_critique, con_usage = con_outcome
        side_usages["CON"] = con_usage
        _accumulate_usage(total_usage, con_usage)

    if storage is not None and run_id is not None:
        for stage_name, side, critique in (
            ("rebuttal_advocate", "PRO", pro_critique),
            ("rebuttal_skeptic", "CON", con_critique),
        ):
            if critique is None:
                continue
            usage = side_usages.get(side)
            storage.save_stage_output(
                run_id,
                stage_name,
                critique,
                model_used=(
                    client.model_for_role(
                        "advocate" if side == "PRO" else "skeptic"
                    )
                    if usage is None
                    else usage.model
                ),
                prompt_tokens=usage.prompt_tokens if usage else None,
                completion_tokens=usage.completion_tokens if usage else None,
                latency_ms=usage.latency_ms if usage else None,
            )

    return CrossExamResult(
        pro_critique=pro_critique,
        con_critique=con_critique,
        errors=errors,
        total_usage=total_usage,
    )
