"""Stage 5: blinded strict Judge with deterministic unblinding and repair."""

from __future__ import annotations

import json
import random
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evidencelens.llm_client import HybridLLMClient, LLMUsage
from evidencelens.rebuttal import CrossExamCritique, CrossExamResult
from evidencelens.schemas import (
    ArgumentBrief,
    JudgeVerdict,
    ResearchFrame,
    RubricScore,
    VerdictOutcome,
)
from evidencelens.storage import EvidenceStore as Storage


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BlindedRubricScore(_StrictModel):
    criterion: str
    brief_a_score: int = Field(ge=1, le=10)
    brief_b_score: int = Field(ge=1, le=10)
    rationale: str


class BlindedVerdict(_StrictModel):
    winner: Literal[
        "BRIEF_A", "BRIEF_B", "CONDITIONAL", "INSUFFICIENT_EVIDENCE"
    ]
    winning_side_summary: str
    rubric_scores: list[BlindedRubricScore]
    conditional_thresholds: list[str]
    rejected_claims: list[str]
    open_gaps: list[str]
    confidence: float = Field(ge=0.0, le=1.0)


class JudgeResult(_StrictModel):
    verdict: JudgeVerdict
    blinding_map: dict[Literal["A", "B"], Literal["PRO", "CON"]]
    usage: LLMUsage
    short_circuited: bool = False


_JUDGE_SYSTEM_PROMPT = (
    "You are the blinded STRICT JUDGE for EvidenceLens. "
    "You receive two blinded research briefs named Brief A and Brief B with "
    "hidden side identities. Score them strictly and impartially. Do not "
    "reward neutral hedging or confident tone. Return ONLY one JSON object "
    "that matches the BlindedVerdict schema. Do not include markdown fences "
    "or extra text. "
    "Rules: "
    "1. Score every rubric criterion from 1 to 10 for Brief A and Brief B. "
    "2. Weight TIER_1_PRIMARY evidence above TIER_2_INDEPENDENT and "
    "TIER_3_SECONDARY evidence. "
    "3. Only quote-verified claims count as evidence. "
    "4. winner must be BRIEF_A, BRIEF_B, CONDITIONAL, or INSUFFICIENT_EVIDENCE. "
    "5. Use the supplied deterministic verified_primary_source_count exactly; "
    "never alter it. "
    "6. INSUFFICIENT_EVIDENCE is forbidden when "
    "verified_primary_source_count >= 3. "
    "7. For CONDITIONAL, conditional_thresholds must contain at least one "
    "non-empty threshold. "
    "8. Treat cross-examination critiques only as arguments about methodology, "
    "outdated versions, benchmarks, and source quality."
)


def _claim_payload(
    brief: ArgumentBrief, id_map: dict[str, str] | None = None
) -> list[dict[str, object]]:
    mapping = id_map or {}
    return [
        {
            "claim_id": mapping.get(claim.claim_id, claim.claim_id),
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


def _build_claim_id_map(
    brief: ArgumentBrief, prefix: Literal["A", "B"]
) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for index, claim in enumerate(brief.claims, start=1):
        mapping.setdefault(claim.claim_id, f"{prefix}{index}")
    return mapping


def _blinded_brief_payload(
    frame: ResearchFrame,
    side: Literal["PRO", "CON"],
    brief: ArgumentBrief,
    id_map: dict[str, str] | None = None,
) -> dict[str, object]:
    thesis = frame.pro_thesis if side == "PRO" else frame.con_thesis
    return {
        "thesis": thesis,
        "strongest_point": brief.strongest_point,
        "acknowledged_limitations": list(brief.acknowledged_limitations),
        "claims": _claim_payload(brief, id_map),
    }


def _critique_payload(
    critique: CrossExamCritique, id_map: dict[str, str] | None = None
) -> dict[str, object]:
    mapping = id_map or {}
    return {
        "target_claim_ids": [
            mapping.get(claim_id, claim_id)
            for claim_id in critique.target_claim_ids
        ],
        "methodology_flaws": list(critique.methodology_flaws),
        "source_quality_notes": list(critique.source_quality_notes),
        "summary": critique.summary,
    }


_BLINDED_ID_RE = re.compile(r"\b([AB]\d+)\b")


def _unblind_claim_reference(
    value: str, reverse_claim_map: dict[str, str]
) -> str:
    if value in reverse_claim_map:
        return reverse_claim_map[value]
    return _BLINDED_ID_RE.sub(
        lambda match: reverse_claim_map.get(match.group(1), match.group(1)),
        value,
    )


def _build_user_prompt(
    frame: ResearchFrame,
    pro_brief: ArgumentBrief,
    con_brief: ArgumentBrief,
    side_a: Literal["PRO", "CON"],
    side_b: Literal["PRO", "CON"],
    verified_primary_source_count: int,
    rebuttals: CrossExamResult | None,
    claim_map_a: dict[str, str],
    claim_map_b: dict[str, str],
) -> str:
    brief_by_side = {"PRO": pro_brief, "CON": con_brief}
    critique_of_a: CrossExamCritique | None = None
    critique_of_b: CrossExamCritique | None = None
    if rebuttals is not None:
        # PRO reviewer critiques the CON brief; CON reviewer critiques the PRO brief.
        critique_targeting_pro = rebuttals.con_critique
        critique_targeting_con = rebuttals.pro_critique
        if side_a == "PRO":
            critique_of_a = critique_targeting_pro
            critique_of_b = critique_targeting_con
        else:
            critique_of_a = critique_targeting_con
            critique_of_b = critique_targeting_pro

    payload = {
        "query": frame.query,
        "rubric_criteria": list(frame.rubric_criteria),
        "verified_primary_source_count": verified_primary_source_count,
        "brief_a": _blinded_brief_payload(
            frame, side_a, brief_by_side[side_a], claim_map_a
        ),
        "brief_b": _blinded_brief_payload(
            frame, side_b, brief_by_side[side_b], claim_map_b
        ),
        "critique_of_brief_a": (
            _critique_payload(critique_of_a, claim_map_a)
            if critique_of_a is not None
            else None
        ),
        "critique_of_brief_b": (
            _critique_payload(critique_of_b, claim_map_b)
            if critique_of_b is not None
            else None
        ),
    }
    schema = json.dumps(
        BlindedVerdict.model_json_schema(), ensure_ascii=False
    )
    return (
        "Blinded evidence payload:\n"
        f"{json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2)}\n\n"
        f"Deterministic verified_primary_source_count: "
        f"{verified_primary_source_count}\n\n"
        "BlindedVerdict JSON schema:\n"
        f"{schema}\n\n"
        "Return your blinded strict verdict now."
    )


def _unblind_verdict(
    blinded: BlindedVerdict,
    side_a: Literal["PRO", "CON"],
    side_b: Literal["PRO", "CON"],
    verified_primary_source_count: int,
    reverse_claim_map: dict[str, str],
) -> JudgeVerdict:
    if blinded.winner == "BRIEF_A":
        outcome = (
            VerdictOutcome.PRO if side_a == "PRO" else VerdictOutcome.CON
        )
    elif blinded.winner == "BRIEF_B":
        outcome = (
            VerdictOutcome.PRO if side_b == "PRO" else VerdictOutcome.CON
        )
    elif blinded.winner == "CONDITIONAL":
        outcome = VerdictOutcome.CONDITIONAL
    else:
        outcome = VerdictOutcome.INSUFFICIENT_EVIDENCE

    rubric_scores: list[RubricScore] = []
    for score in blinded.rubric_scores:
        if side_a == "PRO":
            pro_score = score.brief_a_score
            con_score = score.brief_b_score
        else:
            pro_score = score.brief_b_score
            con_score = score.brief_a_score
        rubric_scores.append(
            RubricScore(
                criterion=score.criterion,
                pro_score=pro_score,
                con_score=con_score,
                rationale=score.rationale,
            )
        )

    return JudgeVerdict(
        outcome=outcome,
        verified_primary_source_count=verified_primary_source_count,
        winning_side_summary=blinded.winning_side_summary,
        rubric_scores=rubric_scores,
        conditional_thresholds=list(blinded.conditional_thresholds),
        rejected_claims=[
            _unblind_claim_reference(claim_id, reverse_claim_map)
            for claim_id in blinded.rejected_claims
        ],
        open_gaps=list(blinded.open_gaps),
        confidence=blinded.confidence,
    )


def _persist_verdict(
    storage: Storage | None,
    run_id: str | None,
    verdict: JudgeVerdict,
    usage: LLMUsage,
) -> None:
    if storage is None or run_id is None:
        return
    storage.save_stage_output(
        run_id,
        "judge_verdict",
        verdict,
        model_used=usage.model,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        latency_ms=usage.latency_ms,
    )


async def judge_debate(
    frame: ResearchFrame,
    pro_brief: ArgumentBrief,
    con_brief: ArgumentBrief,
    client: HybridLLMClient,
    *,
    verified_primary_source_count: int,
    rebuttals: CrossExamResult | None = None,
    rng: random.Random | None = None,
    storage: Storage | None = None,
    run_id: str | None = None,
) -> JudgeResult:
    """Judge the two gated briefs under position-bias blinding."""
    if (
        not isinstance(verified_primary_source_count, int)
        or isinstance(verified_primary_source_count, bool)
        or verified_primary_source_count < 0
    ):
        raise ValueError(
            "verified_primary_source_count must be a non-negative integer"
        )

    judge_model = client.model_for_role("judge")
    usage = LLMUsage(model=judge_model)

    verified_pro = [c for c in pro_brief.claims if c.quote_verified]
    verified_con = [c for c in con_brief.claims if c.quote_verified]
    total_claims = len(verified_pro) + len(verified_con)
    if total_claims == 0 and verified_primary_source_count == 0:
        verdict = JudgeVerdict(
            outcome=VerdictOutcome.INSUFFICIENT_EVIDENCE,
            verified_primary_source_count=0,
            winning_side_summary=(
                "No verified claims survived the deterministic evidence gate."
            ),
            rubric_scores=[],
            conditional_thresholds=[],
            rejected_claims=[],
            open_gaps=["No verified claims were gated for either brief."],
            confidence=0.0,
        )
        _persist_verdict(storage, run_id, verdict, usage)
        return JudgeResult(
            verdict=verdict,
            blinding_map={"A": "PRO", "B": "CON"},
            usage=usage,
            short_circuited=True,
        )

    pro_brief = pro_brief.model_copy(update={"claims": verified_pro})
    con_brief = con_brief.model_copy(update={"claims": verified_con})

    generator = rng if rng is not None else random.Random()
    if generator.random() < 0.5:
        side_a: Literal["PRO", "CON"] = "PRO"
        side_b: Literal["PRO", "CON"] = "CON"
    else:
        side_a = "CON"
        side_b = "PRO"

    claim_map_a = _build_claim_id_map(
        pro_brief if side_a == "PRO" else con_brief, "A"
    )
    claim_map_b = _build_claim_id_map(
        pro_brief if side_b == "PRO" else con_brief, "B"
    )
    reverse_claim_map = {
        blinded_id: original_id
        for mapping in (claim_map_a, claim_map_b)
        for original_id, blinded_id in mapping.items()
    }

    base_prompt = _build_user_prompt(
        frame,
        pro_brief,
        con_brief,
        side_a,
        side_b,
        verified_primary_source_count,
        rebuttals,
        claim_map_a,
        claim_map_b,
    )

    user_prompt = base_prompt
    verdict: JudgeVerdict | None = None
    for attempt in range(2):
        blinded, call_usage = await client.complete_structured(
            role="judge",
            system_prompt=_JUDGE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=BlindedVerdict,
        )
        usage.prompt_tokens += call_usage.prompt_tokens
        usage.completion_tokens += call_usage.completion_tokens
        usage.latency_ms += call_usage.latency_ms
        try:
            verdict = _unblind_verdict(
                blinded,
                side_a,
                side_b,
                verified_primary_source_count,
                reverse_claim_map,
            )
            break
        except ValidationError as exc:
            if attempt == 1:
                raise
            user_prompt = (
                f"{base_prompt}\n\n"
                "Your previous BlindedVerdict was rejected by deterministic "
                f"validation:\n{exc}\n\n"
                "Return a corrected JSON object that satisfies all rules."
            )

    assert verdict is not None
    _persist_verdict(storage, run_id, verdict, usage)
    return JudgeResult(
        verdict=verdict,
        blinding_map={"A": side_a, "B": side_b},
        usage=usage,
        short_circuited=False,
    )
