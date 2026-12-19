"""Stage 1: frame a research query as a debatable question or factual lookup."""

from __future__ import annotations

import json

from evidencelens.llm_client import HybridLLMClient, LLMUsage
from evidencelens.schemas import ResearchFrame
from evidencelens.storage import EvidenceStore as Storage

_FRAMER_SYSTEM_PROMPT = (
    "You are the FRAMER for EvidenceLens, an adversarial research engine. "
    "Analyze the research question and return ONLY one JSON object that "
    "matches the ResearchFrame schema. Do not include markdown fences or "
    "extra text. "
    "Set is_debatable=false for simple factual lookups (version numbers, "
    "syntax, definitions). Set is_debatable=true for technical trade-offs, "
    "benchmarks, architecture choices, or competing claims. "
    "Write opposing, falsifiable pro_thesis and con_thesis statements. "
    "Provide 3 to 5 concrete, measurable rubric_criteria."
)


async def frame_query(
    query: str,
    client: HybridLLMClient,
    *,
    storage: Storage | None = None,
    run_id: str | None = None,
) -> tuple[ResearchFrame, LLMUsage]:
    """Turn a raw query into a strict ResearchFrame using the framer role."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    cleaned_query = query.strip()

    schema = json.dumps(ResearchFrame.model_json_schema(), ensure_ascii=False)
    user_prompt = (
        f"Research question: {cleaned_query}\n\n"
        "Return a ResearchFrame JSON object that matches this schema:\n"
        f"{schema}"
    )
    frame, usage = await client.complete_structured(
        role="framer",
        system_prompt=_FRAMER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=ResearchFrame,
    )
    if frame.query != cleaned_query:
        frame = frame.model_copy(update={"query": cleaned_query})

    if storage is not None and run_id is not None:
        storage.save_stage_output(
            run_id,
            "framer",
            frame,
            model_used=usage.model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            latency_ms=usage.latency_ms,
        )
    return frame, usage
