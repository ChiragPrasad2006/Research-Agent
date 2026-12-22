"""Deterministic LLM usage cost estimates for EvidenceLens Phase 5."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from evidencelens.llm_client import LLMUsage


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelPricing(_StrictModel):
    """USD price per one million prompt and completion tokens."""

    input_per_1m_usd: float
    output_per_1m_usd: float


class CostEstimate(_StrictModel):
    """Estimated USD cost for one LLM usage record."""

    model: str
    prompt_tokens: int
    completion_tokens: int
    input_cost_usd: float
    output_cost_usd: float
    total_cost_usd: float
    pricing_known: bool


DEFAULT_MODEL_PRICING: dict[str, ModelPricing] = {
    # NVIDIA NIM prototyping tier is free.
    "nvidia_nim/": ModelPricing(input_per_1m_usd=0.0, output_per_1m_usd=0.0),
    "nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b": ModelPricing(
        input_per_1m_usd=0.0, output_per_1m_usd=0.0
    ),
    "nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b": ModelPricing(
        input_per_1m_usd=0.0, output_per_1m_usd=0.0
    ),
    # OpenRouter paid tiers.
    "openrouter/deepseek/deepseek-v4.1-flash-1214": ModelPricing(
        input_per_1m_usd=0.034, output_per_1m_usd=0.46
    ),
    "openrouter/anthropic/claude-sonnet-5.5": ModelPricing(
        input_per_1m_usd=2.0, output_per_1m_usd=10.0
    ),
}


def _lookup_pricing(
    model: str, pricing: dict[str, ModelPricing]
) -> ModelPricing | None:
    normalized = (model or "").strip().lower()
    if not normalized:
        return None

    by_key = {key.strip().lower(): value for key, value in pricing.items()}
    if normalized in by_key:
        return by_key[normalized]

    for prefix in sorted(by_key, key=len, reverse=True):
        if prefix and normalized.startswith(prefix):
            return by_key[prefix]
    return None


def estimate_usage_cost(
    usage: LLMUsage,
    pricing: dict[str, ModelPricing] | None = None,
) -> CostEstimate:
    """Estimate USD cost for an LLMUsage record without network calls."""
    table = pricing if pricing is not None else DEFAULT_MODEL_PRICING
    resolved = _lookup_pricing(usage.model, table)
    if resolved is None:
        return CostEstimate(
            model=usage.model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            input_cost_usd=0.0,
            output_cost_usd=0.0,
            total_cost_usd=0.0,
            pricing_known=False,
        )

    input_cost = (usage.prompt_tokens / 1_000_000) * resolved.input_per_1m_usd
    output_cost = (usage.completion_tokens / 1_000_000) * resolved.output_per_1m_usd
    return CostEstimate(
        model=usage.model,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        input_cost_usd=input_cost,
        output_cost_usd=output_cost,
        total_cost_usd=input_cost + output_cost,
        pricing_known=True,
    )


_AGGREGATE_STAGE_GUARDS: dict[str, frozenset[str]] = {
    "evidence_gate": frozenset({"framer", "agent_advocate", "agent_skeptic"}),
    "fast_path": frozenset({"framer", "agent_advocate"}),
}


def summarize_stage_costs(stage_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate token counts, latency, and USD cost across persisted stages."""
    stage_names = {
        str(stage.get("stage_name") or "")
        for stage in stage_outputs
        if isinstance(stage, dict)
    }
    prompt_tokens = 0
    completion_tokens = 0
    latency_ms = 0.0
    total_cost_usd = 0.0
    pricing_known = True

    for stage in stage_outputs:
        name = str(stage.get("stage_name") or "")
        # Pipeline persists cumulative usage on gate/fast summary rows; skip to avoid double-counting.
        guard = _AGGREGATE_STAGE_GUARDS.get(name)
        if guard and stage_names & guard:
            continue
        stage_prompt = int(stage.get("prompt_tokens") or 0)
        stage_completion = int(stage.get("completion_tokens") or 0)
        stage_latency = float(stage.get("latency_ms") or 0.0)
        model_used = str(stage.get("model_used") or "")
        prompt_tokens += stage_prompt
        completion_tokens += stage_completion
        latency_ms += stage_latency
        estimate = estimate_usage_cost(
            LLMUsage(
                model=model_used,
                prompt_tokens=stage_prompt,
                completion_tokens=stage_completion,
            )
        )
        total_cost_usd += estimate.total_cost_usd
        pricing_known = pricing_known and estimate.pricing_known

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "latency_ms": latency_ms,
        "total_cost_usd": total_cost_usd,
        "pricing_known": pricing_known,
    }
