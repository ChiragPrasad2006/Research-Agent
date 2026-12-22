"""Sequential baseline-versus-debate evaluation harness for Phase 5."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Literal, Sequence

from pydantic import BaseModel, ConfigDict

from evidencelens.baseline import (
    BaselineRunResult,
    run_baseline_research,
)
from evidencelens.costs import estimate_usage_cost, summarize_stage_costs
from evidencelens.evidence_gate import normalize_url
from evidencelens.evals.dataset import EvalCase
from evidencelens.llm_client import HybridLLMClient
from evidencelens.pipeline import (
    FullPipelineResult,
    collect_secret_values,
    run_full_research_pipeline,
    sanitize_error,
)
from evidencelens.schemas import ResearchMode, SourceTier
from evidencelens.storage import EvidenceStore as Storage
from evidencelens.tools.web import WebToolkit


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SystemMetrics(_StrictModel):
    submitted_claims: int
    verified_claims: int
    dropped_claims: int
    quote_verification_rate: float
    unsupported_claim_rate: float
    verified_primary_source_count: int
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    error: str | None = None


class CaseComparison(_StrictModel):
    case_id: str
    query: str
    expected_debatable: bool
    baseline: SystemMetrics
    debate: SystemMetrics
    detected_debatable: bool | None
    verdict_outcome: str | None
    verdict_confidence: float | None


class EvalAggregate(_StrictModel):
    cases_total: int
    cases_succeeded: int
    avg_quote_verification_rate: float
    avg_unsupported_claim_rate: float
    avg_primary_sources: float
    avg_latency_ms: float
    total_estimated_cost_usd: float


class EvalSuiteReport(_StrictModel):
    created_at: datetime
    baseline_summary: EvalAggregate
    debate_summary: EvalAggregate
    comparisons: list[CaseComparison]


def _rate(part: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return part / total


def _empty_metrics(error: str) -> SystemMetrics:
    return SystemMetrics(
        submitted_claims=0,
        verified_claims=0,
        dropped_claims=0,
        quote_verification_rate=0.0,
        unsupported_claim_rate=0.0,
        verified_primary_source_count=0,
        latency_ms=0.0,
        prompt_tokens=0,
        completion_tokens=0,
        estimated_cost_usd=0.0,
        error=error,
    )


def _metrics_from_baseline(result: BaselineRunResult) -> SystemMetrics:
    verified = len(result.verified_claims)
    dropped = len(result.dropped_claims)
    submitted = verified + dropped
    return SystemMetrics(
        submitted_claims=submitted,
        verified_claims=verified,
        dropped_claims=dropped,
        quote_verification_rate=_rate(verified, submitted),
        unsupported_claim_rate=_rate(dropped, submitted),
        verified_primary_source_count=result.verified_primary_source_count,
        latency_ms=result.latency_ms,
        prompt_tokens=result.total_usage.prompt_tokens,
        completion_tokens=result.total_usage.completion_tokens,
        estimated_cost_usd=result.estimated_cost_usd,
        error=None,
    )


def _primary_from_brief(brief: Any) -> int:
    claims = getattr(brief, "verified_claims", None)
    if not isinstance(claims, list):
        return 0
    urls: set[str] = set()
    for claim in claims:
        tier = getattr(claim, "source_tier", None)
        tier_value = getattr(tier, "value", tier)
        if tier_value != SourceTier.TIER_1_PRIMARY.value:
            continue
        try:
            urls.add(normalize_url(claim.source_url))
        except (AttributeError, ValueError):
            continue
    return len(urls)


def _debate_error_summary(
    result: FullPipelineResult, *, secrets: list[str] | None = None
) -> str | None:
    """Collect partial Debate failures so the report never hides them."""
    parts: list[str] = []
    for label in ("pro_error", "con_error"):
        raw = getattr(result, label, None)
        if raw:
            parts.append(
                f"{label}: {sanitize_error(str(raw), secrets=secrets)}"
            )
    cross_exam = getattr(result, "cross_exam", None)
    errors = (
        getattr(cross_exam, "errors", None)
        if cross_exam is not None
        else None
    )
    if isinstance(errors, dict):
        for side in sorted(errors, key=str):
            message = errors.get(side)
            if message:
                parts.append(
                    f"cross_exam_{str(side).lower()}_error: "
                    f"{sanitize_error(str(message), secrets=secrets)}"
                )
    return "; ".join(parts) if parts else None


def _metrics_from_pipeline(
    result: FullPipelineResult,
    *,
    storage: Storage | None = None,
    error: str | None = None,
) -> SystemMetrics:
    gate = getattr(result, "gate_result", None)
    fast = getattr(result, "fast_result", None)
    if gate is not None:
        submitted = int(gate.total_claims_submitted)
        verified = int(gate.total_claims_verified)
        dropped = int(gate.total_claims_dropped)
        primary_count = int(gate.verified_primary_source_count)
    elif fast is not None:
        brief = fast.brief
        verified = len(brief.verified_claims)
        dropped = len(brief.dropped_claims)
        submitted = verified + dropped
        primary_count = _primary_from_brief(brief)
    else:
        submitted = verified = dropped = primary_count = 0

    usage = result.total_usage
    run_id = getattr(result, "run_id", None)
    if storage is not None and run_id:
        stages = storage.get_run_stages(run_id)
        if stages:
            cost = float(summarize_stage_costs(stages)["total_cost_usd"])
        else:
            cost = estimate_usage_cost(usage).total_cost_usd
    else:
        # shortcut: without storage, total_usage carries only framer's model ID; pass storage for exact per-stage pricing.
        cost = estimate_usage_cost(usage).total_cost_usd
    return SystemMetrics(
        submitted_claims=submitted,
        verified_claims=verified,
        dropped_claims=dropped,
        quote_verification_rate=_rate(verified, submitted),
        unsupported_claim_rate=_rate(dropped, submitted),
        verified_primary_source_count=primary_count,
        latency_ms=float(usage.latency_ms),
        prompt_tokens=int(usage.prompt_tokens),
        completion_tokens=int(usage.completion_tokens),
        estimated_cost_usd=cost,
        error=error,
    )


def _aggregate(metrics_list: list[SystemMetrics]) -> EvalAggregate:
    succeeded = [item for item in metrics_list if item.error is None]
    count = len(succeeded)

    def _avg(attribute: str) -> float:
        if count == 0:
            return 0.0
        return sum(float(getattr(item, attribute)) for item in succeeded) / count

    return EvalAggregate(
        cases_total=len(metrics_list),
        cases_succeeded=count,
        avg_quote_verification_rate=_avg("quote_verification_rate"),
        avg_unsupported_claim_rate=_avg("unsupported_claim_rate"),
        avg_primary_sources=_avg("verified_primary_source_count"),
        avg_latency_ms=_avg("latency_ms"),
        total_estimated_cost_usd=sum(
            item.estimated_cost_usd for item in metrics_list
        ),
    )


async def run_eval_suite(
    cases: Sequence[EvalCase],
    client: HybridLLMClient,
    toolkit: WebToolkit,
    *,
    storage: Storage | None = None,
    debate_mode: ResearchMode = ResearchMode.STANDARD,
    baseline_role: Literal["advocate", "skeptic", "framer", "judge"] = "skeptic",
    limit: int | None = None,
) -> EvalSuiteReport:
    """Run baseline and debate sequentially for each case, isolating failures."""
    selected = list(cases)
    if limit is not None:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        selected = selected[:limit]

    secrets = collect_secret_values(getattr(client, "settings", None))
    comparisons: list[CaseComparison] = []

    for case in selected:
        baseline_metrics: SystemMetrics
        try:
            baseline_result = await run_baseline_research(
                case.query,
                client,
                toolkit,
                role=baseline_role,
                storage=storage,
            )
            baseline_metrics = _metrics_from_baseline(baseline_result)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - keep the suite running
            baseline_metrics = _empty_metrics(
                sanitize_error(exc, secrets=secrets)
            )

        detected_debatable: bool | None = None
        verdict_outcome: str | None = None
        verdict_confidence: float | None = None
        try:
            debate_result = await run_full_research_pipeline(
                case.query,
                mode=debate_mode,
                client=client,
                toolkit=toolkit,
                storage=storage,
            )
            debate_metrics = _metrics_from_pipeline(
                debate_result,
                storage=storage,
                error=_debate_error_summary(debate_result, secrets=secrets),
            )
            frame = getattr(debate_result, "frame", None)
            if frame is not None:
                detected_debatable = bool(frame.is_debatable)
            judge_result = getattr(debate_result, "judge_result", None)
            if judge_result is not None:
                verdict = judge_result.verdict
                outcome = getattr(verdict.outcome, "value", verdict.outcome)
                verdict_outcome = str(outcome)
                verdict_confidence = float(verdict.confidence)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - keep the suite running
            debate_metrics = _empty_metrics(
                sanitize_error(exc, secrets=secrets)
            )

        comparisons.append(
            CaseComparison(
                case_id=case.case_id,
                query=case.query,
                expected_debatable=case.expected_debatable,
                baseline=baseline_metrics,
                debate=debate_metrics,
                detected_debatable=detected_debatable,
                verdict_outcome=verdict_outcome,
                verdict_confidence=verdict_confidence,
            )
        )

    return EvalSuiteReport(
        created_at=datetime.now(timezone.utc),
        baseline_summary=_aggregate([item.baseline for item in comparisons]),
        debate_summary=_aggregate([item.debate for item in comparisons]),
        comparisons=comparisons,
    )


def _md_cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def _fmt_avg(summary: EvalAggregate, value: float, decimals: int = 2) -> str:
    if summary.cases_succeeded == 0 and summary.cases_total > 0:
        return "n/a"
    return f"{value:.{decimals}f}"


def render_eval_markdown(report: EvalSuiteReport) -> str:
    """Render the evaluation report as a Markdown comparison for review."""
    base = report.baseline_summary
    debate = report.debate_summary
    lines: list[str] = [
        "# EvidenceLens Evaluation Report",
        "",
        f"- **Generated at:** {report.created_at.isoformat()}",
        f"- **Cases:** {len(report.comparisons)}",
        "",
        "## Aggregate Comparison",
        "",
        "| Metric | Baseline | Debate |",
        "| --- | ---: | ---: |",
        f"| Cases total | {base.cases_total} | {debate.cases_total} |",
        (
            f"| Cases succeeded | {base.cases_succeeded} | "
            f"{debate.cases_succeeded} |"
        ),
        (
            "| Avg quote verification rate | "
            f"{_fmt_avg(base, base.avg_quote_verification_rate)} | "
            f"{_fmt_avg(debate, debate.avg_quote_verification_rate)} |"
        ),
        (
            "| Avg unsupported claim rate | "
            f"{_fmt_avg(base, base.avg_unsupported_claim_rate)} | "
            f"{_fmt_avg(debate, debate.avg_unsupported_claim_rate)} |"
        ),
        (
            "| Avg verified primary sources | "
            f"{_fmt_avg(base, base.avg_primary_sources)} | "
            f"{_fmt_avg(debate, debate.avg_primary_sources)} |"
        ),
        (
            f"| Avg latency (ms) | {_fmt_avg(base, base.avg_latency_ms, 1)} | "
            f"{_fmt_avg(debate, debate.avg_latency_ms, 1)} |"
        ),
        (
            "| Total estimated cost (USD) | "
            f"{base.total_estimated_cost_usd:.6f} | "
            f"{debate.total_estimated_cost_usd:.6f} |"
        ),
        "",
        "## Per-Case Results",
        "",
        "| Case | Query | Debatable (expected / detected) | "
        "Baseline verified/submitted | Baseline quote rate | "
        "Baseline primary sources | Baseline cost (USD) | "
        "Debate verified/submitted | Debate quote rate | "
        "Debate primary sources | Debate cost (USD) | Verdict | "
        "Confidence | Errors |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: "
        "| ---: | --- | ---: | --- |",
    ]
    for case in report.comparisons:
        detected = (
            "n/a" if case.detected_debatable is None else str(case.detected_debatable)
        )
        debatable_cell = f"{case.expected_debatable} / {detected}"
        baseline = case.baseline
        debate_metrics = case.debate
        errors: list[str] = []
        if baseline.error:
            errors.append(f"baseline: {baseline.error}")
        if debate_metrics.error:
            errors.append(f"debate: {debate_metrics.error}")
        error_cell = "; ".join(errors) if errors else "-"
        confidence_cell = (
            f"{case.verdict_confidence:.2f}"
            if case.verdict_confidence is not None
            else "-"
        )
        lines.append(
            "| "
            f"{_md_cell(case.case_id)} | "
            f"{_md_cell(case.query)} | "
            f"{_md_cell(debatable_cell)} | "
            f"{baseline.verified_claims}/{baseline.submitted_claims} | "
            f"{baseline.quote_verification_rate:.2f} | "
            f"{baseline.verified_primary_source_count} | "
            f"{baseline.estimated_cost_usd:.6f} | "
            f"{debate_metrics.verified_claims}/"
            f"{debate_metrics.submitted_claims} | "
            f"{debate_metrics.quote_verification_rate:.2f} | "
            f"{debate_metrics.verified_primary_source_count} | "
            f"{debate_metrics.estimated_cost_usd:.6f} | "
            f"{_md_cell(case.verdict_outcome or '-')} | "
            f"{confidence_cell} | "
            f"{_md_cell(error_cell)} |"
        )
    lines.append("")
    return "\n".join(lines)
