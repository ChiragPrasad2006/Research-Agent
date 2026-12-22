"""Offline Phase 5 tests. No live network, DNS, or LLM calls are made."""

from __future__ import annotations

import asyncio
import io
import json
import random
import sqlite3
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import httpx
import litellm
import pytest
from pydantic import ValidationError

import evidencelens.cli as cli_module
import evidencelens.evals.runner as eval_runner_module
import evidencelens.tools.web as web_module
from evidencelens.api import create_app
from evidencelens.baseline import (
    BaselineReport,
    run_baseline_research,
)
from evidencelens.config import (
    ADVOCATE_MODEL_ID,
    FRAMER_MODEL_ID,
    JUDGE_MODEL_ID,
    SKEPTIC_MODEL_ID,
    Settings,
)
from evidencelens.costs import (
    CostEstimate,
    ModelPricing,
    estimate_usage_cost,
    summarize_stage_costs,
)
from evidencelens.evals.dataset import DEFAULT_EVAL_CASES, EvalCase
from evidencelens.evals.runner import (
    CaseComparison,
    EvalAggregate,
    EvalSuiteReport,
    SystemMetrics,
    render_eval_markdown,
    run_eval_suite,
)
from evidencelens.evidence_gate import EvidenceGateResult, GatedBrief
from evidencelens.export import render_run_markdown
from evidencelens.judge import judge_debate
from evidencelens.llm_client import HybridLLMClient, LLMUsage
from evidencelens.rebuttal import (
    CrossExamCritique,
    CrossExamResult,
    run_cross_examination,
)
from evidencelens.schemas import (
    ArgumentBrief,
    EvidenceClaim,
    JudgeVerdict,
    ResearchFrame,
    ResearchMode,
    RubricScore,
    SourceTier,
    VerdictOutcome,
)
from evidencelens.storage import EvidenceStore
from evidencelens.tools.web import WebToolkit

FAKE_PUBLIC_IP = ["93.184.216.34"]
PRO_URL = "https://docs.python.org/pro-guide"
CON_URL = "https://blog.example.org/con-guide"
PRO_TEXT = (
    "Concurrent execution reduces total latency by forty percent in "
    "published benchmarks."
)
CON_TEXT = (
    "Concurrent execution increases memory use by fifty percent under "
    "peak load."
)
DEEPSEEK_MODEL = "openrouter/deepseek/deepseek-v4.1-flash-1214"


class FakePageResponse:
    def __init__(self, url: str) -> None:
        self.status_code = 200
        self.headers = {"content-type": "text/html; charset=utf-8"}
        self.url = url
        self.content = b"<html><body>page</body></html>"
        self.encoding = "utf-8"

    async def aiter_bytes(self):
        yield self.content


class FakeStreamCM:
    def __init__(self, response: Any) -> None:
        self._response = response

    async def __aenter__(self) -> Any:
        return self._response

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


class FakeHTTPClient:
    def __init__(self) -> None:
        self.get_calls: list[str] = []

    def stream(self, method: str, url: str, **kwargs: Any) -> FakeStreamCM:
        assert method == "GET"
        self.get_calls.append(url)
        return FakeStreamCM(FakePageResponse(url))

    async def aclose(self) -> None:
        return None


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {"nim_rpm_limit": 60000, "max_retries": 0}
    values.update(overrides)
    return Settings(_env_file=None, **values)


def patch_trafilatura(monkeypatch: pytest.MonkeyPatch) -> None:
    texts = {PRO_URL: PRO_TEXT, CON_URL: CON_TEXT}

    def fake_extract(html: str, **kwargs: Any):
        return texts.get(kwargs.get("url"), "Default page text content.")

    def fake_metadata(html: str, **kwargs: Any):
        return SimpleNamespace(title="Title", date="2025-01-02")

    monkeypatch.setattr(web_module.trafilatura, "extract", fake_extract)
    monkeypatch.setattr(
        web_module.trafilatura, "extract_metadata", fake_metadata
    )


def make_client_and_toolkit(
    monkeypatch: pytest.MonkeyPatch, settings: Settings | None = None
) -> tuple[HybridLLMClient, WebToolkit]:
    patch_trafilatura(monkeypatch)
    resolved = settings or make_settings()
    client = HybridLLMClient(resolved)
    toolkit = WebToolkit(
        resolved,
        http_client=FakeHTTPClient(),  # type: ignore[arg-type]
        resolver=lambda host: FAKE_PUBLIC_IP,
    )
    return client, toolkit


def make_tool_turn(
    *,
    tool_calls: list[tuple[str, str, str]] | None = None,
    content: str | None = None,
    finish_reason: str = "tool_calls",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
) -> SimpleNamespace:
    raw_calls = None
    if tool_calls is not None:
        raw_calls = [
            SimpleNamespace(
                id=call_id,
                type="function",
                function=SimpleNamespace(name=name, arguments=arguments),
            )
            for call_id, name, arguments in tool_calls
        ]
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content, tool_calls=raw_calls),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
    )


def structured_response(
    content: str, prompt_tokens: int = 30, completion_tokens: int = 15
) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=content),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
    )


def make_frame(*, debatable: bool = True) -> ResearchFrame:
    return ResearchFrame(
        query="Does parallelism help?",
        is_debatable=debatable,
        pro_thesis="Parallel agents reduce wall-clock time.",
        con_thesis="Parallel agents add coordination overhead.",
        rubric_criteria=[
            "Wall-clock time measured in seconds",
            "Memory use measured in megabytes",
            "Count of verified primary sources",
        ],
    )


def make_claim(
    *,
    claim_id: str,
    source_url: str,
    excerpt: str,
    tier: SourceTier = SourceTier.TIER_1_PRIMARY,
    verified: bool = True,
) -> EvidenceClaim:
    return EvidenceClaim(
        claim_id=claim_id,
        claim_text="Claim text.",
        source_url=source_url,
        exact_excerpt=excerpt,
        published_at="2025-01-01",
        retrieved_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        source_tier=tier,
        quote_verified=verified,
    )


def make_brief(
    *,
    side: str,
    model_used: str,
    url: str,
    excerpt: str,
    claim_id: str | None = None,
    tier: SourceTier = SourceTier.TIER_1_PRIMARY,
) -> ArgumentBrief:
    return ArgumentBrief(
        side=side,  # type: ignore[arg-type]
        model_used=model_used,
        claims=[
            make_claim(
                claim_id=claim_id or f"{side.lower()}-c1",
                source_url=url,
                excerpt=excerpt,
                tier=tier,
            )
        ],
        strongest_point="Strongest point.",
        acknowledged_limitations=["Limited evidence."],
    )


def critique_json(
    reviewer_side: str,
    target_claim_ids: list[str],
    summary: str = "Concise cross-examination critique.",
) -> str:
    return json.dumps(
        {
            "reviewer_side": reviewer_side,
            "target_claim_ids": target_claim_ids,
            "methodology_flaws": ["Small benchmark sample."],
            "source_quality_notes": ["Relies on a secondary blog post."],
            "summary": summary,
        }
    )


def claim_dict(
    claim_id: str,
    url: str,
    excerpt: str,
    *,
    tier: str = "TIER_1_PRIMARY",
) -> dict[str, Any]:
    return {
        "claim_id": claim_id,
        "claim_text": "Claim text.",
        "source_url": url,
        "exact_excerpt": excerpt,
        "published_at": "2025-01-02",
        "retrieved_at": "2026-01-01T00:00:00Z",
        "source_tier": tier,
        "quote_verified": False,
    }


def baseline_report_json(claims: list[dict[str, Any]]) -> str:
    return json.dumps(
        {
            "query": "ignored query",
            "model_used": SKEPTIC_MODEL_ID,
            "stance": "NEUTRAL",
            "executive_summary": "Balanced summary.",
            "claims": claims,
            "acknowledged_limitations": ["Only one source fetched."],
        }
    )


def blinded_verdict_json(
    *,
    winner: str = "BRIEF_A",
    rejected_claims: list[str] | None = None,
) -> str:
    return json.dumps(
        {
            "winner": winner,
            "winning_side_summary": "The winning brief is better supported.",
            "rubric_scores": [
                {
                    "criterion": "Wall-clock time measured in seconds",
                    "brief_a_score": 8,
                    "brief_b_score": 4,
                    "rationale": "Measured against verified claims.",
                }
            ],
            "conditional_thresholds": [],
            "rejected_claims": rejected_claims or [],
            "open_gaps": [],
            "confidence": 0.8,
        }
    )


def make_verdict(
    *,
    outcome: VerdictOutcome = VerdictOutcome.PRO,
    thresholds: list[str] | None = None,
) -> JudgeVerdict:
    return JudgeVerdict(
        outcome=outcome,
        verified_primary_source_count=2,
        winning_side_summary="Pro side has stronger primary evidence.",
        rubric_scores=[
            RubricScore(
                criterion="Latency",
                pro_score=8,
                con_score=4,
                rationale="Measured latency.",
            )
        ],
        conditional_thresholds=thresholds or [],
        rejected_claims=[],
        open_gaps=[],
        confidence=0.8,
    )


# ---------------------------------------------------------------------------
# rebuttal hardening
# ---------------------------------------------------------------------------


async def test_cross_exam_sets_reasoning_effort_for_super_vl_only(
    monkeypatch,
) -> None:
    captured: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any):
        captured.append(kwargs)
        model = kwargs["model"]
        side = "PRO" if model == ADVOCATE_MODEL_ID else "CON"
        target = ["con-c1"] if side == "PRO" else ["pro-c1"]
        return structured_response(critique_json(side, target), 20, 10)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())
    result = await run_cross_examination(
        make_frame(),
        make_brief(
            side="PRO",
            model_used=ADVOCATE_MODEL_ID,
            url=PRO_URL,
            excerpt=PRO_TEXT,
        ),
        make_brief(
            side="CON",
            model_used=SKEPTIC_MODEL_ID,
            url=CON_URL,
            excerpt=CON_TEXT,
            tier=SourceTier.TIER_2_INDEPENDENT,
        ),
        client,
    )

    assert result.pro_critique is not None
    assert result.con_critique is not None
    by_model = {call["model"]: call for call in captured}
    super_vl = by_model[SKEPTIC_MODEL_ID]
    assert super_vl["max_tokens"] == 512
    assert super_vl["extra_body"]["reasoning_effort"] == "none"
    lightning = by_model[ADVOCATE_MODEL_ID]
    assert lightning["max_tokens"] == 512
    assert "reasoning_effort" not in lightning.get("extra_body", {})


# ---------------------------------------------------------------------------
# judge claim-id blinding
# ---------------------------------------------------------------------------


async def test_judge_blinds_raw_claim_ids_and_unblinds_rejected_claims(
    monkeypatch,
) -> None:
    prompts: list[str] = []

    async def fake_acompletion(**kwargs: Any):
        system = kwargs["messages"][0]["content"]
        user = kwargs["messages"][1]["content"]
        prompts.append(system + "\n" + user)
        return structured_response(
            blinded_verdict_json(
                rejected_claims=["A1", "B1", "Unknown claim"]
            ),
            30,
            15,
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())
    frame = make_frame()
    pro_brief = make_brief(
        side="PRO",
        model_used=ADVOCATE_MODEL_ID,
        url=PRO_URL,
        excerpt=PRO_TEXT,
        claim_id="pro-c1",
    )
    con_brief = make_brief(
        side="CON",
        model_used=SKEPTIC_MODEL_ID,
        url=CON_URL,
        excerpt=CON_TEXT,
        claim_id="con-c2",
        tier=SourceTier.TIER_2_INDEPENDENT,
    )
    rebuttals = CrossExamResult(
        pro_critique=CrossExamCritique(
            reviewer_side="PRO",
            target_claim_ids=["con-c2"],
            methodology_flaws=["Small benchmark sample."],
            source_quality_notes=[],
            summary="Critique targeting the CON claim.",
        ),
        con_critique=CrossExamCritique(
            reviewer_side="CON",
            target_claim_ids=["pro-c1"],
            methodology_flaws=["Outdated version."],
            source_quality_notes=[],
            summary="Critique targeting the PRO claim.",
        ),
        errors={},
        total_usage=LLMUsage(model="m"),
    )

    seen: set[str] = set()
    for seed in range(50):
        result = await judge_debate(
            frame,
            pro_brief,
            con_brief,
            client,
            verified_primary_source_count=1,
            rebuttals=rebuttals,
            rng=random.Random(seed),
        )
        side_a = result.blinding_map["A"]
        seen.add(side_a)
        prompt = prompts[-1]
        assert "pro-c1" not in prompt
        assert "con-c2" not in prompt
        payload_text = prompt.split("Blinded evidence payload:\n", 1)[1].split(
            "\n\nDeterministic verified_primary_source_count:", 1
        )[0]
        payload = json.loads(payload_text)
        assert [c["claim_id"] for c in payload["brief_a"]["claims"]] == ["A1"]
        assert [c["claim_id"] for c in payload["brief_b"]["claims"]] == ["B1"]
        assert payload["critique_of_brief_a"]["target_claim_ids"] == ["A1"]
        assert payload["critique_of_brief_b"]["target_claim_ids"] == ["B1"]
        if side_a == "PRO":
            assert payload["critique_of_brief_a"]["summary"] == (
                "Critique targeting the PRO claim."
            )
            assert payload["critique_of_brief_b"]["summary"] == (
                "Critique targeting the CON claim."
            )
            assert result.verdict.rejected_claims == [
                "pro-c1",
                "con-c2",
                "Unknown claim",
            ]
        else:
            assert payload["critique_of_brief_a"]["summary"] == (
                "Critique targeting the CON claim."
            )
            assert payload["critique_of_brief_b"]["summary"] == (
                "Critique targeting the PRO claim."
            )
            assert result.verdict.rejected_claims == [
                "con-c2",
                "pro-c1",
                "Unknown claim",
            ]
        if seen == {"PRO", "CON"}:
            break
    assert seen == {"PRO", "CON"}


# ---------------------------------------------------------------------------
# cost estimation
# ---------------------------------------------------------------------------


def test_cost_estimation_and_stage_summary() -> None:
    nim = estimate_usage_cost(
        LLMUsage(
            model=SKEPTIC_MODEL_ID,
            prompt_tokens=1000,
            completion_tokens=500,
        )
    )
    assert nim.pricing_known is True
    assert nim.total_cost_usd == 0.0

    deepseek = estimate_usage_cost(
        LLMUsage(
            model=DEEPSEEK_MODEL,
            prompt_tokens=1_000_000,
            completion_tokens=1_000_000,
        )
    )
    assert deepseek.pricing_known is True
    assert deepseek.input_cost_usd == pytest.approx(0.034)
    assert deepseek.output_cost_usd == pytest.approx(0.46)
    assert deepseek.total_cost_usd == pytest.approx(0.494)

    unknown = estimate_usage_cost(
        LLMUsage(
            model="mystery/model",
            prompt_tokens=1000,
            completion_tokens=1000,
        )
    )
    assert unknown.pricing_known is False
    assert unknown.total_cost_usd == 0.0

    nim_prefix = estimate_usage_cost(
        LLMUsage(
            model="nvidia_nim/nvidia/other-model",
            prompt_tokens=1000,
            completion_tokens=1000,
        )
    )
    assert nim_prefix.pricing_known is True
    assert nim_prefix.total_cost_usd == 0.0

    summary = summarize_stage_costs(
        [
            {
                "model_used": DEEPSEEK_MODEL,
                "prompt_tokens": 1000,
                "completion_tokens": 1000,
                "latency_ms": 10.5,
            },
            {
                "model_used": SKEPTIC_MODEL_ID,
                "prompt_tokens": 500,
                "completion_tokens": 250,
                "latency_ms": 4.0,
            },
        ]
    )
    assert summary["prompt_tokens"] == 1500
    assert summary["completion_tokens"] == 1250
    assert summary["total_tokens"] == 2750
    assert summary["latency_ms"] == pytest.approx(14.5)
    assert summary["total_cost_usd"] == pytest.approx(0.000494)
    assert summary["pricing_known"] is True

    # Aggregate gate/fast summary rows must not double-count or poison pricing_known.
    deduped = summarize_stage_costs(
        [
            {
                "stage_name": "framer",
                "model_used": DEEPSEEK_MODEL,
                "prompt_tokens": 1000,
                "completion_tokens": 1000,
                "latency_ms": 10.0,
            },
            {
                "stage_name": "agent_advocate",
                "model_used": ADVOCATE_MODEL_ID,
                "prompt_tokens": 5000,
                "completion_tokens": 500,
                "latency_ms": 20.0,
            },
            {
                "stage_name": "evidence_gate",
                "model_used": None,
                "prompt_tokens": 6000,
                "completion_tokens": 1500,
                "latency_ms": 30.0,
            },
        ]
    )
    assert deduped["prompt_tokens"] == 6000
    assert deduped["completion_tokens"] == 1500
    assert deduped["latency_ms"] == pytest.approx(30.0)
    assert deduped["total_cost_usd"] == pytest.approx(0.000494)
    assert deduped["pricing_known"] is True

    with pytest.raises(ValidationError):
        ModelPricing(
            input_per_1m_usd=1.0,
            output_per_1m_usd=2.0,
            extra="nope",  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        CostEstimate(
            model="m",
            prompt_tokens=1,
            completion_tokens=1,
            input_cost_usd=0.0,
            output_cost_usd=0.0,
            total_cost_usd=0.0,
            pricing_known=True,
            extra="nope",  # type: ignore[call-arg]
        )


# ---------------------------------------------------------------------------
# single-agent baseline
# ---------------------------------------------------------------------------


async def test_baseline_happy_path_gates_and_persists(monkeypatch, tmp_path) -> None:
    captured: list[dict[str, Any]] = []
    tool_state = {"calls": 0}

    async def fake_acompletion(**kwargs: Any):
        captured.append(kwargs)
        if "tools" in kwargs:
            tool_state["calls"] += 1
            if tool_state["calls"] == 1:
                return make_tool_turn(
                    tool_calls=[
                        (
                            "call_1",
                            "fetch_page",
                            json.dumps({"url": PRO_URL}),
                        )
                    ]
                )
            return make_tool_turn(
                tool_calls=None, content="Done.", finish_reason="stop"
            )
        return structured_response(
            baseline_report_json(
                [
                    claim_dict("b1", PRO_URL, PRO_TEXT),
                    claim_dict(
                        "b2",
                        PRO_URL,
                        "This fabricated quote does not appear in the page.",
                    ),
                    claim_dict(
                        "b3",
                        "https://docs.python.org/never-fetched",
                        "Another sufficiently long fabricated quote.",
                    ),
                ]
            ),
            30,
            15,
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client, toolkit = make_client_and_toolkit(monkeypatch)
    store = EvidenceStore(tmp_path / "base.db")
    store.init_db()

    result = await run_baseline_research(
        "  Does parallelism help?  ", client, toolkit, storage=store
    )

    assert result.query == "Does parallelism help?"
    assert [claim.claim_id for claim in result.verified_claims] == ["b1"]
    assert result.verified_claims[0].quote_verified is True
    assert result.report.claims == result.verified_claims
    dropped = {
        item["claim_id"]: item["reason"] for item in result.dropped_claims
    }
    assert dropped == {
        "b2": "excerpt_not_found",
        "b3": "page_not_fetched",
    }
    assert result.verified_primary_source_count == 1
    assert len(result.tool_traces) == 1
    assert result.tool_traces[0].ok is True
    assert result.total_usage.prompt_tokens == 50
    assert result.total_usage.completion_tokens == 25
    assert result.estimated_cost_usd == 0.0
    assert result.latency_ms == result.total_usage.latency_ms

    structured_calls = [call for call in captured if "tools" not in call]
    assert len(structured_calls) == 1
    assert structured_calls[0]["extra_body"] == {"reasoning_effort": "none"}

    stages = store.get_run_stages(result.run_id)
    assert [stage["stage_name"] for stage in stages] == ["baseline_report"]
    assert stages[0]["payload"]["stance"] == "NEUTRAL"
    assert stages[0]["payload"]["query"] == "Does parallelism help?"
    with sqlite3.connect(store.db_path) as conn:
        row = conn.execute(
            "SELECT query, mode, status FROM runs WHERE run_id = ?",
            (result.run_id,),
        ).fetchone()
    assert row == ("Does parallelism help?", "BASELINE", "completed")


async def test_baseline_enforces_step_cap(monkeypatch) -> None:
    state = {"tool_calls": 0}

    async def fake_acompletion(**kwargs: Any):
        if "tools" in kwargs:
            state["tool_calls"] += 1
            return make_tool_turn(
                tool_calls=[
                    (
                        f"call_{state['tool_calls']}",
                        "fetch_page",
                        json.dumps({"url": PRO_URL}),
                    )
                ]
            )
        return structured_response(baseline_report_json([]), 10, 5)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client, toolkit = make_client_and_toolkit(monkeypatch)
    result = await run_baseline_research(
        "Does parallelism help?", client, toolkit, role="advocate", max_steps=1
    )
    assert state["tool_calls"] == 1
    assert result.verified_claims == []
    assert result.dropped_claims == []


async def test_baseline_propagates_cancelled_error(monkeypatch, tmp_path) -> None:
    async def fake_acompletion(**kwargs: Any):
        if "tools" in kwargs:
            raise asyncio.CancelledError()
        raise AssertionError("No synthesis call is allowed after cancellation")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client, toolkit = make_client_and_toolkit(monkeypatch)
    store = EvidenceStore(tmp_path / "cancel.db")
    store.init_db()

    with pytest.raises(asyncio.CancelledError):
        await run_baseline_research(
            "Does parallelism help?", client, toolkit, storage=store
        )
    with sqlite3.connect(store.db_path) as conn:
        row = conn.execute("SELECT status FROM runs").fetchone()
    assert row is not None
    assert row[0] == "pending"


async def test_baseline_failure_marks_run_failed(monkeypatch, tmp_path) -> None:
    async def fake_acompletion(**kwargs: Any):
        if "tools" in kwargs:
            raise RuntimeError("baseline boom")
        raise AssertionError("No synthesis call is allowed after failure")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client, toolkit = make_client_and_toolkit(monkeypatch)
    store = EvidenceStore(tmp_path / "fail.db")
    store.init_db()

    with pytest.raises(RuntimeError, match="baseline boom"):
        await run_baseline_research(
            "Does parallelism help?", client, toolkit, storage=store
        )
    with sqlite3.connect(store.db_path) as conn:
        row = conn.execute("SELECT status FROM runs").fetchone()
    assert row is not None
    assert row[0] == "failed"


# ---------------------------------------------------------------------------
# Markdown export and API endpoint
# ---------------------------------------------------------------------------


def gated_brief_payload(
    *,
    side: str,
    model_used: str,
    claims: list[EvidenceClaim],
    dropped_claims: list[dict[str, Any]] | None = None,
    limitations: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "side": side,
        "model_used": model_used,
        "verified_claims": [
            claim.model_dump(mode="json") for claim in claims
        ],
        "dropped_claims": dropped_claims or [],
        "strongest_point": "Strongest point.",
        "acknowledged_limitations": limitations or [],
    }


def test_render_markdown_debate_conditional_and_pro() -> None:
    pro_claim = make_claim(
        claim_id="pro-c1", source_url=PRO_URL, excerpt=PRO_TEXT
    )
    con_claim = make_claim(
        claim_id="con-c1",
        source_url=CON_URL,
        excerpt=CON_TEXT,
        tier=SourceTier.TIER_2_INDEPENDENT,
    )
    gate_payload = {
        "pro_brief": gated_brief_payload(
            side="PRO",
            model_used=ADVOCATE_MODEL_ID,
            claims=[pro_claim],
        ),
        "con_brief": gated_brief_payload(
            side="CON",
            model_used=SKEPTIC_MODEL_ID,
            claims=[con_claim],
            dropped_claims=[
                {
                    "side": "CON",
                    "claim_id": "con-drop",
                    "source_url": CON_URL,
                    "reason": "excerpt_not_found",
                }
            ],
        ),
        "unique_verified_urls": [PRO_URL, CON_URL],
        "verified_primary_source_count": 1,
        "total_claims_submitted": 3,
        "total_claims_verified": 2,
        "total_claims_dropped": 1,
    }
    for outcome, thresholds in (
        (VerdictOutcome.CONDITIONAL, ["Latency < 100 ms"]),
        (VerdictOutcome.PRO, []),
    ):
        verdict = JudgeVerdict(
            outcome=outcome,
            verified_primary_source_count=1,
            winning_side_summary="PRO has stronger primary evidence.",
            rubric_scores=[
                RubricScore(
                    criterion="Latency",
                    pro_score=8,
                    con_score=4,
                    rationale="Measured latency.",
                )
            ],
            conditional_thresholds=thresholds,
            rejected_claims=["bad-claim"],
            open_gaps=["No long-run benchmark."],
            confidence=0.77,
        )
        stages = [
            {
                "stage_name": "framer",
                "payload": make_frame().model_dump(mode="json"),
                "model_used": FRAMER_MODEL_ID,
                "prompt_tokens": 40,
                "completion_tokens": 20,
                "latency_ms": 10.0,
            },
            {
                "stage_name": "evidence_gate",
                "payload": gate_payload,
                "model_used": ADVOCATE_MODEL_ID,
                "prompt_tokens": 30,
                "completion_tokens": 15,
                "latency_ms": 20.0,
            },
            {
                "stage_name": "judge_verdict",
                "payload": verdict.model_dump(mode="json"),
                "model_used": JUDGE_MODEL_ID,
                "prompt_tokens": 50,
                "completion_tokens": 25,
                "latency_ms": 30.0,
            },
        ]
        markdown = render_run_markdown(
            {
                "run_id": "run-debate",
                "query": "Does parallelism help?",
                "mode": "STANDARD",
                "status": "completed",
            },
            stages,
        )
        assert "# EvidenceLens Research Report" in markdown
        assert "run-debate" in markdown
        assert outcome.value in markdown
        assert "| Criterion | Pro | Con | Rationale |" in markdown
        assert "| Latency | 8 | 4 | Measured latency. |" in markdown
        assert PRO_TEXT in markdown
        assert PRO_URL in markdown
        assert CON_TEXT in markdown
        assert "TIER_1_PRIMARY" in markdown
        assert "bad-claim" in markdown
        assert "No long-run benchmark." in markdown
        assert "Estimated cost (USD)" in markdown
        if thresholds:
            assert "Latency < 100 ms" in markdown
        else:
            assert "None." in markdown


def test_render_markdown_fast_path_and_baseline_and_failed_fallback() -> None:
    claim = make_claim(
        claim_id="pro-c1", source_url=PRO_URL, excerpt=PRO_TEXT
    )
    fast_brief = gated_brief_payload(
        side="PRO",
        model_used=ADVOCATE_MODEL_ID,
        claims=[claim],
        dropped_claims=[
            {
                "side": "PRO",
                "claim_id": "drop-1",
                "source_url": PRO_URL,
                "reason": "page_not_fetched",
            }
        ],
        limitations=["Only one source available."],
    )
    fast_markdown = render_run_markdown(
        {
            "run_id": "run-fast",
            "query": "Factual lookup?",
            "mode": "QUICK",
            "status": "completed",
        },
        [
            {
                "stage_name": "fast_path",
                "payload": {
                    "query": "Factual lookup?",
                    "brief": fast_brief,
                    "total_usage": {
                        "model": ADVOCATE_MODEL_ID,
                        "prompt_tokens": 40,
                        "completion_tokens": 20,
                        "latency_ms": 5.0,
                    },
                },
                "model_used": ADVOCATE_MODEL_ID,
                "prompt_tokens": 40,
                "completion_tokens": 20,
                "latency_ms": 5.0,
            }
        ],
    )
    assert "FAST_PATH" in fast_markdown
    assert "### Pro" in fast_markdown
    assert PRO_TEXT in fast_markdown
    assert "drop-1" in fast_markdown
    assert "page_not_fetched" in fast_markdown
    assert "No rubric scores were recorded for this run." in fast_markdown
    assert "Only one source available." in fast_markdown

    report = BaselineReport(
        query="Does parallelism help?",
        model_used=SKEPTIC_MODEL_ID,
        stance="NEUTRAL",
        executive_summary="Balanced summary.",
        claims=[claim],
        acknowledged_limitations=["Single source."],
    )
    baseline_markdown = render_run_markdown(
        {
            "run_id": "run-base",
            "query": "Does parallelism help?",
            "mode": "BASELINE",
            "status": "completed",
        },
        [
            {
                "stage_name": "baseline_report",
                "payload": report.model_dump(mode="json"),
                "model_used": SKEPTIC_MODEL_ID,
                "prompt_tokens": 40,
                "completion_tokens": 20,
                "latency_ms": 10.0,
            }
        ],
    )
    assert "BASELINE" in baseline_markdown
    assert "NEUTRAL" in baseline_markdown
    assert "Balanced summary." in baseline_markdown
    assert "### Baseline (Neutral)" in baseline_markdown
    assert PRO_TEXT in baseline_markdown
    assert "Single source." in baseline_markdown

    failed_markdown = render_run_markdown(
        {
            "run_id": "run-fail",
            "query": "Does parallelism help?",
            "mode": "STANDARD",
            "status": "failed",
        },
        [],
    )
    assert "run-fail" in failed_markdown
    assert "Run Incomplete" in failed_markdown
    assert "INCOMPLETE" in failed_markdown
    assert "FAST_PATH" not in failed_markdown
    assert "Fast path completed" not in failed_markdown
    assert "failed" in failed_markdown
    assert "No stage outputs were recorded" in failed_markdown


async def test_api_run_export_returns_markdown_and_404(
    monkeypatch, tmp_path
) -> None:
    settings = make_settings(db_path=str(tmp_path / "api-export.db"))
    client, toolkit = make_client_and_toolkit(monkeypatch, settings=settings)
    storage = EvidenceStore(settings.db_path)
    storage.init_db()
    run_id = "run-export"
    storage.create_run(run_id, "Does parallelism help?", ResearchMode.STANDARD)
    pro_claim = make_claim(
        claim_id="pro-c1", source_url=PRO_URL, excerpt=PRO_TEXT
    )
    con_claim = make_claim(
        claim_id="con-c1",
        source_url=CON_URL,
        excerpt=CON_TEXT,
        tier=SourceTier.TIER_2_INDEPENDENT,
    )
    storage.save_stage_output(
        run_id,
        "framer",
        make_frame(),
        model_used=FRAMER_MODEL_ID,
        prompt_tokens=40,
        completion_tokens=20,
        latency_ms=10.0,
    )
    gate = EvidenceGateResult(
        pro_brief=GatedBrief(
            side="PRO",
            model_used=ADVOCATE_MODEL_ID,
            verified_claims=[pro_claim],
            dropped_claims=[],
            strongest_point="Strongest point.",
            acknowledged_limitations=[],
        ),
        con_brief=GatedBrief(
            side="CON",
            model_used=SKEPTIC_MODEL_ID,
            verified_claims=[con_claim],
            dropped_claims=[],
            strongest_point="Strongest point.",
            acknowledged_limitations=[],
        ),
        unique_verified_urls=[PRO_URL, CON_URL],
        verified_primary_source_count=1,
        total_claims_submitted=2,
        total_claims_verified=2,
        total_claims_dropped=0,
    )
    storage.save_stage_output(
        run_id,
        "evidence_gate",
        gate,
        prompt_tokens=30,
        completion_tokens=15,
        latency_ms=20.0,
    )
    verdict = make_verdict()
    storage.save_stage_output(
        run_id,
        "judge_verdict",
        verdict,
        model_used=JUDGE_MODEL_ID,
        prompt_tokens=50,
        completion_tokens=25,
        latency_ms=30.0,
    )
    storage.update_run_status(run_id, "completed")

    app = create_app(
        settings, client=client, toolkit=toolkit, storage=storage
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as http:
        response = await http.get(f"/api/runs/{run_id}/export")
        missing = await http.get("/api/runs/no-such-run/export")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    assert response.headers["content-disposition"] == (
        f'attachment; filename="evidencelens-{run_id}.md"'
    )
    assert "Does parallelism help?" in response.text
    assert "PRO" in response.text
    assert PRO_TEXT in response.text
    assert "Pricing note:" not in response.text
    assert "Total tokens:** 135 (90 prompt + 45 completion)" in response.text
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "NOT_FOUND"


# ---------------------------------------------------------------------------
# evaluation harness
# ---------------------------------------------------------------------------


def baseline_stub(
    *,
    verified: int = 2,
    dropped: int = 1,
    primary: int = 1,
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
    latency_ms: float = 123.0,
    cost: float = 0.0,
) -> SimpleNamespace:
    return SimpleNamespace(
        verified_claims=[object() for _ in range(verified)],
        dropped_claims=[{} for _ in range(dropped)],
        verified_primary_source_count=primary,
        total_usage=LLMUsage(
            model=SKEPTIC_MODEL_ID,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        ),
        estimated_cost_usd=cost,
        latency_ms=latency_ms,
    )


def pipeline_stub(
    *,
    submitted: int = 3,
    verified: int = 2,
    dropped: int = 1,
    primary: int = 2,
    prompt_tokens: int = 1000,
    completion_tokens: int = 1000,
    latency_ms: float = 200.0,
    model: str = DEEPSEEK_MODEL,
    debatable: bool = True,
    outcome: str = "PRO",
    confidence: float = 0.9,
) -> SimpleNamespace:
    return SimpleNamespace(
        frame=SimpleNamespace(is_debatable=debatable),
        gate_result=SimpleNamespace(
            total_claims_submitted=submitted,
            total_claims_verified=verified,
            total_claims_dropped=dropped,
            verified_primary_source_count=primary,
        ),
        fast_result=None,
        judge_result=SimpleNamespace(
            verdict=SimpleNamespace(
                outcome=outcome,
                confidence=confidence,
            )
        ),
        total_usage=LLMUsage(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        ),
    )


def test_default_eval_cases_are_ten_with_control() -> None:
    assert len(DEFAULT_EVAL_CASES) == 10
    assert sum(1 for case in DEFAULT_EVAL_CASES if case.expected_debatable) == 9
    assert len({case.case_id for case in DEFAULT_EVAL_CASES}) == 10
    assert all(isinstance(case, EvalCase) for case in DEFAULT_EVAL_CASES)
    assert all(case.query.strip() and case.category.strip() for case in DEFAULT_EVAL_CASES)
    with pytest.raises(ValidationError):
        EvalCase(
            case_id="x",
            query="q",
            category="c",
            expected_debatable=True,
            extra="nope",  # type: ignore[call-arg]
        )


async def test_run_eval_suite_metrics_isolation_and_markdown(
    monkeypatch,
) -> None:
    cases = [
        EvalCase(
            case_id=f"c{index}",
            query=f"Question {index}?",
            category="test",
            expected_debatable=True,
        )
        for index in range(1, 4)
    ]

    async def fake_baseline(
        query: str,
        client: Any,
        toolkit: Any,
        *,
        role: str = "skeptic",
        max_steps: int | None = None,
        storage: Any = None,
    ) -> Any:
        if query == "Question 2?":
            raise RuntimeError("baseline boom")
        return baseline_stub()

    async def fake_pipeline(
        query: str,
        *,
        mode: ResearchMode,
        client: Any,
        toolkit: Any,
        storage: Any = None,
        **kwargs: Any,
    ) -> Any:
        if query == "Question 3?":
            raise RuntimeError("debate boom")
        return pipeline_stub()

    monkeypatch.setattr(
        eval_runner_module, "run_baseline_research", fake_baseline
    )
    monkeypatch.setattr(
        eval_runner_module, "run_full_research_pipeline", fake_pipeline
    )
    settings = make_settings()
    client = HybridLLMClient(settings)
    toolkit = WebToolkit(
        settings,
        http_client=FakeHTTPClient(),  # type: ignore[arg-type]
        resolver=lambda host: FAKE_PUBLIC_IP,
    )

    report = await run_eval_suite(cases, client, toolkit)

    assert len(report.comparisons) == 3
    first, second, third = report.comparisons
    assert first.baseline.quote_verification_rate == pytest.approx(2 / 3)
    assert first.baseline.unsupported_claim_rate == pytest.approx(1 / 3)
    assert first.baseline.verified_primary_source_count == 1
    assert first.debate.quote_verification_rate == pytest.approx(2 / 3)
    assert first.debate.unsupported_claim_rate == pytest.approx(1 / 3)
    assert first.debate.estimated_cost_usd == pytest.approx(0.000494)
    assert first.detected_debatable is True
    assert first.verdict_outcome == "PRO"
    assert first.verdict_confidence == pytest.approx(0.9)

    assert second.baseline.error is not None
    assert "baseline boom" in second.baseline.error
    assert second.debate.error is None
    assert third.debate.error is not None
    assert "debate boom" in third.debate.error
    assert third.baseline.error is None

    assert report.baseline_summary.cases_total == 3
    assert report.baseline_summary.cases_succeeded == 2
    assert report.debate_summary.cases_total == 3
    assert report.debate_summary.cases_succeeded == 2
    assert report.baseline_summary.avg_quote_verification_rate == pytest.approx(
        2 / 3
    )
    assert report.baseline_summary.avg_primary_sources == pytest.approx(1.0)
    assert report.baseline_summary.avg_latency_ms == pytest.approx(123.0)
    assert report.debate_summary.avg_primary_sources == pytest.approx(2.0)
    assert report.debate_summary.total_estimated_cost_usd == pytest.approx(
        0.000494 * 2
    )

    markdown = render_eval_markdown(report)
    assert "# EvidenceLens Evaluation Report" in markdown
    assert "Aggregate Comparison" in markdown
    assert "Per-Case Results" in markdown
    assert "Question 1?" in markdown
    assert "c1" in markdown
    assert "c2" in markdown
    assert "c3" in markdown
    assert "baseline boom" in markdown
    assert "debate boom" in markdown
    assert "PRO" in markdown


async def test_eval_suite_uses_per_stage_costs_when_storage_provided(
    monkeypatch, tmp_path
) -> None:
    store = EvidenceStore(tmp_path / "eval-cost.db")
    store.init_db()
    run_id = "eval-debate-run"
    store.create_run(run_id, "Q?", ResearchMode.STANDARD)
    store.save_stage_output(
        run_id,
        "framer",
        make_frame(),
        model_used=DEEPSEEK_MODEL,
        prompt_tokens=1_000_000,
        completion_tokens=0,
        latency_ms=10.0,
    )
    store.save_stage_output(
        run_id,
        "agent_advocate",
        make_brief(
            side="PRO",
            model_used=ADVOCATE_MODEL_ID,
            url=PRO_URL,
            excerpt=PRO_TEXT,
        ),
        model_used=ADVOCATE_MODEL_ID,
        prompt_tokens=10_000_000,
        completion_tokens=0,
        latency_ms=20.0,
    )
    store.save_stage_output(
        run_id,
        "evidence_gate",
        EvidenceGateResult(
            pro_brief=GatedBrief(
                side="PRO",
                model_used=ADVOCATE_MODEL_ID,
                verified_claims=[],
                dropped_claims=[],
                strongest_point="",
                acknowledged_limitations=[],
            ),
            con_brief=GatedBrief(
                side="CON",
                model_used=SKEPTIC_MODEL_ID,
                verified_claims=[],
                dropped_claims=[],
                strongest_point="",
                acknowledged_limitations=[],
            ),
            unique_verified_urls=[],
            verified_primary_source_count=0,
            total_claims_submitted=0,
            total_claims_verified=0,
            total_claims_dropped=0,
        ),
        prompt_tokens=11_000_000,
        completion_tokens=0,
        latency_ms=30.0,
    )

    async def fake_baseline(query, client, toolkit, **kwargs):
        return baseline_stub(cost=0.0)

    async def fake_pipeline(query, *, mode, client, toolkit, storage=None, **kwargs):
        stub = pipeline_stub(
            prompt_tokens=11_000_000,
            completion_tokens=0,
            model=DEEPSEEK_MODEL,
        )
        stub.run_id = run_id
        return stub

    monkeypatch.setattr(eval_runner_module, "run_baseline_research", fake_baseline)
    monkeypatch.setattr(eval_runner_module, "run_full_research_pipeline", fake_pipeline)
    client, toolkit = make_client_and_toolkit(monkeypatch)
    report = await run_eval_suite(
        [
            EvalCase(
                case_id="c1",
                query="Q?",
                category="test",
                expected_debatable=True,
            )
        ],
        client,
        toolkit,
        storage=store,
    )
    # Only the 1M DeepSeek framer tokens are billed ($0.034), not the 10M free NIM tokens.
    assert report.comparisons[0].debate.estimated_cost_usd == pytest.approx(0.034)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_run_with_export_and_export_commands(tmp_path) -> None:
    settings = make_settings(db_path=str(tmp_path / "cli.db"))
    client = HybridLLMClient(settings)
    toolkit = WebToolkit(
        settings,
        http_client=FakeHTTPClient(),  # type: ignore[arg-type]
        resolver=lambda host: FAKE_PUBLIC_IP,
    )
    storage = EvidenceStore(settings.db_path)
    storage.init_db()
    verdict = JudgeVerdict(
        outcome=VerdictOutcome.PRO,
        verified_primary_source_count=3,
        winning_side_summary="Pro wins.",
        rubric_scores=[
            RubricScore(
                criterion="Latency",
                pro_score=8,
                con_score=4,
                rationale="Faster.",
            )
        ],
        conditional_thresholds=[],
        rejected_claims=[],
        open_gaps=[],
        confidence=0.8,
    )

    async def fake_pipeline(
        query: str,
        *,
        mode: ResearchMode,
        client: Any,
        toolkit: Any,
        storage: Any,
        on_event: Any = None,
        **kwargs: Any,
    ) -> Any:
        run_id = "cli-run-1"
        storage.create_run(run_id, query.strip(), mode)
        if on_event is not None:
            on_event(
                {
                    "type": "run_started",
                    "run_id": run_id,
                    "mode": getattr(mode, "value", str(mode)),
                }
            )
            on_event(
                {
                    "type": "evidence_gated",
                    "run_id": run_id,
                    "total_claims_verified": 2,
                    "total_claims_dropped": 1,
                }
            )
            on_event(
                {
                    "type": "verdict_ready",
                    "run_id": run_id,
                    "verdict": {"outcome": "PRO"},
                }
            )
            on_event(
                {
                    "type": "run_completed",
                    "run_id": run_id,
                    "status": "completed",
                }
            )
        storage.save_stage_output(
            run_id,
            "judge_verdict",
            verdict,
            model_used=JUDGE_MODEL_ID,
            prompt_tokens=50,
            completion_tokens=25,
            latency_ms=10.0,
        )
        storage.update_run_status(run_id, "completed")
        return SimpleNamespace(
            run_id=run_id,
            status="completed",
            judge_result=SimpleNamespace(verdict=verdict),
            fast_result=None,
        )

    export_path = tmp_path / "reports" / "report.md"
    out = io.StringIO()
    err = io.StringIO()
    code = cli_module.main(
        [
            "run",
            "Does parallelism help?",
            "--mode",
            "standard",
            "--db",
            settings.db_path,
            "--export",
            str(export_path),
        ],
        client=client,
        toolkit=toolkit,
        storage=storage,
        pipeline_runner=fake_pipeline,
        output_stream=out,
        error_stream=err,
    )
    assert code == 0, err.getvalue()
    assert "[run_started]" in out.getvalue()
    assert "[evidence_gate] verified=2 dropped=1" in out.getvalue()
    assert "Verdict: PRO" in out.getvalue()
    assert "Markdown exported to" in out.getvalue()
    assert export_path.exists()
    exported = export_path.read_text(encoding="utf-8")
    assert "Does parallelism help?" in exported
    assert "PRO" in exported
    assert "Pro wins." in exported

    stdout_export = io.StringIO()
    stdout_err = io.StringIO()
    stdout_code = cli_module.main(
        ["export", "cli-run-1", "--db", settings.db_path],
        output_stream=stdout_export,
        error_stream=stdout_err,
    )
    assert stdout_code == 0, stdout_err.getvalue()
    assert "# EvidenceLens Research Report" in stdout_export.getvalue()
    assert "Pro wins." in stdout_export.getvalue()

    out_file = tmp_path / "out.md"
    out = io.StringIO()
    err = io.StringIO()
    code = cli_module.main(
        [
            "export",
            "cli-run-1",
            "--db",
            settings.db_path,
            "--out",
            str(out_file),
        ],
        output_stream=out,
        error_stream=err,
    )
    assert code == 0, err.getvalue()
    assert out_file.exists()
    assert "Pro wins." in out_file.read_text(encoding="utf-8")

    missing_out = io.StringIO()
    missing_err = io.StringIO()
    missing_code = cli_module.main(
        ["export", "missing-run", "--db", settings.db_path],
        output_stream=missing_out,
        error_stream=missing_err,
    )
    assert missing_code != 0
    assert "not found" in missing_err.getvalue().lower()


def test_cli_eval_writes_reports(tmp_path) -> None:
    settings = make_settings(db_path=str(tmp_path / "cli-eval.db"))
    client = HybridLLMClient(settings)
    toolkit = WebToolkit(
        settings,
        http_client=FakeHTTPClient(),  # type: ignore[arg-type]
        resolver=lambda host: FAKE_PUBLIC_IP,
    )
    storage = EvidenceStore(settings.db_path)
    storage.init_db()
    metrics = SystemMetrics(
        submitted_claims=1,
        verified_claims=1,
        dropped_claims=0,
        quote_verification_rate=1.0,
        unsupported_claim_rate=0.0,
        verified_primary_source_count=1,
        latency_ms=10.0,
        prompt_tokens=5,
        completion_tokens=5,
        estimated_cost_usd=0.0,
    )
    aggregate = EvalAggregate(
        cases_total=1,
        cases_succeeded=1,
        avg_quote_verification_rate=1.0,
        avg_unsupported_claim_rate=0.0,
        avg_primary_sources=1.0,
        avg_latency_ms=10.0,
        total_estimated_cost_usd=0.0,
    )
    comparison = CaseComparison(
        case_id="c1",
        query="Question?",
        expected_debatable=True,
        baseline=metrics,
        debate=metrics,
        detected_debatable=True,
        verdict_outcome="PRO",
        verdict_confidence=0.9,
    )
    report = EvalSuiteReport(
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        baseline_summary=aggregate,
        debate_summary=aggregate,
        comparisons=[comparison],
    )
    seen_cases: list[EvalCase] = []

    async def fake_eval_runner(
        cases: list[EvalCase],
        client: Any,
        toolkit: Any,
        *,
        storage: Any = None,
        debate_mode: Any = None,
        **kwargs: Any,
    ) -> EvalSuiteReport:
        seen_cases.extend(cases)
        return report

    out_dir = tmp_path / "evals"
    out = io.StringIO()
    err = io.StringIO()
    code = cli_module.main(
        [
            "eval",
            "--limit",
            "1",
            "--mode",
            "standard",
            "--db",
            settings.db_path,
            "--out-dir",
            str(out_dir),
        ],
        client=client,
        toolkit=toolkit,
        storage=storage,
        eval_runner=fake_eval_runner,
        output_stream=out,
        error_stream=err,
    )
    assert code == 0, err.getvalue()
    assert len(seen_cases) == 1
    assert seen_cases[0].case_id == DEFAULT_EVAL_CASES[0].case_id
    json_path = out_dir / "eval_report.json"
    md_path = out_dir / "eval_report.md"
    assert json_path.exists()
    assert md_path.exists()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["comparisons"][0]["case_id"] == "c1"
    assert data["baseline_summary"]["cases_total"] == 1
    markdown = md_path.read_text(encoding="utf-8")
    assert "# EvidenceLens Evaluation Report" in markdown
    assert "c1" in markdown
    assert "Question?" in markdown


# ---------------------------------------------------------------------------
# Phase 5 hardening: partial Debate errors, agent prompts, model override
# ---------------------------------------------------------------------------


async def test_eval_suite_surfaces_partial_debate_errors_in_metrics_and_markdown(
    monkeypatch,
) -> None:
    case = EvalCase(
        case_id="c1",
        query="Question?",
        category="test",
        expected_debatable=True,
    )

    async def fake_baseline(query, client, toolkit, **kwargs):
        return baseline_stub()

    async def fake_pipeline(
        query, *, mode, client, toolkit, storage=None, **kwargs
    ):
        stub = pipeline_stub()
        stub.pro_error = "RuntimeError: pro timed out"
        stub.con_error = "RuntimeError: con output invalid"
        stub.cross_exam = CrossExamResult(
            pro_critique=None,
            con_critique=None,
            errors={
                "PRO": "RuntimeError: cross pro failed",
                "CON": "RuntimeError: cross con failed",
            },
            total_usage=LLMUsage(model="cross-exam"),
        )
        return stub

    monkeypatch.setattr(
        eval_runner_module, "run_baseline_research", fake_baseline
    )
    monkeypatch.setattr(
        eval_runner_module, "run_full_research_pipeline", fake_pipeline
    )
    client, toolkit = make_client_and_toolkit(monkeypatch)

    report = await run_eval_suite([case], client, toolkit)

    debate = report.comparisons[0].debate
    assert debate.error is not None
    assert "pro_error: RuntimeError: pro timed out" in debate.error
    assert "con_error: RuntimeError: con output invalid" in debate.error
    assert "cross_exam_pro_error: RuntimeError: cross pro failed" in debate.error
    assert "cross_exam_con_error: RuntimeError: cross con failed" in debate.error
    # Metrics and verdict stay intact when only partial errors occur.
    assert debate.submitted_claims == 3
    assert debate.verified_claims == 2
    assert report.comparisons[0].verdict_outcome == "PRO"
    assert report.baseline_summary.cases_succeeded == 1
    assert report.debate_summary.cases_succeeded == 0

    markdown = render_eval_markdown(report)
    assert "debate: pro_error: RuntimeError: pro timed out" in markdown
    assert "con_error: RuntimeError: con output invalid" in markdown
    assert "cross_exam_pro_error: RuntimeError: cross pro failed" in markdown
    assert "| Avg unsupported claim rate | 0.33 | n/a |" in markdown
    assert "| Avg latency (ms) | 123.0 | n/a |" in markdown


def test_agent_prompts_require_primary_sources_and_raw_bounded_excerpts() -> None:
    from evidencelens.agent import _finalization_prompts, _initial_messages
    from evidencelens.tools.web import FetchedPage

    frame = make_frame()
    fetched = {
        PRO_URL: FetchedPage(
            url=PRO_URL,
            final_url=PRO_URL,
            title="Pro guide",
            text=PRO_TEXT,
            published_at="2025-01-01",
            retrieved_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            char_count=len(PRO_TEXT),
            truncated=False,
        )
    }
    for role, side, thesis, model in (
        ("advocate", "PRO", frame.pro_thesis, ADVOCATE_MODEL_ID),
        ("skeptic", "CON", frame.con_thesis, SKEPTIC_MODEL_ID),
    ):
        messages = _initial_messages(role, frame, side, thesis)
        tool_prompt = "\n".join(str(message["content"]) for message in messages)
        assert "Tier-1 primary technical sources" in tool_prompt
        assert "before blogs" in tool_prompt
        assert "official documentation" in tool_prompt
        assert "PEPs/RFCs" in tool_prompt
        assert "GitHub repositories and issues" in tool_prompt
        assert "raw benchmark data" in tool_prompt
        assert "30-200 character substring" in tool_prompt
        assert "Do not paraphrase" in tool_prompt
        assert "ellipses" in tool_prompt
        assert "NEVER cite a URL in the final brief unless you" in tool_prompt

        system_prompt, user_prompt = _finalization_prompts(
            role, frame, side, model, [], fetched
        )
        final_prompt = f"{system_prompt}\n{user_prompt}"
        assert "TIER_1_PRIMARY sources" in system_prompt
        assert "Markdown backticks" in system_prompt
        assert "raw, contiguous 30-200 character" in system_prompt
        assert "do not paraphrase" in system_prompt
        assert "transcript timestamps" in system_prompt
        assert "Allowed fetched URLs" in final_prompt
        assert PRO_URL in final_prompt


def test_advocate_model_id_overrides_via_env_and_dotenv(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.delenv("ADVOCATE_MODEL", raising=False)
    monkeypatch.delenv("ADVOCATE_MODEL_ID", raising=False)
    assert Settings(_env_file=None).advocate_model == ADVOCATE_MODEL_ID

    override = "openrouter/example/advocate-override"
    monkeypatch.setenv("ADVOCATE_MODEL_ID", override)
    settings = Settings(_env_file=None)
    assert settings.advocate_model == override
    client = HybridLLMClient(settings)
    assert client.model_for_role("advocate") == override
    assert client.model_for_role("skeptic") == SKEPTIC_MODEL_ID

    monkeypatch.delenv("ADVOCATE_MODEL_ID", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(f"ADVOCATE_MODEL_ID={override}\n", encoding="utf-8")
    assert Settings(_env_file=str(env_file)).advocate_model == override

    monkeypatch.setenv("ADVOCATE_MODEL", "legacy/advocate-override")
    assert Settings(_env_file=None).advocate_model == "legacy/advocate-override"


async def test_agent_coerces_string_limitations_and_guards_empty_fetch(
    monkeypatch,
) -> None:
    from evidencelens.agent import _finalization_prompts, run_research_agent

    # Phase 1 ArgumentBrief stays strict.
    with pytest.raises(ValidationError):
        ArgumentBrief(
            side="CON",
            model_used=SKEPTIC_MODEL_ID,
            claims=[],
            strongest_point="None.",
            acknowledged_limitations="single string",  # type: ignore[arg-type]
        )

    _sys, empty_user = _finalization_prompts(
        "skeptic", make_frame(), "CON", SKEPTIC_MODEL_ID, [], {}
    )
    assert "No pages were fetched successfully. Return claims: []" in empty_user
    assert "JSON array of strings" in _sys

    async def fake_acompletion(**kwargs: Any):
        if "tools" in kwargs:
            return make_tool_turn(
                tool_calls=None, content="Done.", finish_reason="stop"
            )
        return structured_response(
            json.dumps(
                {
                    "side": "CON",
                    "model_used": SKEPTIC_MODEL_ID,
                    "claims": [],
                    "strongest_point": "No sources fetched.",
                    "acknowledged_limitations": "Only a plain string returned.",
                }
            ),
            20,
            10,
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client, toolkit = make_client_and_toolkit(monkeypatch)
    result = await run_research_agent("skeptic", make_frame(), client, toolkit)
    assert type(result.brief) is ArgumentBrief
    assert result.brief.acknowledged_limitations == [
        "Only a plain string returned."
    ]


async def test_llm_client_raw_decode_handles_trailing_and_leading_prose(
    monkeypatch,
) -> None:
    calls = 0
    payload = (
        "Here is the JSON result:\n"
        + json.dumps(
            {
                "side": "PRO",
                "model_used": ADVOCATE_MODEL_ID,
                "claims": [],
                "strongest_point": "Fast.",
                "acknowledged_limitations": [],
            }
        )
        + '"}] trailing commentary'
    )

    async def fake_acompletion(**kwargs: Any):
        nonlocal calls
        calls += 1
        return structured_response(payload, 20, 10)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())
    brief, _usage = await client.complete_structured(
        "advocate", "sys", "usr", ArgumentBrief
    )
    assert calls == 1
    assert brief.strongest_point == "Fast."


async def test_llm_client_broken_json_still_triggers_repair_and_labels_brief(
    monkeypatch,
) -> None:
    from evidencelens.agent import _AgentBriefResponse
    from evidencelens.llm_client import LLMResponseValidationError

    calls = 0

    async def fake_acompletion(**kwargs: Any):
        nonlocal calls
        calls += 1
        return structured_response('{"side": "PRO", "truncated":', 20, 10)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())
    with pytest.raises(LLMResponseValidationError) as exc_info:
        await client.complete_structured(
            "advocate", "sys", "usr", _AgentBriefResponse
        )
    assert calls == 2
    assert "Model output for ArgumentBrief failed" in str(exc_info.value)
    assert "_AgentBriefResponse" not in str(exc_info.value)
