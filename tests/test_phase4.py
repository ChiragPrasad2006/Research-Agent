"""Offline Phase 4 tests. No live network, DNS, or LLM calls are made."""

from __future__ import annotations

import asyncio
import json
import random
import re
import sqlite3
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import httpx
import litellm
import pytest
from pydantic import ValidationError

import evidencelens.tools.web as web_module
from evidencelens.api import create_app
from evidencelens.config import (
    ADVOCATE_MODEL_ID,
    FRAMER_MODEL_ID,
    JUDGE_MODEL_ID,
    SKEPTIC_MODEL_ID,
    Settings,
)
from evidencelens.judge import JudgeResult, judge_debate
from evidencelens.llm_client import HybridLLMClient
from evidencelens.pipeline import (
    FullPipelineResult,
    run_full_research_pipeline,
)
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
    SourceTier,
    VerdictOutcome,
)
from evidencelens.storage import EvidenceStore
from evidencelens.tools.web import FetchedPage, WebToolkit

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


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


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


def frame_json(*, debatable: bool = True) -> str:
    return json.dumps(
        {
            "query": "ignored query",
            "is_debatable": debatable,
            "pro_thesis": "Parallel agents reduce wall-clock time.",
            "con_thesis": "Parallel agents add coordination overhead.",
            "rubric_criteria": [
                "Wall-clock time measured in seconds",
                "Memory use measured in megabytes",
                "Count of verified primary sources",
            ],
        }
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


def make_empty_brief(side: str, model_used: str) -> ArgumentBrief:
    return ArgumentBrief(
        side=side,  # type: ignore[arg-type]
        model_used=model_used,
        claims=[],
        strongest_point="Strongest point.",
        acknowledged_limitations=["Limited evidence."],
    )


def brief_payload(
    *, side: str, model_used: str, url: str, excerpt: str
) -> str:
    return make_brief(
        side=side, model_used=model_used, url=url, excerpt=excerpt
    ).model_dump_json()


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


def blinded_verdict_json(
    *,
    winner: str = "BRIEF_A",
    brief_a_score: int = 4,
    brief_b_score: int = 9,
) -> str:
    return json.dumps(
        {
            "winner": winner,
            "winning_side_summary": "The winning brief is better supported.",
            "rubric_scores": [
                {
                    "criterion": "Wall-clock time measured in seconds",
                    "brief_a_score": brief_a_score,
                    "brief_b_score": brief_b_score,
                    "rationale": "Measured against verified claims.",
                }
            ],
            "conditional_thresholds": [],
            "rejected_claims": [],
            "open_gaps": [],
            "confidence": 0.8,
        }
    )


def classify_call(model: str, system_prompt: str) -> str:
    upper = system_prompt.upper()
    if model in (FRAMER_MODEL_ID, JUDGE_MODEL_ID):
        if "FRAMER" in upper:
            return "framer"
        if "STRICT JUDGE" in upper:
            return "judge"
        return "openrouter_unknown"
    if model == ADVOCATE_MODEL_ID:
        if "CROSS-EXAMINATION" in upper:
            return "cross_pro"
        return "agent_advocate"
    if model == SKEPTIC_MODEL_ID:
        if "CROSS-EXAMINATION" in upper:
            return "cross_con"
        return "agent_skeptic"
    return "unknown"


def install_pipeline_llm(
    monkeypatch: pytest.MonkeyPatch,
    *,
    debatable: bool = True,
    judge_fail_message: str | None = None,
    judge_cancel: bool = False,
    illegal_first_judge: bool = False,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "kinds": [],
        "models": [],
        "structured": [],
        "tool_counts": {},
        "judge_calls": 0,
    }

    async def fake_acompletion(**kwargs: Any):
        model = kwargs["model"]
        state["models"].append(model)
        if "tools" in kwargs:
            state["kinds"].append("tool")
            count = state["tool_counts"].get(model, 0)
            state["tool_counts"][model] = count + 1
            if count == 0:
                url = PRO_URL if model == ADVOCATE_MODEL_ID else CON_URL
                return make_tool_turn(
                    tool_calls=[
                        (
                            f"call_{len(state['models'])}",
                            "fetch_page",
                            json.dumps({"url": url}),
                        )
                    ]
                )
            return make_tool_turn(
                tool_calls=None, content="Done.", finish_reason="stop"
            )

        system_prompt = kwargs["messages"][0]["content"]
        kind = classify_call(model, system_prompt)
        state["kinds"].append(kind)
        state["structured"].append(kwargs)
        if kind == "framer":
            return structured_response(frame_json(debatable=debatable), 40, 20)
        if kind == "agent_advocate":
            return structured_response(
                brief_payload(
                    side="PRO",
                    model_used=ADVOCATE_MODEL_ID,
                    url=PRO_URL,
                    excerpt=PRO_TEXT,
                ),
                30,
                15,
            )
        if kind == "agent_skeptic":
            return structured_response(
                brief_payload(
                    side="CON",
                    model_used=SKEPTIC_MODEL_ID,
                    url=CON_URL,
                    excerpt=CON_TEXT,
                ),
                30,
                15,
            )
        if kind == "cross_pro":
            return structured_response(
                critique_json("PRO", ["con-c1"]), 20, 10
            )
        if kind == "cross_con":
            return structured_response(
                critique_json("CON", ["pro-c1"]), 20, 10
            )
        if kind == "judge":
            if judge_cancel:
                raise asyncio.CancelledError()
            if judge_fail_message is not None:
                raise RuntimeError(judge_fail_message)
            state["judge_calls"] += 1
            winner = "BRIEF_A"
            if illegal_first_judge and state["judge_calls"] == 1:
                winner = "INSUFFICIENT_EVIDENCE"
            return structured_response(
                blinded_verdict_json(winner=winner), 50, 25
            )
        raise AssertionError(f"Unexpected call kind={kind} model={model}")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    return state


def run_status(db_path: Any, run_id: str) -> str:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT status FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
    assert row is not None
    return str(row[0])


def parse_sse(text: str) -> list[dict[str, str]]:
    frames: list[dict[str, str]] = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        event: str | None = None
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data_lines.append(line[len("data: ") :])
        assert event is not None, f"Missing event line in frame: {block!r}"
        frames.append({"event": event, "data": "\n".join(data_lines)})
    return frames


# ---------------------------------------------------------------------------
# rebuttal / cross-examination
# ---------------------------------------------------------------------------


def test_cross_exam_models_are_strict() -> None:
    with pytest.raises(ValidationError):
        CrossExamCritique(
            reviewer_side="PRO",
            target_claim_ids=[],
            methodology_flaws=[],
            source_quality_notes=[],
            summary="s",
            extra="nope",  # type: ignore[call-arg]
        )


async def test_cross_exam_parallel_critiques_budget_and_persistence(
    monkeypatch, tmp_path
) -> None:
    calls: list[dict[str, Any]] = []
    arrived = 0
    both = asyncio.Event()

    async def fake_acompletion(**kwargs: Any):
        nonlocal arrived
        calls.append(kwargs)
        model = kwargs["model"]
        arrived += 1
        if arrived == 2:
            both.set()
        await asyncio.wait_for(both.wait(), timeout=3.0)
        side = "PRO" if model == ADVOCATE_MODEL_ID else "CON"
        target = ["con-c1"] if side == "PRO" else ["pro-c1"]
        return structured_response(critique_json(side, target), 20, 10)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())
    frame = make_frame()
    pro_brief = make_brief(
        side="PRO",
        model_used=ADVOCATE_MODEL_ID,
        url=PRO_URL,
        excerpt=PRO_TEXT,
    )
    con_brief = make_brief(
        side="CON",
        model_used=SKEPTIC_MODEL_ID,
        url=CON_URL,
        excerpt=CON_TEXT,
        tier=SourceTier.TIER_2_INDEPENDENT,
    )

    store = EvidenceStore(tmp_path / "cross.db")
    store.init_db()
    store.create_run("run-cross", "Does parallelism help?", ResearchMode.DEEP)

    result = await run_cross_examination(
        frame,
        pro_brief,
        con_brief,
        client,
        storage=store,
        run_id="run-cross",
    )

    assert isinstance(result, CrossExamResult)
    assert both.is_set()
    assert len(calls) == 2
    assert {call["model"] for call in calls} == {
        ADVOCATE_MODEL_ID,
        SKEPTIC_MODEL_ID,
    }
    assert all(call["max_tokens"] == 512 for call in calls)
    for call in calls:
        system = call["messages"][0]["content"]
        assert "methodology flaws" in system
        assert "outdated versions" in system
        assert "cherry-picked" in system
        assert "source quality" in system
    assert result.pro_critique is not None
    assert result.con_critique is not None
    assert result.pro_critique.reviewer_side == "PRO"
    assert result.pro_critique.target_claim_ids == ["con-c1"]
    assert result.con_critique.reviewer_side == "CON"
    assert result.con_critique.target_claim_ids == ["pro-c1"]
    assert result.errors == {}
    assert result.total_usage.prompt_tokens == 40
    assert result.total_usage.completion_tokens == 20

    stages = store.get_run_stages("run-cross")
    assert [stage["stage_name"] for stage in stages] == [
        "rebuttal_advocate",
        "rebuttal_skeptic",
    ]
    assert stages[0]["payload"] == result.pro_critique.model_dump(mode="json")
    assert stages[1]["payload"] == result.con_critique.model_dump(mode="json")
    assert stages[0]["model_used"] == ADVOCATE_MODEL_ID
    assert stages[1]["model_used"] == SKEPTIC_MODEL_ID


@pytest.mark.parametrize(
    ("pro_has_claim", "con_has_claim"),
    [(True, False), (False, True), (False, False)],
)
async def test_cross_exam_skips_when_a_side_has_no_verified_claims(
    monkeypatch, pro_has_claim: bool, con_has_claim: bool
) -> None:
    async def fake_acompletion(**kwargs: Any):
        raise AssertionError("No LLM call is allowed when a side is empty")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())
    frame = make_frame()
    pro_brief = (
        make_brief(
            side="PRO",
            model_used=ADVOCATE_MODEL_ID,
            url=PRO_URL,
            excerpt=PRO_TEXT,
        )
        if pro_has_claim
        else make_empty_brief("PRO", ADVOCATE_MODEL_ID)
    )
    con_brief = (
        make_brief(
            side="CON",
            model_used=SKEPTIC_MODEL_ID,
            url=CON_URL,
            excerpt=CON_TEXT,
            tier=SourceTier.TIER_2_INDEPENDENT,
        )
        if con_has_claim
        else make_empty_brief("CON", SKEPTIC_MODEL_ID)
    )

    result = await run_cross_examination(frame, pro_brief, con_brief, client)

    assert result.pro_critique is None
    assert result.con_critique is None
    assert result.errors == {}
    assert result.total_usage.prompt_tokens == 0
    assert result.total_usage.completion_tokens == 0


async def test_cross_exam_partial_failure_is_resilient(
    monkeypatch, tmp_path
) -> None:
    async def fake_acompletion(**kwargs: Any):
        if kwargs["model"] == ADVOCATE_MODEL_ID:
            raise RuntimeError("advocate down")
        return structured_response(critique_json("CON", ["pro-c1"]), 25, 12)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())
    frame = make_frame()
    pro_brief = make_brief(
        side="PRO",
        model_used=ADVOCATE_MODEL_ID,
        url=PRO_URL,
        excerpt=PRO_TEXT,
    )
    con_brief = make_brief(
        side="CON",
        model_used=SKEPTIC_MODEL_ID,
        url=CON_URL,
        excerpt=CON_TEXT,
        tier=SourceTier.TIER_2_INDEPENDENT,
    )
    store = EvidenceStore(tmp_path / "partial.db")
    store.init_db()
    store.create_run("run-partial", "q", ResearchMode.DEEP)

    result = await run_cross_examination(
        frame,
        pro_brief,
        con_brief,
        client,
        storage=store,
        run_id="run-partial",
    )

    assert result.pro_critique is None
    assert result.con_critique is not None
    assert result.errors["PRO"] == "RuntimeError: advocate down"
    assert "CON" not in result.errors
    assert result.total_usage.prompt_tokens == 25
    assert result.total_usage.completion_tokens == 12
    assert [
        stage["stage_name"] for stage in store.get_run_stages("run-partial")
    ] == ["rebuttal_skeptic"]


async def test_cross_exam_propagates_cancelled_error(monkeypatch) -> None:
    async def fake_acompletion(**kwargs: Any):
        if kwargs["model"] == ADVOCATE_MODEL_ID:
            raise asyncio.CancelledError()
        return structured_response(critique_json("CON", ["pro-c1"]), 25, 12)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())
    frame = make_frame()
    pro_brief = make_brief(
        side="PRO",
        model_used=ADVOCATE_MODEL_ID,
        url=PRO_URL,
        excerpt=PRO_TEXT,
    )
    con_brief = make_brief(
        side="CON",
        model_used=SKEPTIC_MODEL_ID,
        url=CON_URL,
        excerpt=CON_TEXT,
        tier=SourceTier.TIER_2_INDEPENDENT,
    )

    with pytest.raises(asyncio.CancelledError):
        await run_cross_examination(frame, pro_brief, con_brief, client)


# ---------------------------------------------------------------------------
# blinded strict Judge
# ---------------------------------------------------------------------------


async def test_judge_blinding_both_orientations_unblind_and_pin_count(
    monkeypatch,
) -> None:
    prompts: list[str] = []

    async def fake_acompletion(**kwargs: Any):
        system = kwargs["messages"][0]["content"]
        user = kwargs["messages"][1]["content"]
        prompts.append(system + "\n" + user)
        return structured_response(
            blinded_verdict_json(
                winner="BRIEF_B", brief_a_score=3, brief_b_score=8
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
    )
    con_brief = make_brief(
        side="CON",
        model_used=SKEPTIC_MODEL_ID,
        url=CON_URL,
        excerpt=CON_TEXT,
        tier=SourceTier.TIER_2_INDEPENDENT,
    )

    seen_orientations: set[str] = set()
    for seed in range(25):
        result = await judge_debate(
            frame,
            pro_brief,
            con_brief,
            client,
            verified_primary_source_count=2,
            rng=random.Random(seed),
        )
        assert isinstance(result, JudgeResult)
        assert result.short_circuited is False
        side_a = result.blinding_map["A"]
        side_b = result.blinding_map["B"]
        assert {side_a, side_b} == {"PRO", "CON"}
        seen_orientations.add(side_a)

        verdict = result.verdict
        assert verdict.verified_primary_source_count == 2
        assert len(verdict.rubric_scores) == 1
        score = verdict.rubric_scores[0]
        if side_a == "PRO":
            assert verdict.outcome == VerdictOutcome.CON
            assert score.pro_score == 3
            assert score.con_score == 8
        else:
            assert verdict.outcome == VerdictOutcome.PRO
            assert score.pro_score == 8
            assert score.con_score == 3

        if seen_orientations == {"PRO", "CON"}:
            break

    assert seen_orientations == {"PRO", "CON"}
    for prompt in prompts:
        assert not re.search(r"\b(PRO|CON)\b", prompt)
        for model_id in (
            ADVOCATE_MODEL_ID,
            SKEPTIC_MODEL_ID,
            FRAMER_MODEL_ID,
            JUDGE_MODEL_ID,
        ):
            assert model_id not in prompt
        assert "verified_primary_source_count: 2" in prompt
        assert "forbidden when verified_primary_source_count >= 3" in prompt


async def test_judge_zero_evidence_short_circuits_without_llm_calls(
    monkeypatch, tmp_path
) -> None:
    async def fake_acompletion(**kwargs: Any):
        raise AssertionError("No LLM call is allowed on zero evidence")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())
    frame = make_frame()
    store = EvidenceStore(tmp_path / "short.db")
    store.init_db()
    store.create_run("run-short", "q", ResearchMode.DEEP)

    result = await judge_debate(
        frame,
        make_empty_brief("PRO", ADVOCATE_MODEL_ID),
        make_empty_brief("CON", SKEPTIC_MODEL_ID),
        client,
        verified_primary_source_count=0,
        storage=store,
        run_id="run-short",
    )

    assert result.short_circuited is True
    assert result.verdict.outcome == VerdictOutcome.INSUFFICIENT_EVIDENCE
    assert result.verdict.verified_primary_source_count == 0
    assert result.usage.prompt_tokens == 0
    assert result.usage.completion_tokens == 0
    stages = store.get_run_stages("run-short")
    assert [stage["stage_name"] for stage in stages] == ["judge_verdict"]
    assert stages[0]["payload"] == result.verdict.model_dump(mode="json")


async def test_judge_repairs_illegal_insufficient_evidence_once(
    monkeypatch,
) -> None:
    user_prompts: list[str] = []

    async def fake_acompletion(**kwargs: Any):
        user_prompts.append(kwargs["messages"][1]["content"])
        winner = (
            "INSUFFICIENT_EVIDENCE"
            if len(user_prompts) == 1
            else "BRIEF_A"
        )
        return structured_response(blinded_verdict_json(winner=winner), 30, 15)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())
    frame = make_frame()
    pro_brief = make_brief(
        side="PRO",
        model_used=ADVOCATE_MODEL_ID,
        url=PRO_URL,
        excerpt=PRO_TEXT,
    )
    con_brief = make_brief(
        side="CON",
        model_used=SKEPTIC_MODEL_ID,
        url=CON_URL,
        excerpt=CON_TEXT,
        tier=SourceTier.TIER_2_INDEPENDENT,
    )

    result = await judge_debate(
        frame,
        pro_brief,
        con_brief,
        client,
        verified_primary_source_count=3,
        rng=random.Random(0),
    )

    assert len(user_prompts) == 2
    assert "rejected by deterministic validation" not in user_prompts[0]
    assert "rejected by deterministic validation" in user_prompts[1]
    assert "INSUFFICIENT_EVIDENCE" in user_prompts[1]
    assert "fewer than 3" in user_prompts[1]
    assert result.short_circuited is False
    assert result.verdict.verified_primary_source_count == 3
    expected_outcome = (
        VerdictOutcome.PRO
        if result.blinding_map["A"] == "PRO"
        else VerdictOutcome.CON
    )
    assert result.verdict.outcome == expected_outcome
    assert result.usage.prompt_tokens == 60
    assert result.usage.completion_tokens == 30


async def test_judge_raises_after_single_failed_repair(monkeypatch) -> None:
    calls = 0

    async def fake_acompletion(**kwargs: Any):
        nonlocal calls
        calls += 1
        return structured_response(
            blinded_verdict_json(winner="INSUFFICIENT_EVIDENCE"), 30, 15
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())
    frame = make_frame()
    pro_brief = make_brief(
        side="PRO",
        model_used=ADVOCATE_MODEL_ID,
        url=PRO_URL,
        excerpt=PRO_TEXT,
    )
    con_brief = make_brief(
        side="CON",
        model_used=SKEPTIC_MODEL_ID,
        url=CON_URL,
        excerpt=CON_TEXT,
        tier=SourceTier.TIER_2_INDEPENDENT,
    )

    with pytest.raises(ValidationError):
        await judge_debate(
            frame,
            pro_brief,
            con_brief,
            client,
            verified_primary_source_count=3,
            rng=random.Random(0),
        )
    assert calls == 2


# ---------------------------------------------------------------------------
# full pipeline with stage events
# ---------------------------------------------------------------------------


async def test_full_pipeline_standard_skips_cross_exam_and_completes(
    monkeypatch, tmp_path
) -> None:
    state = install_pipeline_llm(monkeypatch, debatable=True)
    client, toolkit = make_client_and_toolkit(monkeypatch)
    db_path = tmp_path / "standard.db"
    store = EvidenceStore(db_path)
    store.init_db()
    events: list[dict[str, Any]] = []

    async def on_event(event: dict[str, Any]) -> None:
        events.append(event)

    result = await run_full_research_pipeline(
        "Does parallelism help?",
        mode=ResearchMode.STANDARD,
        client=client,
        toolkit=toolkit,
        storage=store,
        on_event=on_event,
        rng=random.Random(0),
    )

    assert isinstance(result, FullPipelineResult)
    assert result.path == "DEBATE"
    assert result.mode == ResearchMode.STANDARD
    assert result.status == "completed"
    assert result.cross_exam is None
    assert result.judge_result is not None
    assert result.gate_result is not None
    assert result.gate_result.verified_primary_source_count == 1
    assert run_status(db_path, result.run_id) == "completed"

    types = [event["type"] for event in events]
    assert types == [
        "run_started",
        "framing_done",
        "agents_started",
        "agents_done",
        "evidence_gated",
        "judging_started",
        "verdict_ready",
        "run_completed",
    ]
    assert all(event["run_id"] == result.run_id for event in events)
    assert "cross_pro" not in state["kinds"]
    assert "cross_con" not in state["kinds"]
    assert state["kinds"].count("judge") == 1

    stage_names = [
        stage["stage_name"] for stage in store.get_run_stages(result.run_id)
    ]
    assert stage_names[0] == "framer"
    assert stage_names[-2] == "evidence_gate"
    assert stage_names[-1] == "judge_verdict"
    assert set(stage_names[1:-2]) == {"agent_advocate", "agent_skeptic"}
    assert len(stage_names) == 5


async def test_full_pipeline_deep_runs_cross_exam_before_judge(
    monkeypatch, tmp_path
) -> None:
    state = install_pipeline_llm(monkeypatch, debatable=True)
    client, toolkit = make_client_and_toolkit(monkeypatch)
    db_path = tmp_path / "deep.db"
    store = EvidenceStore(db_path)
    store.init_db()
    events: list[dict[str, Any]] = []

    async def on_event(event: dict[str, Any]) -> None:
        events.append(event)

    result = await run_full_research_pipeline(
        "Does parallelism help?",
        mode=ResearchMode.DEEP,
        client=client,
        toolkit=toolkit,
        storage=store,
        on_event=on_event,
        rng=random.Random(0),
    )

    assert result.path == "DEBATE"
    assert result.mode == ResearchMode.DEEP
    assert result.cross_exam is not None
    assert result.cross_exam.pro_critique is not None
    assert result.cross_exam.con_critique is not None
    assert result.judge_result is not None
    assert run_status(db_path, result.run_id) == "completed"

    types = [event["type"] for event in events]
    assert types.index("cross_exam_started") < types.index("cross_exam_done")
    assert types.index("cross_exam_done") < types.index("judging_started")
    assert types.index("judging_started") < types.index("verdict_ready")
    assert types[-1] == "run_completed"

    assert state["kinds"].index("cross_pro") < state["kinds"].index("judge")
    assert state["kinds"].index("cross_con") < state["kinds"].index("judge")

    stage_names = [
        stage["stage_name"] for stage in store.get_run_stages(result.run_id)
    ]
    assert "rebuttal_advocate" in stage_names
    assert "rebuttal_skeptic" in stage_names
    assert stage_names[-1] == "judge_verdict"
    assert stage_names.index("rebuttal_advocate") < stage_names.index(
        "judge_verdict"
    )


@pytest.mark.parametrize(
    ("mode", "debatable"),
    [
        (ResearchMode.STANDARD, False),
        (ResearchMode.QUICK, True),
    ],
)
async def test_full_pipeline_fast_path_skips_debate_judge(
    monkeypatch, tmp_path, mode: ResearchMode, debatable: bool
) -> None:
    state = install_pipeline_llm(monkeypatch, debatable=debatable)
    client, toolkit = make_client_and_toolkit(monkeypatch)
    db_path = tmp_path / "fast.db"
    store = EvidenceStore(db_path)
    store.init_db()
    events: list[dict[str, Any]] = []

    async def on_event(event: dict[str, Any]) -> None:
        events.append(event)

    result = await run_full_research_pipeline(
        "Does Python 3.10 support match?",
        mode=mode,
        client=client,
        toolkit=toolkit,
        storage=store,
        on_event=on_event,
    )

    assert result.path == "FAST"
    assert result.mode == mode
    assert result.fast_result is not None
    assert result.judge_result is None
    assert result.cross_exam is None
    assert run_status(db_path, result.run_id) == "completed"

    types = [event["type"] for event in events]
    assert types == [
        "run_started",
        "framing_done",
        "agents_started",
        "agents_done",
        "evidence_gated",
        "run_completed",
    ]
    assert "judge" not in state["kinds"]
    assert "cross_pro" not in state["kinds"]
    assert [
        stage["stage_name"] for stage in store.get_run_stages(result.run_id)
    ] == ["framer", "agent_advocate", "fast_path"]


async def test_full_pipeline_judge_error_marks_failed_and_sanitizes(
    monkeypatch, tmp_path
) -> None:
    secret = "sk-supersecretkey123456"
    install_pipeline_llm(
        monkeypatch,
        debatable=True,
        judge_fail_message=(
            f"judge boom {secret} /home/internal/secret.py "
            "C:\\Users\\internal\\private.py"
        ),
    )
    client, toolkit = make_client_and_toolkit(monkeypatch)
    db_path = tmp_path / "fail.db"
    store = EvidenceStore(db_path)
    store.init_db()
    events: list[dict[str, Any]] = []

    async def on_event(event: dict[str, Any]) -> None:
        events.append(event)

    with pytest.raises(RuntimeError, match="judge boom"):
        await run_full_research_pipeline(
            "Does parallelism help?",
            mode=ResearchMode.STANDARD,
            client=client,
            toolkit=toolkit,
            storage=store,
            on_event=on_event,
            rng=random.Random(0),
        )

    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT run_id, status FROM runs").fetchone()
    assert row is not None
    assert row[1] == "failed"
    failed = [event for event in events if event["type"] == "run_failed"]
    assert len(failed) == 1
    assert failed[0]["run_id"] == row[0]
    error_text = failed[0]["error"]
    assert secret not in error_text
    assert "secret.py" not in error_text
    assert "private.py" not in error_text
    assert "Traceback" not in error_text
    assert "judge boom" in error_text


async def test_full_pipeline_propagates_cancelled_error(monkeypatch) -> None:
    install_pipeline_llm(monkeypatch, debatable=True, judge_cancel=True)
    client, toolkit = make_client_and_toolkit(monkeypatch)
    events: list[dict[str, Any]] = []

    async def on_event(event: dict[str, Any]) -> None:
        events.append(event)

    with pytest.raises(asyncio.CancelledError):
        await run_full_research_pipeline(
            "Does parallelism help?",
            mode=ResearchMode.STANDARD,
            client=client,
            toolkit=toolkit,
            on_event=on_event,
            rng=random.Random(0),
        )
    assert "run_failed" not in [event["type"] for event in events]


# ---------------------------------------------------------------------------
# FastAPI REST + SSE
# ---------------------------------------------------------------------------


def make_api_client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> tuple[httpx.AsyncClient, EvidenceStore, Any]:
    settings = make_settings(db_path=str(tmp_path / "api.db"))
    client, toolkit = make_client_and_toolkit(monkeypatch, settings=settings)
    storage = EvidenceStore(settings.db_path)
    storage.init_db()
    app = create_app(
        settings, client=client, toolkit=toolkit, storage=storage
    )
    transport = httpx.ASGITransport(app=app)
    http = httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    )
    return http, storage, settings


async def test_api_health_research_and_run_lookup(monkeypatch, tmp_path) -> None:
    install_pipeline_llm(monkeypatch, debatable=True)
    http, _storage, _settings = make_api_client(monkeypatch, tmp_path)

    async with http:
        health = await http.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        blank = await http.post("/api/research", json={"query": "   "})
        assert blank.status_code == 422

        response = await http.post(
            "/api/research",
            json={
                "query": "  Does parallelism help?  ",
                "mode": "STANDARD",
            },
        )
        assert response.status_code == 200
        data = response.json()
        for key in (
            "run_id",
            "status",
            "mode",
            "is_debatable",
            "frame",
            "verdict",
            "blinding_map",
            "fast_path_brief",
            "errors",
            "usage",
        ):
            assert key in data
        assert data["status"] == "completed"
        assert data["mode"] == "STANDARD"
        assert data["is_debatable"] is True
        assert data["frame"]["query"] == "Does parallelism help?"
        assert data["verdict"]["outcome"] in ("PRO", "CON")
        assert set(data["blinding_map"]) == {"A", "B"}
        assert data["fast_path_brief"] is None
        assert isinstance(data["errors"], dict)
        assert "model" in data["usage"]

        run_id = data["run_id"]
        run_resp = await http.get(f"/api/runs/{run_id}")
        assert run_resp.status_code == 200
        run_data = run_resp.json()
        assert run_data["run_id"] == run_id
        assert run_data["status"] == "completed"
        assert run_data["run"]["run_id"] == run_id
        stage_names = [
            stage["stage_name"] for stage in run_data["stage_outputs"]
        ]
        assert "framer" in stage_names
        assert "evidence_gate" in stage_names
        assert "judge_verdict" in stage_names

        missing = await http.get("/api/runs/does-not-exist")
        assert missing.status_code == 404


async def test_api_stream_deep_sse_frames_through_completion(
    monkeypatch, tmp_path
) -> None:
    install_pipeline_llm(monkeypatch, debatable=True)
    http, _storage, _settings = make_api_client(monkeypatch, tmp_path)

    async with http:
        response = await http.post(
            "/api/research/stream",
            json={"query": "Does parallelism help?", "mode": "DEEP"},
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers.get("cache-control") == "no-cache"

    frames = parse_sse(response.text)
    events = [frame["event"] for frame in frames]
    assert events[0] == "run_started"
    assert "framing_done" in events
    assert "cross_exam_started" in events
    assert "cross_exam_done" in events
    assert "judging_started" in events
    assert "verdict_ready" in events
    assert events[-1] == "run_completed"
    for frame in frames:
        payload = json.loads(frame["data"])
        assert payload["type"] == frame["event"]
        assert payload["run_id"]


async def test_api_stream_failure_is_sanitized(
    monkeypatch, tmp_path
) -> None:
    secret = "sk-streampsecret123456"
    install_pipeline_llm(
        monkeypatch,
        debatable=True,
        judge_fail_message=(
            f"stream boom {secret} /home/internal/secret.py "
            "C:\\Users\\internal\\private.py"
        ),
    )
    http, _storage, _settings = make_api_client(monkeypatch, tmp_path)

    async with http:
        response = await http.post(
            "/api/research/stream",
            json={"query": "Does parallelism help?", "mode": "STANDARD"},
        )
    assert response.status_code == 200
    body = response.text
    assert secret not in body
    assert "secret.py" not in body
    assert "private.py" not in body
    assert "Traceback" not in body

    frames = parse_sse(body)
    failed = [frame for frame in frames if frame["event"] == "run_failed"]
    assert len(failed) == 1
    payload = json.loads(failed[0]["data"])
    assert payload["type"] == "run_failed"
    assert "stream boom" in payload["error"]
    assert frames[-1]["event"] == "run_failed"
    assert "run_completed" not in [frame["event"] for frame in frames]


async def test_api_research_failure_is_sanitized(
    monkeypatch, tmp_path
) -> None:
    secret = "sk-apipsecret123456"
    install_pipeline_llm(
        monkeypatch,
        debatable=True,
        judge_fail_message=(
            f"api boom {secret} /home/internal/secret.py"
        ),
    )
    http, _storage, _settings = make_api_client(monkeypatch, tmp_path)

    async with http:
        response = await http.post(
            "/api/research",
            json={"query": "Does parallelism help?", "mode": "STANDARD"},
        )
    assert response.status_code == 500
    body = response.text
    assert secret not in body
    assert "secret.py" not in body
    assert "Traceback" not in body
    data = response.json()
    assert data["error"]["code"] == "RESEARCH_FAILED"
    assert "api boom" in data["error"]["message"]


async def test_unverified_claims_are_ignored_by_rebuttal_and_judge(
    monkeypatch,
) -> None:
    async def fake_acompletion(**kwargs: Any):
        raise AssertionError("No LLM call allowed with only unverified claims")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())
    frame = make_frame()
    pro_brief = ArgumentBrief(
        side="PRO",
        model_used=ADVOCATE_MODEL_ID,
        claims=[
            make_claim(
                claim_id="u-pro",
                source_url=PRO_URL,
                excerpt=PRO_TEXT,
                verified=False,
            )
        ],
        strongest_point="Unverified.",
        acknowledged_limitations=[],
    )
    con_brief = ArgumentBrief(
        side="CON",
        model_used=SKEPTIC_MODEL_ID,
        claims=[
            make_claim(
                claim_id="u-con",
                source_url=CON_URL,
                excerpt=CON_TEXT,
                verified=False,
            )
        ],
        strongest_point="Unverified.",
        acknowledged_limitations=[],
    )

    cross = await run_cross_examination(frame, pro_brief, con_brief, client)
    assert cross.pro_critique is None
    assert cross.con_critique is None
    assert cross.errors == {}

    verdict = await judge_debate(
        frame,
        pro_brief,
        con_brief,
        client,
        verified_primary_source_count=0,
    )
    assert verdict.short_circuited is True
    assert verdict.verdict.outcome == VerdictOutcome.INSUFFICIENT_EVIDENCE


async def test_judge_blinds_and_swaps_critiques_in_both_orientations(
    monkeypatch,
) -> None:
    captured: list[tuple[str, dict[str, Any]]] = []

    async def fake_acompletion(**kwargs: Any):
        user_prompt = kwargs["messages"][1]["content"]
        payload_text = user_prompt.split("Blinded evidence payload:\n", 1)[1].split(
            "\n\nDeterministic verified_primary_source_count:", 1
        )[0]
        captured.append((user_prompt, json.loads(payload_text)))
        return structured_response(blinded_verdict_json(winner="BRIEF_A"), 30, 15)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())
    frame = make_frame()
    pro_brief = make_brief(
        side="PRO", model_used=ADVOCATE_MODEL_ID, url=PRO_URL, excerpt=PRO_TEXT
    )
    con_brief = make_brief(
        side="CON",
        model_used=SKEPTIC_MODEL_ID,
        url=CON_URL,
        excerpt=CON_TEXT,
        tier=SourceTier.TIER_2_INDEPENDENT,
    )
    rebuttals = CrossExamResult(
        pro_critique=CrossExamCritique(
            reviewer_side="PRO",
            target_claim_ids=["con-c1"],
            methodology_flaws=["Flaw targeting second brief."],
            source_quality_notes=[],
            summary="Critique targeting CON claim.",
        ),
        con_critique=CrossExamCritique(
            reviewer_side="CON",
            target_claim_ids=["pro-c1"],
            methodology_flaws=["Flaw targeting first brief."],
            source_quality_notes=[],
            summary="Critique targeting PRO claim.",
        ),
        errors={},
        total_usage=JudgeResult.model_fields["usage"].annotation(model="m"),  # type: ignore[misc]
    )

    seen: set[str] = set()
    for seed in range(25):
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
        _raw, payload = captured[-1]
        assert "reviewer_side" not in json.dumps(payload)
        if side_a == "PRO":
            assert payload["critique_of_brief_a"]["target_claim_ids"] == ["pro-c1"]
            assert payload["critique_of_brief_b"]["target_claim_ids"] == ["con-c1"]
        else:
            assert payload["critique_of_brief_a"]["target_claim_ids"] == ["con-c1"]
            assert payload["critique_of_brief_b"]["target_claim_ids"] == ["pro-c1"]
        if seen == {"PRO", "CON"}:
            break
    assert seen == {"PRO", "CON"}


async def test_judge_repairs_conditional_without_thresholds_once(
    monkeypatch,
) -> None:
    prompts: list[str] = []

    async def fake_acompletion(**kwargs: Any):
        prompts.append(kwargs["messages"][1]["content"])
        thresholds = ["   "] if len(prompts) == 1 else ["Latency < 100ms"]
        body = json.loads(blinded_verdict_json(winner="CONDITIONAL"))
        body["conditional_thresholds"] = thresholds
        return structured_response(json.dumps(body), 30, 15)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())
    result = await judge_debate(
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
        verified_primary_source_count=2,
        rng=random.Random(0),
    )
    assert len(prompts) == 2
    assert "CONDITIONAL" in prompts[1]
    assert result.verdict.outcome == VerdictOutcome.CONDITIONAL
    assert result.verdict.conditional_thresholds == ["Latency < 100ms"]


async def test_deep_pipeline_sanitizes_cross_exam_errors_in_sse_event(
    monkeypatch, tmp_path
) -> None:
    secret = "sk-crossexamsecret999"
    install_pipeline_llm(monkeypatch, debatable=True)
    orig = litellm.acompletion

    async def patched_acompletion(**kwargs: Any):
        if "tools" not in kwargs:
            kind = classify_call(
                kwargs["model"], kwargs["messages"][0]["content"]
            )
            if kind == "cross_pro":
                raise RuntimeError(
                    f"cross boom {secret} /home/internal/rebuttal.py"
                )
        return await orig(**kwargs)

    monkeypatch.setattr(litellm, "acompletion", patched_acompletion)
    client, toolkit = make_client_and_toolkit(monkeypatch)
    events: list[dict[str, Any]] = []

    def on_event(event: dict[str, Any]) -> None:
        events.append(event)

    result = await run_full_research_pipeline(
        "Does parallelism help?",
        mode=ResearchMode.DEEP,
        client=client,
        toolkit=toolkit,
        on_event=on_event,
        rng=random.Random(0),
    )
    assert result.status == "completed"
    cross_done = next(e for e in events if e["type"] == "cross_exam_done")
    pro_err = cross_done["errors"]["PRO"]
    assert secret not in pro_err
    assert "rebuttal.py" not in pro_err
    assert "cross boom" in pro_err


async def test_fast_path_evidence_gated_counts_unique_primary_urls(
    monkeypatch,
) -> None:
    install_pipeline_llm(monkeypatch, debatable=False)
    orig = litellm.acompletion

    async def patched_acompletion(**kwargs: Any):
        if "tools" not in kwargs:
            kind = classify_call(
                kwargs["model"], kwargs["messages"][0]["content"]
            )
            if kind == "agent_advocate":
                # Two distinct excerpts from the same TIER_1_PRIMARY URL.
                brief = ArgumentBrief(
                    side="PRO",
                    model_used=ADVOCATE_MODEL_ID,
                    claims=[
                        make_claim(
                            claim_id="p1",
                            source_url=PRO_URL,
                            excerpt="Concurrent execution reduces total latency",
                        ),
                        make_claim(
                            claim_id="p2",
                            source_url=PRO_URL,
                            excerpt="reduces total latency by forty percent",
                        ),
                    ],
                    strongest_point="Strong.",
                    acknowledged_limitations=[],
                )
                return structured_response(brief.model_dump_json(), 30, 15)
        return await orig(**kwargs)

    monkeypatch.setattr(litellm, "acompletion", patched_acompletion)
    client, toolkit = make_client_and_toolkit(monkeypatch)
    events: list[dict[str, Any]] = []

    await run_full_research_pipeline(
        "Factual lookup",
        mode=ResearchMode.STANDARD,
        client=client,
        toolkit=toolkit,
        on_event=events.append,
    )
    gated = next(e for e in events if e["type"] == "evidence_gated")
    assert gated["total_claims_verified"] == 2
    assert gated["verified_primary_source_count"] == 1


async def test_api_validation_and_app_secret_redaction_in_stream(
    monkeypatch, tmp_path
) -> None:
    app_secret = "custom-app-only-token-xyz"
    app_settings = make_settings(
        db_path=str(tmp_path / "api_sec.db"),
        openrouter_api_key=app_secret,
    )
    client_settings = make_settings(db_path=str(tmp_path / "api_sec.db"))
    client, toolkit = make_client_and_toolkit(
        monkeypatch, settings=client_settings
    )
    storage = EvidenceStore(app_settings.db_path)
    storage.init_db()
    install_pipeline_llm(
        monkeypatch,
        debatable=True,
        judge_fail_message=f"boom {app_secret}",
    )
    app = create_app(
        app_settings, client=client, toolkit=toolkit, storage=storage
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as http:
        assert (
            await http.post("/api/research/stream", json={"query": "  "})
        ).status_code == 422
        assert (
            await http.post(
                "/api/research", json={"query": "valid", "unknown": 1}
            )
        ).status_code == 422
        stream = await http.post(
            "/api/research/stream",
            json={"query": "Does parallelism help?", "mode": "STANDARD"},
        )
    assert app_secret not in stream.text
    frames = parse_sse(stream.text)
    assert frames[-1]["event"] == "run_failed"
    assert "[REDACTED]" in json.loads(frames[-1]["data"])["error"]


async def test_api_lifespan_closes_only_owned_toolkit(
    monkeypatch, tmp_path
) -> None:
    closed: list[str] = []

    async def fake_aclose(self) -> None:
        closed.append("owned")

    monkeypatch.setattr(WebToolkit, "aclose", fake_aclose)
    owned_app = create_app(make_settings(db_path=str(tmp_path / "owned.db")))
    async with owned_app.router.lifespan_context(owned_app):
        pass
    assert closed == ["owned"]

    class InjectedToolkit:
        async def aclose(self) -> None:
            closed.append("injected")

    injected_app = create_app(
        make_settings(db_path=str(tmp_path / "inj.db")),
        toolkit=InjectedToolkit(),  # type: ignore[arg-type]
    )
    async with injected_app.router.lifespan_context(injected_app):
        pass
    assert closed == ["owned"]


async def test_api_stream_cancels_pipeline_on_disconnect(
    monkeypatch, tmp_path
) -> None:
    cancelled = asyncio.Event()
    started = asyncio.Event()

    async def slow_pipeline(*args: Any, **kwargs: Any):
        on_event = kwargs.get("on_event")
        if on_event is not None:
            on_event({"type": "run_started", "run_id": "slow-1"})
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    import evidencelens.api as api_module

    monkeypatch.setattr(api_module, "run_full_research_pipeline", slow_pipeline)
    settings = make_settings(db_path=str(tmp_path / "cancel.db"))
    client, toolkit = make_client_and_toolkit(monkeypatch, settings=settings)
    storage = EvidenceStore(settings.db_path)
    storage.init_db()
    app = create_app(settings, client=client, toolkit=toolkit, storage=storage)

    route = next(
        r for r in app.routes if getattr(r, "path", None) == "/api/research/stream"
    )
    from evidencelens.api import ResearchRequest

    response = await route.endpoint(ResearchRequest(query="slow query"))
    iterator = response.body_iterator
    first = await iterator.__anext__()
    assert "run_started" in first
    assert started.is_set()
    await iterator.aclose()
    assert cancelled.is_set()


async def test_llm_client_forwards_request_timeout(monkeypatch) -> None:
    captured: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any):
        captured.append(kwargs)
        return structured_response(frame_json(), 10, 5)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    assert make_settings().request_timeout_seconds == 90.0
    client = HybridLLMClient(make_settings(request_timeout_seconds=42.5))
    await client.complete_structured(
        role="framer",
        system_prompt="sys",
        user_prompt="usr",
        response_model=ResearchFrame,
    )
    assert captured[0]["timeout"] == 42.5


def test_agent_finalization_caps_pages_lists_allowed_urls_and_bans_backticks() -> None:
    from evidencelens.agent import (
        MAX_SYNTHESIS_PAGE_CHARS,
        MAX_SYNTHESIS_TOTAL_CHARS,
        _cap_fetched_pages,
        _finalization_prompts,
    )

    fetched: dict[str, FetchedPage] = {}
    for idx in range(8):
        url = f"https://docs.example.org/p{idx}"
        text = f"P{idx}-" + ("x" * 10_000)
        fetched[url] = FetchedPage(
            url=url,
            final_url=url,
            title=f"Page {idx}",
            text=text,
            published_at="2025-01-01",
            retrieved_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            char_count=len(text),
            truncated=False,
        )

    capped, allowed_urls = _cap_fetched_pages(fetched)
    assert all(len(p["text"]) <= MAX_SYNTHESIS_PAGE_CHARS for p in capped)
    assert all(p["truncated"] is True for p in capped)
    assert sum(len(p["text"]) for p in capped) == MAX_SYNTHESIS_TOTAL_CHARS
    # Pages dropped when the total budget runs out are excluded from allowed URLs.
    assert len(capped) == 6
    assert len(allowed_urls) == 6
    assert "https://docs.example.org/p6" not in allowed_urls
    # Original FetchedPage objects stay unmutated for the deterministic gate.
    assert len(fetched["https://docs.example.org/p0"].text) > MAX_SYNTHESIS_PAGE_CHARS
    assert fetched["https://docs.example.org/p0"].truncated is False

    system_prompt, user_prompt = _finalization_prompts(
        "skeptic",
        make_frame(),
        "CON",
        SKEPTIC_MODEL_ID,
        [],
        fetched,
    )
    assert "Allowed fetched URLs" in system_prompt
    assert "search-result snippets" in system_prompt
    assert "Markdown backticks" in system_prompt
    assert "Allowed fetched URLs" in user_prompt
    assert "https://docs.example.org/p0" in user_prompt
    assert "https://docs.example.org/p6" not in user_prompt


async def test_agent_skeptic_synthesis_sets_reasoning_effort_none(
    monkeypatch,
) -> None:
    from evidencelens.agent import run_research_agent

    calls: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any):
        calls.append(kwargs)
        if "tools" in kwargs:
            return make_tool_turn(
                tool_calls=None, content="Done.", finish_reason="stop"
            )
        return structured_response(
            brief_payload(
                side="CON",
                model_used=SKEPTIC_MODEL_ID,
                url=CON_URL,
                excerpt=CON_TEXT,
            ),
            20,
            10,
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client, toolkit = make_client_and_toolkit(monkeypatch)
    await run_research_agent("skeptic", make_frame(), client, toolkit, max_steps=1)
    assert calls[0]["timeout"] == 90.0
    assert calls[0]["extra_body"] == {"reasoning_effort": "low"}
    assert calls[1]["timeout"] == 90.0
    assert calls[1]["extra_body"] == {"reasoning_effort": "none"}
