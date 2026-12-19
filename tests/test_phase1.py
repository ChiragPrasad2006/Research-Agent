"""Offline Phase 1 tests. No live API calls are made."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import litellm
import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from evidencelens.config import (
    ADVOCATE_MODEL_ID,
    FRAMER_MODEL_ID,
    JUDGE_MODEL_ID,
    SKEPTIC_MODEL_ID,
    Settings,
)
from evidencelens.llm_client import (
    DEFAULT_MAX_TOKENS,
    AsyncTokenBucket,
    HybridLLMClient,
    LLMResponseValidationError,
    LLMTruncationError,
    LLMUsage,
    _is_retryable,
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

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def make_verdict(**overrides: Any) -> JudgeVerdict:
    data: dict[str, Any] = {
        "outcome": VerdictOutcome.PRO,
        "verified_primary_source_count": 3,
        "winning_side_summary": "Pro side wins.",
        "rubric_scores": [
            RubricScore(
                criterion="evidence",
                pro_score=8,
                con_score=4,
                rationale="More primary sources.",
            )
        ],
        "conditional_thresholds": [],
        "rejected_claims": [],
        "open_gaps": [],
        "confidence": 0.8,
    }
    data.update(overrides)
    return JudgeVerdict(**data)


class TinyAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str


def fake_response(content: str, prompt_tokens: int = 10, completion_tokens: int = 5):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        ),
    )


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "nim_rpm_limit": 6000,
        "max_retries": 3,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


# ---------------------------------------------------------------------------
# schemas / JudgeVerdict validators
# ---------------------------------------------------------------------------


def test_judge_verdict_valid_pro() -> None:
    verdict = make_verdict()
    assert verdict.outcome == VerdictOutcome.PRO
    assert verdict.confidence == 0.8


def test_judge_verdict_insufficient_evidence_rules() -> None:
    # Fewer than 3 primary sources is valid.
    ok = make_verdict(
        outcome=VerdictOutcome.INSUFFICIENT_EVIDENCE,
        verified_primary_source_count=2,
    )
    assert ok.outcome == VerdictOutcome.INSUFFICIENT_EVIDENCE

    # 3 or more verified primary sources is invalid.
    with pytest.raises(ValidationError, match="INSUFFICIENT_EVIDENCE"):
        make_verdict(
            outcome=VerdictOutcome.INSUFFICIENT_EVIDENCE,
            verified_primary_source_count=3,
        )


def test_judge_verdict_conditional_requires_thresholds() -> None:
    ok = make_verdict(
        outcome=VerdictOutcome.CONDITIONAL,
        conditional_thresholds=["Only if cost drops below $10/unit"],
    )
    assert ok.conditional_thresholds

    with pytest.raises(ValidationError, match="CONDITIONAL"):
        make_verdict(
            outcome=VerdictOutcome.CONDITIONAL,
            conditional_thresholds=[],
        )


def test_schemas_forbid_extra_fields_and_enforce_bounds() -> None:
    with pytest.raises(ValidationError):
        make_verdict(unexpected_field="nope")

    with pytest.raises(ValidationError):
        make_verdict(confidence=1.5)

    with pytest.raises(ValidationError):
        ResearchFrame(
            query="q",
            is_debatable=True,
            pro_thesis="p",
            con_thesis="c",
            rubric_criteria=["only one"],
        )

    with pytest.raises(ValidationError):
        RubricScore(criterion="x", pro_score=11, con_score=5, rationale="r")


def test_config_defaults_and_secret_redaction() -> None:
    s = Settings(
        _env_file=None,
        nvidia_nim_api_key="super-secret-nim",
        openrouter_api_key="super-secret-or",
    )
    assert s.advocate_model == ADVOCATE_MODEL_ID
    assert s.skeptic_model == SKEPTIC_MODEL_ID
    assert s.framer_model == FRAMER_MODEL_ID
    assert s.judge_model == JUDGE_MODEL_ID
    assert s.nim_rpm_limit == 32
    assert s.max_agent_steps == 3
    assert s.max_retries == 3
    assert s.db_path == "evidencelens.db"
    assert "super-secret-nim" not in repr(s)
    assert "super-secret-or" not in repr(s)


def test_schema_boundary_and_whitespace_rules() -> None:
    # Whitespace-only threshold must not pass CONDITIONAL.
    with pytest.raises(ValidationError, match="CONDITIONAL"):
        make_verdict(
            outcome=VerdictOutcome.CONDITIONAL,
            conditional_thresholds=["", "   "],
        )

    assert make_verdict(
        outcome=VerdictOutcome.INSUFFICIENT_EVIDENCE,
        verified_primary_source_count=0,
    ).verified_primary_source_count == 0
    with pytest.raises(ValidationError, match="INSUFFICIENT_EVIDENCE"):
        make_verdict(
            outcome=VerdictOutcome.INSUFFICIENT_EVIDENCE,
            verified_primary_source_count=4,
        )

    for bad_conf in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            make_verdict(confidence=bad_conf)
    assert make_verdict(confidence=0.0).confidence == 0.0
    assert make_verdict(confidence=1.0).confidence == 1.0

    # ResearchFrame allows 3..5 criteria.
    assert len(
        ResearchFrame(
            query="q",
            is_debatable=False,
            pro_thesis="p",
            con_thesis="c",
            rubric_criteria=["a", "b", "c", "d", "e"],
        ).rubric_criteria
    ) == 5
    with pytest.raises(ValidationError):
        ResearchFrame(
            query="q",
            is_debatable=False,
            pro_thesis="p",
            con_thesis="c",
            rubric_criteria=["a", "b", "c", "d", "e", "f"],
        )

    # RubricScore bounds 1..10.
    assert RubricScore(criterion="x", pro_score=1, con_score=10, rationale="r").pro_score == 1
    with pytest.raises(ValidationError):
        RubricScore(criterion="x", pro_score=0, con_score=5, rationale="r")

    # ArgumentBrief literal side constraint.
    brief = ArgumentBrief(
        side="PRO",
        model_used=ADVOCATE_MODEL_ID,
        claims=[],
        strongest_point="Strong claim.",
        acknowledged_limitations=["Small sample."],
    )
    assert brief.side == "PRO"
    with pytest.raises(ValidationError):
        ArgumentBrief(
            side="MAYBE",  # type: ignore[arg-type]
            model_used=ADVOCATE_MODEL_ID,
            claims=[],
            strongest_point="p",
            acknowledged_limitations=[],
        )


# ---------------------------------------------------------------------------
# SQLite store
# ---------------------------------------------------------------------------


def test_storage_round_trip(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "test.db")
    store.init_db()
    store.create_run("run-1", "Is X true?", ResearchMode.STANDARD)

    frame = ResearchFrame(
        query="Is X true?",
        is_debatable=True,
        pro_thesis="X is true.",
        con_thesis="X is false.",
        rubric_criteria=["evidence", "logic", "sources"],
    )
    claim = EvidenceClaim(
        claim_id="c1",
        claim_text="X holds.",
        source_url="https://example.org/paper",
        exact_excerpt="We show X holds.",
        published_at="2025-01-01",
        retrieved_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        source_tier=SourceTier.TIER_1_PRIMARY,
    )
    assert claim.quote_verified is False

    store.save_stage_output(
        "run-1",
        "framer",
        frame,
        model_used="openrouter/deepseek/deepseek-v4.1-flash-1214",
        prompt_tokens=100,
        completion_tokens=50,
        latency_ms=123.4,
    )
    store.update_run_status("run-1", "completed")

    stages = store.get_run_stages("run-1")
    assert len(stages) == 1
    assert stages[0]["stage_name"] == "framer"
    assert stages[0]["payload"] == frame.model_dump(mode="json")
    assert stages[0]["prompt_tokens"] == 100
    assert stages[0]["completion_tokens"] == 50
    assert stages[0]["latency_ms"] == pytest.approx(123.4)

    with sqlite3.connect(tmp_path / "test.db") as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        status = conn.execute(
            "SELECT status FROM runs WHERE run_id = ?", ("run-1",)
        ).fetchone()[0]
        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    assert mode.lower() == "wal"
    assert status == "completed"
    # New raw connection defaults to OFF; the store sets it per connection.
    assert fk == 0

    with pytest.raises(sqlite3.IntegrityError):
        store.save_stage_output("missing-run", "framer", frame)

    with pytest.raises(KeyError):
        store.update_run_status("missing-run", "failed")


def test_storage_edge_cases_and_cascade(tmp_path) -> None:
    with pytest.raises(ValueError, match=":memory:"):
        EvidenceStore(":memory:")

    db_file = tmp_path / "nested" / "store.db"
    store = EvidenceStore(db_file)
    store.init_db()
    store.create_run("run-2", "Query?", "DEEP")

    brief = ArgumentBrief(
        side="CON",
        model_used=SKEPTIC_MODEL_ID,
        claims=[],
        strongest_point="Counterpoint.",
        acknowledged_limitations=[],
    )
    frame = ResearchFrame(
        query="Query?",
        is_debatable=True,
        pro_thesis="p",
        con_thesis="c",
        rubric_criteria=["a", "b", "c"],
    )
    store.save_stage_output("run-2", "framer", frame)
    store.save_stage_output("run-2", "skeptic", brief)

    stages = store.get_run_stages("run-2")
    assert [s["stage_name"] for s in stages] == ["framer", "skeptic"]
    assert stages[1]["model_used"] == SKEPTIC_MODEL_ID

    with pytest.raises(TypeError, match="BaseModel"):
        store.save_stage_output("run-2", "bad", {"not": "a model"})  # type: ignore[arg-type]

    # ON DELETE CASCADE removes child stages when run is deleted with FKs enabled.
    with sqlite3.connect(db_file) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("DELETE FROM runs WHERE run_id = ?", ("run-2",))
    assert store.get_run_stages("run-2") == []


# ---------------------------------------------------------------------------
# token bucket
# ---------------------------------------------------------------------------


async def test_token_bucket_spaces_concurrent_calls() -> None:
    rpm = 600  # interval = 0.1s
    bucket = AsyncTokenBucket(rpm)
    interval = 60.0 / rpm
    waits: list[float] = []
    stamps: list[float] = []

    async def worker() -> None:
        waits.append(await bucket.acquire())
        stamps.append(time.monotonic())

    started = time.monotonic()
    await asyncio.gather(*(worker() for _ in range(4)))
    elapsed = time.monotonic() - started

    waits.sort()
    stamps.sort()
    assert len(stamps) == 4
    # Scheduled wait times prove exact spacing even under coarse Windows timer ticks.
    assert waits[0] == 0.0
    for idx in range(1, 4):
        assert waits[idx] == pytest.approx(interval * idx, abs=0.025)
    assert elapsed >= interval * 3 - 0.05
    assert elapsed < 1.0


def test_token_bucket_rejects_non_positive_rpm() -> None:
    for bad in (0, -10):
        with pytest.raises(ValueError, match="positive"):
            AsyncTokenBucket(bad)


async def test_shared_nim_bucket_across_advocate_and_skeptic(monkeypatch) -> None:
    waits: list[float] = []
    roles_seen: list[str] = []

    async def fake_acompletion(**kwargs: Any):
        roles_seen.append(kwargs["model"])
        return fake_response('{"answer": "ok"}')

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    rpm = 600  # 0.1s interval shared across all nvidia_nim/ calls
    interval = 60.0 / rpm
    client = HybridLLMClient(make_settings(nim_rpm_limit=rpm))
    orig_acquire = client._nim_bucket.acquire

    async def spy_acquire() -> float:
        wait = await orig_acquire()
        waits.append(wait)
        return wait

    monkeypatch.setattr(client._nim_bucket, "acquire", spy_acquire)

    started = time.monotonic()
    await asyncio.gather(
        client.complete_structured("advocate", "s", "u", TinyAnswer),
        client.complete_structured("skeptic", "s", "u", TinyAnswer),
        client.complete_structured("advocate", "s", "u", TinyAnswer),
    )
    elapsed = time.monotonic() - started

    waits.sort()
    assert len(roles_seen) == 3
    assert set(roles_seen) == {ADVOCATE_MODEL_ID, SKEPTIC_MODEL_ID}
    assert waits[0] == 0.0
    assert waits[1] == pytest.approx(interval, abs=0.025)
    assert waits[2] == pytest.approx(interval * 2, abs=0.025)
    assert elapsed >= interval * 2 - 0.05


# ---------------------------------------------------------------------------
# HybridLLMClient
# ---------------------------------------------------------------------------


async def test_client_routing_and_nemotron_defaults(monkeypatch) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any):
        calls.append(kwargs)
        return fake_response('{"answer": "ok"}')

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())

    for role in ("advocate", "skeptic", "framer", "judge"):
        result, usage = await client.complete_structured(
            role, "system", "user", TinyAnswer
        )
        assert result.answer == "ok"
        assert isinstance(usage, LLMUsage)

    models = [call["model"] for call in calls]
    assert models == [
        "nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b",
        "nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b",
        "openrouter/deepseek/deepseek-v4.1-flash-1214",
        "openrouter/deepseek/deepseek-v4.1-flash-1214",
    ]

    # All calls set explicit max_tokens so reasoning tokens don't starve JSON.
    assert all(call["max_tokens"] == DEFAULT_MAX_TOKENS for call in calls)

    # Advocate (Nemotron 3.5 Lightning): thinking disabled.
    assert calls[0]["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }

    # Skeptic (Nemotron 3.5 Super VL): low reasoning effort.
    assert calls[1]["extra_body"] == {"reasoning_effort": "low"}

    # OpenRouter models: no NIM extra_body injection.
    assert "extra_body" not in calls[2]
    assert "extra_body" not in calls[3]

    with pytest.raises(ValueError):
        client.model_for_role("unknown-role")


async def test_openrouter_call_does_not_wait_on_nim_bucket(monkeypatch) -> None:
    async def fake_acompletion(**kwargs: Any):
        return fake_response('{"answer": "ok"}')

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    # 1 RPM would block a NIM call for 60s.
    client = HybridLLMClient(make_settings(nim_rpm_limit=1))

    started = time.monotonic()
    await client.complete_structured("framer", "s", "u", TinyAnswer)
    assert time.monotonic() - started < 0.5


async def test_nemotron_sampling_can_be_overridden(monkeypatch) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any):
        calls.append(kwargs)
        return fake_response('{"answer": "ok"}')

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())

    await client.complete_structured(
        "skeptic",
        "s",
        "u",
        TinyAnswer,
        sampling_overrides={"temperature": 0.2, "max_tokens": 1024},
    )
    assert calls[0]["temperature"] == 0.2
    assert calls[0]["max_tokens"] == 1024
    assert calls[0]["extra_body"] == {"reasoning_effort": "low"}


async def test_code_fences_are_stripped(monkeypatch) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any):
        calls.append(kwargs)
        return fake_response('```json\n{"answer": "fenced"}\n```')

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())

    result, _ = await client.complete_structured("framer", "s", "u", TinyAnswer)
    assert result.answer == "fenced"
    assert len(calls) == 1


async def test_429_retry_recovery(monkeypatch) -> None:
    calls: list[dict[str, Any]] = []

    class FakeRateLimitError(Exception):
        status_code = 429

    async def fake_acompletion(**kwargs: Any):
        calls.append(kwargs)
        if len(calls) == 1:
            raise FakeRateLimitError("rate limited")
        return fake_response('{"answer": "recovered"}', 7, 3)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings(max_retries=3), retry_base_delay=0.001)

    result, usage = await client.complete_structured(
        "advocate", "s", "u", TinyAnswer
    )
    assert result.answer == "recovered"
    assert len(calls) == 2
    assert usage.prompt_tokens == 7
    assert usage.completion_tokens == 3
    assert usage.latency_ms >= 0.0


async def test_non_retryable_error_is_not_retried(monkeypatch) -> None:
    calls = 0

    async def fake_acompletion(**kwargs: Any):
        nonlocal calls
        calls += 1
        raise ValueError("bad request")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings(max_retries=3), retry_base_delay=0.001)

    with pytest.raises(ValueError, match="bad request"):
        await client.complete_structured("framer", "s", "u", TinyAnswer)
    assert calls == 1


async def test_malformed_json_repair_succeeds(monkeypatch) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any):
        calls.append(kwargs)
        if len(calls) == 1:
            return fake_response("this is not json")
        return fake_response('{"answer": "repaired"}')

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())

    result, usage = await client.complete_structured(
        "framer", "system prompt", "user prompt", TinyAnswer
    )
    assert result.answer == "repaired"
    assert len(calls) == 2

    repair_messages = calls[1]["messages"]
    assert repair_messages[0]["role"] == "system"
    assert repair_messages[1]["role"] == "user"
    assert repair_messages[2] == {"role": "assistant", "content": "this is not json"}
    assert repair_messages[3]["role"] == "user"
    assert "Error:" in repair_messages[3]["content"]

    # Tokens accumulate across both calls.
    assert usage.prompt_tokens == 20
    assert usage.completion_tokens == 10


async def test_malformed_json_fails_after_one_repair(monkeypatch) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any):
        calls.append(kwargs)
        return fake_response("still not json")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())

    with pytest.raises(LLMResponseValidationError):
        await client.complete_structured("judge", "s", "u", TinyAnswer)
    assert len(calls) == 2


def test_api_keys_are_passed_from_settings() -> None:
    settings = make_settings(
        nvidia_nim_api_key="test-nim-key",
        openrouter_api_key="test-or-key",
    )
    client = HybridLLMClient(settings)

    nim_kwargs = client._provider_kwargs(ADVOCATE_MODEL_ID)
    or_kwargs = client._provider_kwargs(
        "openrouter/deepseek/deepseek-v4.1-flash-1214"
    )
    assert nim_kwargs["api_key"] == "test-nim-key"
    assert or_kwargs["api_key"] == "test-or-key"


def test_is_retryable_precision() -> None:
    class HttpErr(Exception):
        def __init__(self, msg: str, status_code: int | None = None) -> None:
            super().__init__(msg)
            self.status_code = status_code

    assert _is_retryable(HttpErr("too many", status_code=429)) is True
    assert _is_retryable(HttpErr("bad gateway", status_code=502)) is True
    assert _is_retryable(HttpErr("unavailable", status_code=503)) is True
    assert _is_retryable(HttpErr("gateway timeout", status_code=504)) is True
    assert _is_retryable(HttpErr("HTTP 429 from upstream")) is True
    assert _is_retryable(ConnectionError("dropped")) is True
    assert _is_retryable(TimeoutError("timed out")) is True

    # Non-retryable status codes or incidental digits must NOT retry.
    assert _is_retryable(HttpErr("invalid max_tokens 429", status_code=400)) is False
    assert _is_retryable(HttpErr("bad key", status_code=401)) is False
    assert _is_retryable(RuntimeError("row 42900 missing")) is False


async def test_retry_exhaustion_stops_after_max_retries(monkeypatch) -> None:
    calls = 0

    class Always429(Exception):
        status_code = 429

    async def fake_acompletion(**kwargs: Any):
        nonlocal calls
        calls += 1
        raise Always429("still limited")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings(max_retries=2), retry_base_delay=0.001)

    with pytest.raises(Always429):
        await client.complete_structured("advocate", "s", "u", TinyAnswer)
    assert calls == 3


async def test_code_fence_variants_and_embedded_backticks(monkeypatch) -> None:
    outputs = [
        'Here is your JSON:\n```json\n{"answer": "with prose"}\n```\nDone.',
        '```\n{"answer": "no lang"}\n```',
        '```json\n{"answer": "contains ```triple``` ticks"}\n```',
    ]
    idx = 0

    async def fake_acompletion(**kwargs: Any):
        nonlocal idx
        resp = fake_response(outputs[idx])
        idx += 1
        return resp

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())

    assert (await client.complete_structured("framer", "s", "u", TinyAnswer))[0].answer == "with prose"
    assert (await client.complete_structured("framer", "s", "u", TinyAnswer))[0].answer == "no lang"
    assert (await client.complete_structured("framer", "s", "u", TinyAnswer))[0].answer == "contains ```triple``` ticks"


async def test_dict_response_and_empty_choices_repair(monkeypatch) -> None:
    calls = 0

    async def fake_acompletion(**kwargs: Any):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"choices": []}
        return {"choices": [{"message": {"content": '{"answer": "ok"}'}}]}

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())

    result, usage = await client.complete_structured("judge", "s", "u", TinyAnswer)
    assert result.answer == "ok"
    assert calls == 2
    assert usage.prompt_tokens == 0
    assert usage.completion_tokens == 0


async def test_schema_validator_failure_triggers_single_repair(monkeypatch) -> None:
    bad_verdict = (
        '{"outcome":"CONDITIONAL","verified_primary_source_count":3,'
        '"winning_side_summary":"depends","rubric_scores":[],'
        '"conditional_thresholds":[],"rejected_claims":[],"open_gaps":[],'
        '"confidence":0.5}'
    )
    good_verdict = (
        '{"outcome":"CONDITIONAL","verified_primary_source_count":3,'
        '"winning_side_summary":"depends","rubric_scores":[],'
        '"conditional_thresholds":["Latency < 100ms"],"rejected_claims":[],'
        '"open_gaps":[],"confidence":0.5}'
    )
    calls: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any):
        calls.append(kwargs)
        return fake_response(bad_verdict if len(calls) == 1 else good_verdict)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())

    verdict, _ = await client.complete_structured("judge", "s", "u", JudgeVerdict)
    assert verdict.outcome == VerdictOutcome.CONDITIONAL
    assert verdict.conditional_thresholds == ["Latency < 100ms"]
    assert len(calls) == 2
    assert "CONDITIONAL" in calls[1]["messages"][3]["content"]


def test_provider_kwargs_base_and_empty_secret() -> None:
    settings = make_settings(
        nvidia_nim_api_key="",
        nvidia_nim_api_base="https://nim.example/v1",
        openrouter_api_base="https://or.example/v1",
    )
    client = HybridLLMClient(settings)
    nim_kwargs = client._provider_kwargs(ADVOCATE_MODEL_ID)
    or_kwargs = client._provider_kwargs(FRAMER_MODEL_ID)
    assert "api_key" not in nim_kwargs
    assert nim_kwargs["api_base"] == "https://nim.example/v1"
    assert or_kwargs["api_base"] == "https://or.example/v1"
    assert client._provider_kwargs("other/model") == {}


async def test_truncated_response_is_retried_and_raises_on_exhaustion(monkeypatch) -> None:
    truncated = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="length",
                message=SimpleNamespace(content=None),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=8),
    )
    calls = 0

    async def recover(**kwargs: Any):
        nonlocal calls
        calls += 1
        return truncated if calls == 1 else fake_response('{"answer": "ok"}')

    monkeypatch.setattr(litellm, "acompletion", recover)
    client = HybridLLMClient(make_settings(max_retries=2), retry_base_delay=0.001)

    result, _ = await client.complete_structured("skeptic", "s", "u", TinyAnswer)
    assert result.answer == "ok"
    assert calls == 2

    calls = 0

    async def always_truncated(**kwargs: Any):
        nonlocal calls
        calls += 1
        return truncated

    monkeypatch.setattr(litellm, "acompletion", always_truncated)
    client = HybridLLMClient(make_settings(max_retries=1), retry_base_delay=0.001)

    with pytest.raises(LLMTruncationError, match="length"):
        await client.complete_structured("skeptic", "s", "u", TinyAnswer)
    assert calls == 2
