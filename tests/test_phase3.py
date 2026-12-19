"""Offline Phase 3 tests. No live network, DNS, or LLM calls are made."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import litellm
import pytest
from pydantic import ValidationError

import evidencelens.tools.web as web_module
from evidencelens.config import (
    ADVOCATE_MODEL_ID,
    FRAMER_MODEL_ID,
    SKEPTIC_MODEL_ID,
    Settings,
)
from evidencelens.evidence_gate import (
    DroppedClaim,
    EvidenceGateResult,
    GatedBrief,
    classify_source_tier,
    gate_brief,
    normalize_text,
    normalize_url,
    run_evidence_gate,
    verify_excerpt,
)
from evidencelens.framer import frame_query
from evidencelens.llm_client import HybridLLMClient, LLMUsage
from evidencelens.pipeline import (
    FastPathResult,
    Stage3PipelineResult,
    run_research_pipeline,
)
from evidencelens.schemas import (
    ArgumentBrief,
    EvidenceClaim,
    ResearchFrame,
    ResearchMode,
    SourceTier,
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


def brief_with_claim(
    *, side: str, model_used: str, url: str, excerpt: str
) -> ArgumentBrief:
    return ArgumentBrief(
        side=side,  # type: ignore[arg-type]
        model_used=model_used,
        claims=[
            EvidenceClaim(
                claim_id=f"{side.lower()}-c1",
                claim_text="Claim from fetched page.",
                source_url=url,
                exact_excerpt=excerpt,
                published_at="2025-01-01",
                retrieved_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                source_tier=SourceTier.TIER_1_PRIMARY,
                quote_verified=True,
            )
        ],
        strongest_point="Strongest point.",
        acknowledged_limitations=["Limited evidence."],
    )


def brief_payload(
    *, side: str, model_used: str, url: str, excerpt: str
) -> str:
    return brief_with_claim(
        side=side, model_used=model_used, url=url, excerpt=excerpt
    ).model_dump_json()


def make_page(
    *,
    url: str,
    text: str,
    final_url: str | None = None,
    published_at: str | None = "2025-02-03",
) -> FetchedPage:
    return FetchedPage(
        url=url,
        final_url=final_url or url,
        title="Title",
        text=text,
        published_at=published_at,
        retrieved_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        char_count=len(text),
        truncated=False,
    )


def make_claim(
    *,
    claim_id: str = "c1",
    source_url: str,
    excerpt: str,
    tier: SourceTier = SourceTier.TIER_1_PRIMARY,
    verified: bool = False,
    published_at: str | None = None,
) -> EvidenceClaim:
    return EvidenceClaim(
        claim_id=claim_id,
        claim_text="Claim text.",
        source_url=source_url,
        exact_excerpt=excerpt,
        published_at=published_at,
        retrieved_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        source_tier=tier,
        quote_verified=verified,
    )


def make_brief(
    *,
    side: str = "PRO",
    model_used: str = ADVOCATE_MODEL_ID,
    claims: list[EvidenceClaim] | None = None,
) -> ArgumentBrief:
    return ArgumentBrief(
        side=side,  # type: ignore[arg-type]
        model_used=model_used,
        claims=claims or [],
        strongest_point="Strongest point.",
        acknowledged_limitations=["Limitations."],
    )


def run_status(db_path: Any, run_id: str) -> str:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT status FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
    assert row is not None
    return str(row[0])


# ---------------------------------------------------------------------------
# Stage 1: framer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("debatable", [True, False])
async def test_frame_query_debatable_and_non_debatable(
    monkeypatch, debatable: bool
) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any):
        calls.append(kwargs)
        return structured_response(frame_json(debatable=debatable), 40, 20)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())

    frame, usage = await frame_query("  Does parallelism help?  ", client)

    assert isinstance(frame, ResearchFrame)
    assert frame.query == "Does parallelism help?"
    assert frame.is_debatable is debatable
    assert len(frame.rubric_criteria) == 3
    assert isinstance(usage, LLMUsage)
    assert usage.model == FRAMER_MODEL_ID
    assert usage.prompt_tokens == 40
    assert usage.completion_tokens == 20
    assert len(calls) == 1
    assert calls[0]["model"] == FRAMER_MODEL_ID
    assert "Does parallelism help?" in calls[0]["messages"][1]["content"]
    assert "is_debatable=false" in calls[0]["messages"][0]["content"]
    assert "is_debatable=true" in calls[0]["messages"][0]["content"]


async def test_frame_query_rejects_empty_and_whitespace(monkeypatch) -> None:
    calls = 0

    async def fake_acompletion(**kwargs: Any):
        nonlocal calls
        calls += 1
        return structured_response(frame_json())

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())

    for empty in ("", "   ", "\n\t"):
        with pytest.raises(ValueError, match="non-empty"):
            await frame_query(empty, client)
    assert calls == 0


async def test_frame_query_persists_framer_stage(
    monkeypatch, tmp_path
) -> None:
    async def fake_acompletion(**kwargs: Any):
        return structured_response(frame_json(debatable=True), 33, 17)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())
    store = EvidenceStore(tmp_path / "framer.db")
    store.init_db()
    store.create_run("run-frame", "Does it work?", ResearchMode.STANDARD)

    frame, usage = await frame_query(
        "Does it work?",
        client,
        storage=store,
        run_id="run-frame",
    )

    stages = store.get_run_stages("run-frame")
    assert len(stages) == 1
    assert stages[0]["stage_name"] == "framer"
    assert stages[0]["payload"] == frame.model_dump(mode="json")
    assert stages[0]["model_used"] == FRAMER_MODEL_ID
    assert stages[0]["prompt_tokens"] == 33
    assert stages[0]["completion_tokens"] == 17
    assert stages[0]["latency_ms"] == pytest.approx(usage.latency_ms)


# ---------------------------------------------------------------------------
# Stage 3: evidence gate helpers
# ---------------------------------------------------------------------------


def test_normalize_url() -> None:
    assert (
        normalize_url(
            "HTTPS://Example.COM/Path/?b=2&utm_source=x&a=1"
            "&fbclid=z&gclid=g&ref=r&source=s#frag"
        )
        == "https://example.com/Path?a=1&b=2"
    )
    assert normalize_url("https://example.com/") == "https://example.com"
    assert normalize_url("http://example.com:8080/a/") == "http://example.com:8080/a"
    assert normalize_url("https://example.com") == "https://example.com"
    assert (
        normalize_url("https://example.com/x?utm_medium=email&utm_campaign=c")
        == "https://example.com/x"
    )
    assert normalize_url("https://example.com/x?b=2&a=1") == normalize_url(
        "https://example.com/x?a=1&b=2#section"
    )
    assert normalize_url("https://docs.python.org:443/3/") == "https://docs.python.org/3"
    assert normalize_url("http://example.com:80/") == "http://example.com"
    assert normalize_url("http://[::1]:8080/a/") == "http://[::1]:8080/a"
    assert normalize_url("https://[2001:DB8::1]/") == "https://[2001:db8::1]"

    for bad in (
        "",
        "   ",
        "ftp://example.com/file",
        "not-a-url",
        "https://",
        "https://example.com:abc/",
        "/relative/path",
        "mailto:user@example.com",
    ):
        with pytest.raises(ValueError):
            normalize_url(bad)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://docs.python.org/3/", SourceTier.TIER_1_PRIMARY),
        ("https://developer.mozilla.org/en-US/", SourceTier.TIER_1_PRIMARY),
        ("https://learn.microsoft.com/azure/", SourceTier.TIER_1_PRIMARY),
        ("https://foo.readthedocs.io/en/latest/", SourceTier.TIER_1_PRIMARY),
        ("https://github.com/org/repo", SourceTier.TIER_1_PRIMARY),
        ("https://peps.python.org/pep-0008/", SourceTier.TIER_1_PRIMARY),
        ("https://www.rfc-editor.org/rfc/rfc9110", SourceTier.TIER_1_PRIMARY),
        ("https://kubernetes.io/docs/", SourceTier.TIER_1_PRIMARY),
        ("https://www.whitehouse.gov/report", SourceTier.TIER_1_PRIMARY),
        ("https://cs.mit.edu/paper", SourceTier.TIER_1_PRIMARY),
        ("https://engineering.fb.com/post", SourceTier.TIER_2_INDEPENDENT),
        ("https://blog.cloudflare.com/post", SourceTier.TIER_2_INDEPENDENT),
        ("https://lwn.net/Articles/1/", SourceTier.TIER_2_INDEPENDENT),
        ("https://martinfowler.com/articles/", SourceTier.TIER_2_INDEPENDENT),
        ("https://arxiv.org/abs/1234.5678", SourceTier.TIER_2_INDEPENDENT),
        ("https://cloudflare.com/learning", SourceTier.TIER_2_INDEPENDENT),
        ("https://huggingface.co/model", SourceTier.TIER_2_INDEPENDENT),
        ("https://www.reddit.com/r/python", SourceTier.TIER_3_SECONDARY),
        ("https://news.ycombinator.com/item", SourceTier.TIER_3_SECONDARY),
        ("https://stackoverflow.com/questions/1", SourceTier.TIER_3_SECONDARY),
        ("https://medium.com/@author/post", SourceTier.TIER_3_SECONDARY),
        ("https://en.wikipedia.org/wiki/X", SourceTier.TIER_3_SECONDARY),
        ("https://x.com/user/status/1", SourceTier.TIER_3_SECONDARY),
        ("https://unknown.example.org/page", SourceTier.TIER_3_SECONDARY),
        ("https://notgithub.com/org/repo", SourceTier.TIER_3_SECONDARY),
        ("https://evil-docs.com/guide", SourceTier.TIER_3_SECONDARY),
        ("not-a-url", SourceTier.TIER_3_SECONDARY),
        ("", SourceTier.TIER_3_SECONDARY),
    ],
)
def test_classify_source_tier(url: str, expected: SourceTier) -> None:
    assert classify_source_tier(url) == expected


def test_normalize_text_and_verify_excerpt() -> None:
    assert normalize_text("  Hello\u2014\u201cWorld\u201d\n\tIt\u2019s   OK  ") == (
        'hello-"world" it\'s ok'
    )

    page = (
        "The docs say \u201cfast startup\u201d \u2014 and that matters.\n"
        "More text follows here."
    )
    assert verify_excerpt("the docs say \"fast   startup\" - and", page)
    assert verify_excerpt("FAST STARTUP", page) is False  # too short (<15)
    assert verify_excerpt("this quote is not in the page text", page) is False
    assert verify_excerpt("x" * 20, page) is False
    assert verify_excerpt("", page) is False


# ---------------------------------------------------------------------------
# Stage 3: gate_brief / run_evidence_gate
# ---------------------------------------------------------------------------


def test_gate_brief_rules_and_forged_fields() -> None:
    redirect_source = "https://docs.example.org/old-page?utm_source=news"
    final_page = "https://docs.example.org/new-page"
    page = make_page(
        url=redirect_source,
        final_url=final_page,
        text="Verified text: parallelism cuts latency by forty percent.",
        published_at="2025-05-06",
    )
    reddit_url = "https://www.reddit.com/r/python/comments/1"
    reddit_page = make_page(
        url=reddit_url,
        text="Forum text: switching frameworks improved our test speed a lot.",
    )
    fetched_pages = {
        redirect_source: page,
        reddit_url: reddit_page,
    }

    claims = [
        # Valid claim via redirect alias, forged tier and quote_verified set.
        make_claim(
            claim_id="ok-redirect",
            source_url=redirect_source + "#section",
            excerpt="parallelism cuts latency by forty percent",
            tier=SourceTier.TIER_3_SECONDARY,
            verified=False,
        ),
        # Valid claim with forged primary tier on Reddit.
        make_claim(
            claim_id="ok-reddit",
            source_url=reddit_url,
            excerpt="switching frameworks improved our test speed",
            tier=SourceTier.TIER_1_PRIMARY,
            verified=False,
            published_at="2024-09-09",
        ),
        # Duplicate of the redirected claim (same canonical URL + excerpt).
        make_claim(
            claim_id="dup",
            source_url=final_page,
            excerpt="parallelism cuts latency by forty percent",
        ),
        make_claim(
            claim_id="invalid",
            source_url="ftp://bad.example/file",
            excerpt="some excerpt long enough to pass",
        ),
        make_claim(
            claim_id="not-fetched",
            source_url="https://example.org/never-fetched",
            excerpt="some excerpt long enough to pass",
        ),
        make_claim(
            claim_id="too-short",
            source_url=final_page,
            excerpt="short quote",
        ),
        make_claim(
            claim_id="not-found",
            source_url=final_page,
            excerpt="this sentence does not appear on the page",
            verified=True,
        ),
    ]
    brief = make_brief(side="PRO", claims=claims)

    gated = gate_brief(brief, fetched_pages)

    assert isinstance(gated, GatedBrief)
    assert gated.side == "PRO"
    assert gated.model_used == ADVOCATE_MODEL_ID
    assert gated.strongest_point == "Strongest point."
    assert gated.acknowledged_limitations == ["Limitations."]

    verified_by_id = {
        claim.claim_id: claim for claim in gated.verified_claims
    }
    assert list(verified_by_id) == ["ok-redirect", "ok-reddit"]

    redirected = verified_by_id["ok-redirect"]
    assert redirected.source_url == final_page
    assert redirected.quote_verified is True
    assert redirected.source_tier == SourceTier.TIER_1_PRIMARY
    assert redirected.published_at == "2025-05-06"

    reddit = verified_by_id["ok-reddit"]
    assert reddit.quote_verified is True
    # LLM-forged TIER_1_PRIMARY is overridden to the real tier.
    assert reddit.source_tier == SourceTier.TIER_3_SECONDARY
    # Existing claim published_at wins over page published_at.
    assert reddit.published_at == "2024-09-09"

    reasons = {d.claim_id: d.reason for d in gated.dropped_claims}
    assert reasons == {
        "dup": "duplicate_claim",
        "invalid": "invalid_url",
        "not-fetched": "page_not_fetched",
        "too-short": "excerpt_too_short",
        "not-found": "excerpt_not_found",
    }
    assert all(d.side == "PRO" for d in gated.dropped_claims)


def test_gate_brief_forged_quote_verified_never_survives_without_match() -> None:
    url = "https://docs.example.org/page"
    page = make_page(
        url=url, text="Real page text that contains a genuine statement."
    )
    forged = make_claim(
        claim_id="forged",
        source_url=url,
        excerpt="Fabricated sentence claimed as a quote here",
        tier=SourceTier.TIER_1_PRIMARY,
        verified=True,
    )
    gated = gate_brief(make_brief(claims=[forged]), {url: page})
    assert gated.verified_claims == []
    assert gated.dropped_claims == [
        DroppedClaim(
            side="PRO",
            claim_id="forged",
            source_url=url,
            reason="excerpt_not_found",
        )
    ]


def test_gate_brief_edge_cases_con_fallback_and_normalized_dedup() -> None:
    url = "https://docs.example.org/fallback"
    page = make_page(
        url=url,
        final_url="not-a-valid-url",
        text="Docs say \u201calpha beta gamma delta\u201d clearly.",
    )
    claims = [
        # 15+ chars raw, but only 11 chars after collapsing whitespace.
        make_claim(claim_id="ws-short", source_url=url, excerpt="a  b  c  d  e  f"),
        make_claim(
            claim_id="ok-1",
            source_url=url,
            excerpt="docs say \u201calpha beta gamma delta\u201d",
        ),
        # Same quote after curly-quote, whitespace, and case normalization.
        make_claim(
            claim_id="dup-norm",
            source_url=url,
            excerpt='DOCS SAY "alpha   beta gamma delta"',
        ),
    ]
    con = make_brief(side="CON", model_used=SKEPTIC_MODEL_ID, claims=claims)
    result = run_evidence_gate(make_brief(side="PRO"), con, {url: page})

    assert [c.claim_id for c in result.con_brief.verified_claims] == ["ok-1"]
    assert result.con_brief.verified_claims[0].source_url == url
    assert result.con_brief.verified_claims[0].source_tier == SourceTier.TIER_1_PRIMARY
    assert result.unique_verified_urls == [normalize_url(url)]
    assert result.verified_primary_source_count == 1
    assert {d.claim_id: (d.side, d.reason) for d in result.con_brief.dropped_claims} == {
        "ws-short": ("CON", "excerpt_too_short"),
        "dup-norm": ("CON", "duplicate_claim"),
    }


def test_run_evidence_gate_counts_shared_urls_and_primary_sources() -> None:
    primary_url = "https://docs.example.org/guide"
    shared_url = "https://docs.example.org/shared/"
    blog_url = "https://blog.example.org/post"
    pages = {
        primary_url: make_page(
            url=primary_url,
            text="Primary documentation states that the queue is exactly-once.",
        ),
        shared_url: make_page(
            url=shared_url,
            text="Shared docs explain that batching lowers per-item cost.",
        ),
        blog_url: make_page(
            url=blog_url,
            text="The engineering blog reports that teams saw a twofold gain.",
        ),
    }
    pro = make_brief(
        side="PRO",
        claims=[
            make_claim(
                claim_id="p1",
                source_url=primary_url,
                excerpt="the queue is exactly-once",
            ),
            make_claim(
                claim_id="p2",
                source_url=shared_url + "?utm_source=x",
                excerpt="batching lowers per-item cost",
            ),
            make_claim(
                claim_id="p3",
                source_url=blog_url,
                excerpt="teams saw a twofold gain",
            ),
        ],
    )
    con = make_brief(
        side="CON",
        model_used=SKEPTIC_MODEL_ID,
        claims=[
            make_claim(
                claim_id="c1",
                source_url=shared_url,
                excerpt="batching lowers per-item cost",
            ),
            make_claim(
                claim_id="c2",
                source_url="https://example.org/not-fetched",
                excerpt="some excerpt long enough here",
            ),
        ],
    )

    result = run_evidence_gate(pro, con, pages)

    assert isinstance(result, EvidenceGateResult)
    # Shared URL is counted once across both sides.
    assert result.unique_verified_urls == [
        normalize_url(primary_url),
        normalize_url(shared_url),
        normalize_url(blog_url),
    ]
    # Primary docs (two unique URLs) are Tier 1; blog is Tier 2.
    assert result.verified_primary_source_count == 2
    assert result.total_claims_submitted == 5
    assert result.total_claims_verified == 4
    assert result.total_claims_dropped == 1
    assert result.pro_brief.side == "PRO"
    assert result.con_brief.side == "CON"


# ---------------------------------------------------------------------------
# Pipeline: shared fakes
# ---------------------------------------------------------------------------


def install_pipeline_fake(
    monkeypatch: pytest.MonkeyPatch,
    *,
    debatable: bool = True,
    fail_models: set[str] | None = None,
    use_barrier: bool = True,
) -> dict[str, Any]:
    failures = fail_models or set()
    state: dict[str, Any] = {
        "models": [],
        "tool_messages": [],
        "structured_calls": [],
        "per_model": {},
        "arrived": 0,
        "both": asyncio.Event(),
    }

    async def fake_acompletion(**kwargs: Any):
        model = kwargs["model"]
        state["models"].append(model)
        if "tools" in kwargs:
            if model in failures:
                raise RuntimeError(f"{model} failed")
            count = state["per_model"].get(model, 0)
            state["per_model"][model] = count + 1
            state["tool_messages"].append(list(kwargs["messages"]))
            if count == 0:
                if use_barrier:
                    state["arrived"] += 1
                    if state["arrived"] == 2:
                        state["both"].set()
                    await asyncio.wait_for(state["both"].wait(), timeout=3.0)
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

        state["structured_calls"].append(kwargs)
        if model == FRAMER_MODEL_ID:
            return structured_response(frame_json(debatable=debatable), 40, 20)
        if model == ADVOCATE_MODEL_ID:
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
        if model == SKEPTIC_MODEL_ID:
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
        raise AssertionError(f"Unexpected model {model!r}")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    return state


def make_client_and_toolkit(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[HybridLLMClient, WebToolkit]:
    patch_trafilatura(monkeypatch)
    settings = make_settings()
    client = HybridLLMClient(settings)
    http = FakeHTTPClient()
    toolkit = WebToolkit(
        settings,
        http_client=http,  # type: ignore[arg-type]
        resolver=lambda host: FAKE_PUBLIC_IP,
    )
    return client, toolkit


# ---------------------------------------------------------------------------
# Pipeline: DEBATE happy path
# ---------------------------------------------------------------------------


async def test_pipeline_debate_happy_path_parallel_and_storage(
    monkeypatch, tmp_path
) -> None:
    state = install_pipeline_fake(monkeypatch, debatable=True, use_barrier=True)
    client, toolkit = make_client_and_toolkit(monkeypatch)
    nim_acquires = 0
    original_acquire = client._nim_bucket.acquire

    async def spy_acquire() -> float:
        nonlocal nim_acquires
        nim_acquires += 1
        return await original_acquire()

    monkeypatch.setattr(client._nim_bucket, "acquire", spy_acquire)

    store = EvidenceStore(tmp_path / "phase3.db")
    store.init_db()

    result = await run_research_pipeline(
        "  Does parallel research improve quality?  ",
        mode=ResearchMode.STANDARD,
        client=client,
        toolkit=toolkit,
        storage=store,
    )

    assert isinstance(result, Stage3PipelineResult)
    assert result.path == "DEBATE"
    assert result.mode == ResearchMode.STANDARD
    assert result.frame.query == "Does parallel research improve quality?"
    assert result.frame.is_debatable is True
    assert result.fast_result is None
    assert result.pro_error is None
    assert result.con_error is None
    assert result.gate_result is not None
    gate = result.gate_result
    assert gate.pro_brief.side == "PRO"
    assert gate.con_brief.side == "CON"
    assert [c.exact_excerpt for c in gate.pro_brief.verified_claims] == [PRO_TEXT]
    assert [c.exact_excerpt for c in gate.con_brief.verified_claims] == [CON_TEXT]
    assert all(c.quote_verified for c in gate.pro_brief.verified_claims)
    assert all(c.quote_verified for c in gate.con_brief.verified_claims)
    assert gate.pro_brief.verified_claims[0].source_tier == SourceTier.TIER_1_PRIMARY
    assert gate.con_brief.verified_claims[0].source_tier == SourceTier.TIER_2_INDEPENDENT
    assert gate.unique_verified_urls == [
        normalize_url(PRO_URL),
        normalize_url(CON_URL),
    ]
    assert gate.verified_primary_source_count == 1
    assert gate.total_claims_submitted == 2
    assert gate.total_claims_verified == 2
    assert gate.total_claims_dropped == 0

    # Concurrent execution: both agents were inside the barrier at once.
    assert state["both"].is_set()
    assert state["arrived"] == 2
    assert ADVOCATE_MODEL_ID in state["models"]
    assert SKEPTIC_MODEL_ID in state["models"]
    # Both agents shared the exact same client / NIM bucket:
    # 3 NIM calls per side (2 tool turns + 1 structured final).
    assert nim_acquires == 6

    # Prompt rule is present for the agents.
    advocate_finalization = [
        call
        for call in state["structured_calls"]
        if call["model"] == ADVOCATE_MODEL_ID
    ]
    assert len(advocate_finalization) == 1
    assert "fetch_page" in advocate_finalization[0]["messages"][0]["content"]
    assert "fetch_page" in state["tool_messages"][0][1]["content"]

    # Usage totals: framer 40/20 + pro 50/25 + con 50/25.
    assert result.total_usage.prompt_tokens == 140
    assert result.total_usage.completion_tokens == 70
    assert result.total_usage.model == FRAMER_MODEL_ID
    assert result.total_usage.latency_ms >= 0.0

    # SQLite persistence.
    stages = store.get_run_stages(result.run_id)
    names = [stage["stage_name"] for stage in stages]
    assert names[0] == "framer"
    assert names[-1] == "evidence_gate"
    assert set(names[1:-1]) == {"agent_advocate", "agent_skeptic"}
    assert len(stages) == 4
    assert stages[0]["payload"] == result.frame.model_dump(mode="json")
    assert stages[-1]["payload"] == gate.model_dump(mode="json")
    assert run_status(tmp_path / "phase3.db", result.run_id) == "gated"


# ---------------------------------------------------------------------------
# Pipeline: FAST path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "debatable"),
    [
        (ResearchMode.STANDARD, False),
        (ResearchMode.QUICK, True),
    ],
)
async def test_pipeline_fast_path_never_invokes_skeptic(
    monkeypatch, tmp_path, mode: ResearchMode, debatable: bool
) -> None:
    state = install_pipeline_fake(
        monkeypatch, debatable=debatable, use_barrier=False
    )
    client, toolkit = make_client_and_toolkit(monkeypatch)
    store = EvidenceStore(tmp_path / "fast.db")
    store.init_db()

    result = await run_research_pipeline(
        "Does Python 3.10 support match?",
        mode=mode,
        client=client,
        toolkit=toolkit,
        storage=store,
    )

    assert result.path == "FAST"
    assert result.mode == mode
    assert result.frame.is_debatable is debatable
    assert result.gate_result is None
    assert result.fast_result is not None
    assert isinstance(result.fast_result, FastPathResult)
    assert result.fast_result.query == "Does Python 3.10 support match?"
    assert result.fast_result.brief.side == "PRO"
    assert len(result.fast_result.brief.verified_claims) == 1
    assert result.fast_result.brief.verified_claims[0].quote_verified is True
    assert result.fast_result.total_usage.prompt_tokens == 90
    assert result.fast_result.total_usage.completion_tokens == 45
    assert result.total_usage.prompt_tokens == 90
    assert result.total_usage.completion_tokens == 45

    # Skeptic role is never invoked in FAST path.
    assert SKEPTIC_MODEL_ID not in state["models"]
    assert state["per_model"].get(SKEPTIC_MODEL_ID, 0) == 0
    # Fast path caps the agent at 2 steps.
    assert state["per_model"][ADVOCATE_MODEL_ID] == 2

    stages = store.get_run_stages(result.run_id)
    assert [stage["stage_name"] for stage in stages] == [
        "framer",
        "agent_advocate",
        "fast_path",
    ]
    assert stages[-1]["payload"] == result.fast_result.model_dump(mode="json")
    assert run_status(tmp_path / "fast.db", result.run_id) == "fast_completed"


# ---------------------------------------------------------------------------
# Pipeline: partial and dual failure
# ---------------------------------------------------------------------------


async def test_pipeline_partial_failure_keeps_surviving_side(
    monkeypatch, tmp_path
) -> None:
    state = install_pipeline_fake(
        monkeypatch,
        debatable=True,
        fail_models={SKEPTIC_MODEL_ID},
        use_barrier=False,
    )
    client, toolkit = make_client_and_toolkit(monkeypatch)
    store = EvidenceStore(tmp_path / "partial.db")
    store.init_db()

    result = await run_research_pipeline(
        "Does caching help?",
        mode=ResearchMode.STANDARD,
        client=client,
        toolkit=toolkit,
        storage=store,
    )

    assert result.path == "DEBATE"
    assert result.pro_error is None
    assert result.con_error == f"RuntimeError: {SKEPTIC_MODEL_ID} failed"
    assert result.gate_result is not None
    gate = result.gate_result
    assert len(gate.pro_brief.verified_claims) == 1
    assert gate.pro_brief.verified_claims[0].quote_verified is True
    assert gate.con_brief.side == "CON"
    assert gate.con_brief.verified_claims == []
    assert gate.con_brief.dropped_claims == []
    assert gate.unique_verified_urls == [normalize_url(PRO_URL)]
    assert gate.verified_primary_source_count == 1
    assert gate.total_claims_submitted == 1
    assert gate.total_claims_verified == 1
    assert gate.total_claims_dropped == 0

    # Usage excludes the failed side: framer 40/20 + advocate 50/25.
    assert result.total_usage.prompt_tokens == 90
    assert result.total_usage.completion_tokens == 45
    assert SKEPTIC_MODEL_ID in state["models"]
    assert run_status(tmp_path / "partial.db", result.run_id) == "gated"


async def test_pipeline_dual_failure_marks_failed_and_raises(
    monkeypatch, tmp_path
) -> None:
    install_pipeline_fake(
        monkeypatch,
        debatable=True,
        fail_models={ADVOCATE_MODEL_ID, SKEPTIC_MODEL_ID},
        use_barrier=False,
    )
    client, toolkit = make_client_and_toolkit(monkeypatch)
    db_path = tmp_path / "dual.db"
    store = EvidenceStore(db_path)
    store.init_db()

    with pytest.raises(RuntimeError, match="Both research agents failed"):
        await run_research_pipeline(
            "Does caching help?",
            mode=ResearchMode.DEEP,
            client=client,
            toolkit=toolkit,
            storage=store,
        )

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT run_id, status FROM runs").fetchall()
    assert len(rows) == 1
    assert rows[0][1] == "failed"
    assert [
        stage["stage_name"] for stage in store.get_run_stages(rows[0][0])
    ] == ["framer"]


async def test_pipeline_pro_failure_keeps_con_side(monkeypatch, tmp_path) -> None:
    install_pipeline_fake(
        monkeypatch,
        debatable=True,
        fail_models={ADVOCATE_MODEL_ID},
        use_barrier=False,
    )
    client, toolkit = make_client_and_toolkit(monkeypatch)
    store = EvidenceStore(tmp_path / "pro_fail.db")
    store.init_db()

    result = await run_research_pipeline(
        "Does caching help?",
        mode=ResearchMode.STANDARD,
        client=client,
        toolkit=toolkit,
        storage=store,
    )

    assert result.pro_error == f"RuntimeError: {ADVOCATE_MODEL_ID} failed"
    assert result.con_error is None
    assert result.gate_result is not None
    assert result.gate_result.pro_brief.verified_claims == []
    assert [c.exact_excerpt for c in result.gate_result.con_brief.verified_claims] == [CON_TEXT]
    assert run_status(tmp_path / "pro_fail.db", result.run_id) == "gated"


@pytest.mark.parametrize("fail_model", [FRAMER_MODEL_ID, ADVOCATE_MODEL_ID])
async def test_pipeline_framer_and_fast_path_failure_marks_run_failed(
    monkeypatch, tmp_path, fail_model: str
) -> None:
    async def fake_acompletion(**kwargs: Any):
        model = kwargs["model"]
        if model == fail_model:
            raise RuntimeError(f"{model} boom")
        if model == FRAMER_MODEL_ID:
            return structured_response(frame_json(debatable=False), 40, 20)
        raise AssertionError(f"Unexpected model {model!r}")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client, toolkit = make_client_and_toolkit(monkeypatch)
    db_path = tmp_path / "stage_fail.db"
    store = EvidenceStore(db_path)
    store.init_db()

    with pytest.raises(RuntimeError, match="boom"):
        await run_research_pipeline(
            "What is Python?",
            mode=ResearchMode.STANDARD,
            client=client,
            toolkit=toolkit,
            storage=store,
        )

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT status FROM runs").fetchall()
    assert rows == [("failed",)]


async def test_pipeline_propagates_cancelled_error(monkeypatch) -> None:
    async def fake_acompletion(**kwargs: Any):
        model = kwargs["model"]
        if "tools" in kwargs:
            if model == ADVOCATE_MODEL_ID:
                raise asyncio.CancelledError()
            return make_tool_turn(tool_calls=None, content="Done.", finish_reason="stop")
        if model == FRAMER_MODEL_ID:
            return structured_response(frame_json(debatable=True), 10, 5)
        return structured_response(
            brief_payload(side="CON", model_used=SKEPTIC_MODEL_ID, url=CON_URL, excerpt=CON_TEXT),
            10,
            5,
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client, toolkit = make_client_and_toolkit(monkeypatch)

    with pytest.raises(asyncio.CancelledError):
        await run_research_pipeline(
            "Should we cancel?",
            mode=ResearchMode.STANDARD,
            client=client,
            toolkit=toolkit,
        )


async def test_pipeline_rejects_invalid_inputs_without_creating_run(
    monkeypatch, tmp_path
) -> None:
    client, toolkit = make_client_and_toolkit(monkeypatch)
    db_path = tmp_path / "invalid.db"
    store = EvidenceStore(db_path)
    store.init_db()

    with pytest.raises(ValueError, match="non-empty"):
        await run_research_pipeline("   ", client=client, toolkit=toolkit, storage=store)
    with pytest.raises(ValueError, match="max_steps"):
        await run_research_pipeline(
            "valid query", client=client, toolkit=toolkit, storage=store, max_steps=0
        )

    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone() == (0,)


# ---------------------------------------------------------------------------
# Strict models
# ---------------------------------------------------------------------------


def test_phase3_models_are_strict() -> None:
    with pytest.raises(ValidationError):
        DroppedClaim(
            side="PRO",
            claim_id="c1",
            source_url="https://example.org",
            reason="excerpt_not_found",
            extra="nope",  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        GatedBrief(
            side="PRO",
            model_used="m",
            verified_claims=[],
            dropped_claims=[],
            strongest_point="p",
            acknowledged_limitations=[],
            extra="nope",  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        FastPathResult(
            query="q",
            brief=GatedBrief(
                side="PRO",
                model_used="m",
                verified_claims=[],
                dropped_claims=[],
                strongest_point="p",
                acknowledged_limitations=[],
            ),
            total_usage=LLMUsage(model="m"),
            extra="nope",  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        Stage3PipelineResult(
            run_id="r",
            mode=ResearchMode.STANDARD,
            frame=ResearchFrame(
                query="q",
                is_debatable=True,
                pro_thesis="p",
                con_thesis="c",
                rubric_criteria=["a", "b", "c"],
            ),
            path="MAYBE",  # type: ignore[arg-type]
            total_usage=LLMUsage(model="m"),
        )
