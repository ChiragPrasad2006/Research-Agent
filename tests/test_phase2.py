"""Offline Phase 2 tests. No live network, DNS, or LLM calls are made."""

from __future__ import annotations

import json
from datetime import timezone
from types import SimpleNamespace
from typing import Any

import litellm
import pytest
from pydantic import ValidationError

import evidencelens.tools.web as web_module
from evidencelens.agent import AgentRunResult, ToolTraceEntry, run_research_agent
from evidencelens.config import (
    ADVOCATE_MODEL_ID,
    SKEPTIC_MODEL_ID,
    Settings,
)
from evidencelens.llm_client import (
    DEFAULT_MAX_TOKENS,
    HybridLLMClient,
    LLMTruncationError,
    LLMUsage,
    ToolCallRequest,
    ToolTurnResponse,
)
from evidencelens.schemas import ArgumentBrief, ResearchFrame
from evidencelens.storage import EvidenceStore
from evidencelens.tools import (
    WEB_TOOL_SCHEMAS,
    FetchedPage,
    SearchResult,
    WebToolkit,
)
from evidencelens.tools.web import EXA_SEARCH_URL, TAVILY_SEARCH_URL

PUBLIC_URL = "https://93.184.216.34/article"
PUBLIC_URL_2 = "https://93.184.216.34/other"
FAKE_PUBLIC_IP = ["93.184.216.34"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        json_data: Any = None,
        content: bytes | None = None,
        text: str | None = None,
        headers: dict[str, str] | None = None,
        url: str | None = None,
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self.content = content
        self.text = text
        self.headers = headers or {}
        self.url = url

    def json(self) -> Any:
        if self._json_data is None:
            raise ValueError("no JSON payload")
        return self._json_data

    async def aiter_bytes(self):
        if isinstance(self.content, (bytes, bytearray)):
            yield bytes(self.content)
        elif self.text is not None:
            yield self.text.encode("utf-8")


class _FakeStreamCM:
    def __init__(self, response: FakeResponse) -> None:
        self._response = response

    async def __aenter__(self) -> FakeResponse:
        return self._response

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


class FakeHTTPClient:
    def __init__(self, *, post_handler=None, get_handler=None) -> None:
        self.post_calls: list[tuple[str, dict[str, Any]]] = []
        self.get_calls: list[tuple[str, dict[str, Any]]] = []
        self.closed = False
        self._post_handler = post_handler
        self._get_handler = get_handler

    async def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.post_calls.append((url, kwargs))
        if self._post_handler is None:
            raise AssertionError(f"Unexpected POST to {url}")
        return self._post_handler(url, kwargs)

    def stream(self, method: str, url: str, **kwargs: Any) -> _FakeStreamCM:
        assert method == "GET"
        self.get_calls.append((url, kwargs))
        if self._get_handler is None:
            raise AssertionError(f"Unexpected GET to {url}")
        return _FakeStreamCM(self._get_handler(url, kwargs))

    async def aclose(self) -> None:
        self.closed = True


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {"nim_rpm_limit": 6000, "max_retries": 3}
    values.update(overrides)
    return Settings(_env_file=None, **values)


def make_toolkit(
    settings: Settings,
    http_client: FakeHTTPClient,
    resolver=None,
) -> WebToolkit:
    return WebToolkit(
        settings,
        http_client=http_client,  # type: ignore[arg-type]
        resolver=resolver or (lambda host: FAKE_PUBLIC_IP),
    )


def patch_trafilatura(
    monkeypatch: pytest.MonkeyPatch,
    *,
    text: str = "Clean extracted text.",
    title: str | None = "Example Title",
    date: str | None = "2025-01-02",
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_extract(html: str, **kwargs: Any):
        calls.append({"html": html, "kwargs": kwargs})
        return text

    def fake_metadata(html: str, **kwargs: Any):
        calls.append({"metadata_html": html, "kwargs": kwargs})
        return SimpleNamespace(title=title, date=date)

    monkeypatch.setattr(web_module.trafilatura, "extract", fake_extract)
    monkeypatch.setattr(
        web_module.trafilatura, "extract_metadata", fake_metadata
    )
    return calls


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


def brief_json(
    *,
    side: str,
    model_used: str,
    strongest_point: str = "Strongest point.",
) -> str:
    return json.dumps(
        {
            "side": side,
            "model_used": model_used,
            "claims": [],
            "strongest_point": strongest_point,
            "acknowledged_limitations": ["Evidence is limited."],
        }
    )


def make_frame() -> ResearchFrame:
    return ResearchFrame(
        query="Does X improve outcomes?",
        is_debatable=True,
        pro_thesis="X improves outcomes.",
        con_thesis="X does not improve outcomes.",
        rubric_criteria=["evidence", "logic", "sources"],
    )


# ---------------------------------------------------------------------------
# WebToolkit.search_web
# ---------------------------------------------------------------------------


async def test_search_web_exa_payload_and_parsing() -> None:
    def post_handler(url: str, kwargs: dict[str, Any]) -> FakeResponse:
        return FakeResponse(
            json_data={
                "results": [
                    {
                        "title": "Paper A",
                        "url": "https://example.org/a",
                        "highlights": ["First highlight", "Second highlight"],
                        "publishedDate": "2024-05-01",
                    },
                    {
                        "title": "Paper B",
                        "url": "https://example.org/b",
                        "summary": "Summary fallback",
                    },
                ]
            }
        )

    http = FakeHTTPClient(post_handler=post_handler)
    settings = make_settings(
        search_provider="auto",
        exa_api_key="exa-key",
        tavily_api_key="tavily-key",
    )
    toolkit = make_toolkit(settings, http)

    results = await toolkit.search_web(
        "  climate policy  ", max_results=50, include_domains=["example.org"]
    )

    assert len(http.post_calls) == 1
    url, kwargs = http.post_calls[0]
    assert url == EXA_SEARCH_URL
    assert kwargs["headers"]["x-api-key"] == "exa-key"
    payload = kwargs["json"]
    assert payload["query"] == "climate policy"
    assert payload["numResults"] == 10  # clamped from 50
    assert payload["contents"] == {"highlights": True}
    assert payload["includeDomains"] == ["example.org"]

    assert len(results) == 2
    assert all(isinstance(result, SearchResult) for result in results)
    assert results[0].title == "Paper A"
    assert results[0].url == "https://example.org/a"
    assert results[0].snippet == "First highlight Second highlight"
    assert results[0].published_at == "2024-05-01"
    assert results[1].snippet == "Summary fallback"
    assert results[1].published_at is None
    assert "exa-key" not in repr(settings)


async def test_search_web_tavily_payload_and_parsing() -> None:
    def post_handler(url: str, kwargs: dict[str, Any]) -> FakeResponse:
        return FakeResponse(
            json_data={
                "results": [
                    {
                        "title": "Tavily Result",
                        "url": "https://example.org/t",
                        "content": "Tavily snippet",
                        "published_date": "2024-06-02",
                    }
                ]
            }
        )

    http = FakeHTTPClient(post_handler=post_handler)
    settings = make_settings(
        search_provider="auto",
        exa_api_key=None,
        tavily_api_key="tavily-key",
    )
    toolkit = make_toolkit(settings, http)

    results = await toolkit.search_web("query", max_results=3)

    assert len(http.post_calls) == 1
    url, kwargs = http.post_calls[0]
    assert url == TAVILY_SEARCH_URL
    assert "headers" not in kwargs or not kwargs["headers"]
    payload = kwargs["json"]
    assert payload["api_key"] == "tavily-key"
    assert payload["query"] == "query"
    assert payload["max_results"] == 3
    assert "include_domains" not in payload
    assert len(results) == 1
    assert results[0].snippet == "Tavily snippet"
    assert results[0].published_at == "2024-06-02"


async def test_search_web_auto_fallback_and_missing_keys() -> None:
    def post_handler(url: str, kwargs: dict[str, Any]) -> FakeResponse:
        return FakeResponse(json_data={"results": []})

    # Both keys set: auto picks Exa.
    http = FakeHTTPClient(post_handler=post_handler)
    toolkit = make_toolkit(
        make_settings(exa_api_key="exa", tavily_api_key="tavily"), http
    )
    await toolkit.search_web("q")
    assert http.post_calls[0][0] == EXA_SEARCH_URL

    http = FakeHTTPClient(post_handler=post_handler)
    toolkit = make_toolkit(make_settings(exa_api_key="exa"), http)
    await toolkit.search_web("q")
    assert http.post_calls[0][0] == EXA_SEARCH_URL

    http = FakeHTTPClient(post_handler=post_handler)
    toolkit = make_toolkit(make_settings(tavily_api_key="tavily"), http)
    await toolkit.search_web("q")
    assert http.post_calls[0][0] == TAVILY_SEARCH_URL

    # No keys at all: clear ValueError, no HTTP call.
    http = FakeHTTPClient(post_handler=post_handler)
    toolkit = make_toolkit(make_settings(), http)
    with pytest.raises(ValueError, match="EXA_API_KEY or TAVILY_API_KEY"):
        await toolkit.search_web("q")
    assert http.post_calls == []

    # Explicit provider with its key missing: clear ValueError.
    http = FakeHTTPClient(post_handler=post_handler)
    toolkit = make_toolkit(make_settings(search_provider="exa"), http)
    with pytest.raises(ValueError, match="EXA_API_KEY"):
        await toolkit.search_web("q")

    http = FakeHTTPClient(post_handler=post_handler)
    toolkit = make_toolkit(make_settings(search_provider="tavily"), http)
    with pytest.raises(ValueError, match="TAVILY_API_KEY"):
        await toolkit.search_web("q")


async def test_search_web_clamps_max_results_and_rejects_empty_query() -> None:
    def post_handler(url: str, kwargs: dict[str, Any]) -> FakeResponse:
        return FakeResponse(
            json_data={
                "results": [
                    {
                        "title": f"T{i}",
                        "url": f"https://example.org/{i}",
                        "highlights": ["s"],
                    }
                    for i in range(12)
                ]
            }
        )

    http = FakeHTTPClient(post_handler=post_handler)
    toolkit = make_toolkit(make_settings(exa_api_key="exa"), http)

    low = await toolkit.search_web("q", max_results=0)
    assert http.post_calls[0][1]["json"]["numResults"] == 1
    assert len(low) == 1

    high = await toolkit.search_web("q", max_results=99)
    assert http.post_calls[1][1]["json"]["numResults"] == 10
    assert len(high) == 10

    for empty in ("", "   "):
        with pytest.raises(ValueError, match="non-empty"):
            await toolkit.search_web(empty)

    with pytest.raises(ValueError, match="integer"):
        await toolkit.search_web("q", max_results=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="list of strings"):
        await toolkit.search_web("q", include_domains="example.org")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# WebToolkit.fetch_page
# ---------------------------------------------------------------------------


async def test_fetch_page_clean_extraction_and_metadata(monkeypatch) -> None:
    calls = patch_trafilatura(
        monkeypatch,
        text="Clean extracted body text.",
        title="Page Title",
        date="2025-03-04",
    )

    def get_handler(url: str, kwargs: dict[str, Any]) -> FakeResponse:
        return FakeResponse(
            content=b"<html><body><p>Raw HTML</p></body></html>",
            headers={"content-type": "text/html; charset=utf-8"},
            url=url,
        )

    http = FakeHTTPClient(get_handler=get_handler)
    toolkit = make_toolkit(make_settings(fetch_max_chars=1000), http)

    page = await toolkit.fetch_page(PUBLIC_URL)

    assert isinstance(page, FetchedPage)
    assert page.url == PUBLIC_URL
    assert page.final_url == PUBLIC_URL
    assert page.title == "Page Title"
    assert page.published_at == "2025-03-04"
    assert page.text == "Clean extracted body text."
    assert page.char_count == len(page.text)
    assert page.truncated is False
    assert page.retrieved_at.tzinfo is timezone.utc
    assert calls[0]["html"] == "<html><body><p>Raw HTML</p></body></html>"
    assert calls[0]["kwargs"]["url"] == PUBLIC_URL
    assert http.get_calls[0][1]["follow_redirects"] is False


async def test_fetch_page_truncation_flag(monkeypatch) -> None:
    patch_trafilatura(monkeypatch, text="abcdefghij")

    def get_handler(url: str, kwargs: dict[str, Any]) -> FakeResponse:
        return FakeResponse(
            content=b"<html>body</html>",
            headers={"content-type": "text/html"},
            url=url,
        )

    http = FakeHTTPClient(get_handler=get_handler)
    toolkit = make_toolkit(make_settings(fetch_max_chars=4), http)

    page = await toolkit.fetch_page(PUBLIC_URL)
    assert page.text == "abcd"
    assert page.char_count == 4
    assert page.truncated is True

    override = await toolkit.fetch_page(PUBLIC_URL, max_chars=7)
    assert override.text == "abcdefg"
    assert override.char_count == 7
    assert override.truncated is True

    not_truncated = await toolkit.fetch_page(PUBLIC_URL, max_chars=10)
    assert not_truncated.text == "abcdefghij"
    assert not_truncated.truncated is False


@pytest.mark.parametrize(
    "content_type",
    ["application/pdf", "image/png", "application/octet-stream"],
)
async def test_fetch_page_rejects_non_html_content_type(
    content_type: str,
) -> None:
    def get_handler(url: str, kwargs: dict[str, Any]) -> FakeResponse:
        return FakeResponse(
            content=b"binary-ish content",
            headers={"content-type": content_type},
            url=url,
        )

    http = FakeHTTPClient(get_handler=get_handler)
    toolkit = make_toolkit(make_settings(), http)

    with pytest.raises(ValueError, match="Content-Type"):
        await toolkit.fetch_page(PUBLIC_URL)


async def test_fetch_page_rejects_oversized_response() -> None:
    def get_handler(url: str, kwargs: dict[str, Any]) -> FakeResponse:
        return FakeResponse(
            content=b"short",
            headers={
                "content-type": "text/html",
                "content-length": "9999",
            },
            url=url,
        )

    http = FakeHTTPClient(get_handler=get_handler)
    toolkit = make_toolkit(make_settings(fetch_max_bytes=100), http)
    with pytest.raises(ValueError, match="Content-Length"):
        await toolkit.fetch_page(PUBLIC_URL)

    def body_handler(url: str, kwargs: dict[str, Any]) -> FakeResponse:
        return FakeResponse(
            content=b"x" * 101,
            headers={"content-type": "text/html"},
            url=url,
        )

    http = FakeHTTPClient(get_handler=body_handler)
    toolkit = make_toolkit(make_settings(fetch_max_bytes=100), http)
    with pytest.raises(ValueError, match="exceeds limit"):
        await toolkit.fetch_page(PUBLIC_URL)


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.org/file",
        "http://127.0.0.1/",
        "http://169.254.169.254/latest/meta-data",
        "http://localhost:8000/",
        "http://10.0.0.5/private",
        "http://printer.local/",
        "http://[::1]/",
        "http://[64:ff9b::127.0.0.1]/",
        "http://[2002:7f00:0001::]/",
        "https://93.184.216.34\\@127.0.0.1/",
    ],
)
async def test_fetch_page_blocks_ssrf_urls(bad_url: str) -> None:
    http = FakeHTTPClient(get_handler=lambda url, kwargs: FakeResponse())
    toolkit = make_toolkit(make_settings(), http)

    with pytest.raises(ValueError):
        await toolkit.fetch_page(bad_url)
    assert http.get_calls == []


async def test_fetch_page_blocks_private_dns_resolution() -> None:
    http = FakeHTTPClient(get_handler=lambda url, kwargs: FakeResponse())
    toolkit = WebToolkit(
        make_settings(),
        http_client=http,  # type: ignore[arg-type]
        resolver=lambda host: ["10.0.0.7"],
    )
    with pytest.raises(ValueError, match="resolved IP"):
        await toolkit.fetch_page("https://public.example/page")
    assert http.get_calls == []


async def test_fetch_page_blocks_unsafe_redirect_target() -> None:
    calls: list[str] = []

    def get_handler(url: str, kwargs: dict[str, Any]) -> FakeResponse:
        calls.append(url)
        if len(calls) == 1:
            return FakeResponse(
                status_code=302,
                headers={"location": "http://127.0.0.1/secret"},
                url=url,
            )
        raise AssertionError("Unsafe redirect target must not be fetched")

    http = FakeHTTPClient(get_handler=get_handler)
    toolkit = make_toolkit(make_settings(), http)

    with pytest.raises(ValueError, match="Blocked non-public IP|Blocked non-public"):
        await toolkit.fetch_page(PUBLIC_URL)
    assert calls == [PUBLIC_URL]


async def test_fetch_page_allows_safe_redirect(monkeypatch) -> None:
    patch_trafilatura(monkeypatch, text="Redirected body.")

    def get_handler(url: str, kwargs: dict[str, Any]) -> FakeResponse:
        if url == PUBLIC_URL:
            return FakeResponse(
                status_code=301,
                headers={"location": PUBLIC_URL_2},
                url=url,
            )
        return FakeResponse(
            content=b"<html>redirected</html>",
            headers={"content-type": "text/html"},
            url=url,
        )

    http = FakeHTTPClient(get_handler=get_handler)
    toolkit = make_toolkit(make_settings(), http)
    page = await toolkit.fetch_page(PUBLIC_URL)
    assert page.url == PUBLIC_URL
    assert page.final_url == PUBLIC_URL_2
    assert page.text == "Redirected body."


def test_web_tool_schemas_shape() -> None:
    names = [schema["function"]["name"] for schema in WEB_TOOL_SCHEMAS]
    assert names == ["search_web", "fetch_page"]
    assert all(schema["type"] == "function" for schema in WEB_TOOL_SCHEMAS)


# ---------------------------------------------------------------------------
# HybridLLMClient.complete_with_tools
# ---------------------------------------------------------------------------


async def test_complete_with_tools_parses_object_shape(monkeypatch) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any):
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    message=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                id="call_1",
                                type="function",
                                function=SimpleNamespace(
                                    name="search_web",
                                    arguments='{"query": "x"}',
                                ),
                            )
                        ],
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7),
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())
    messages = [{"role": "user", "content": "hi"}]

    response = await client.complete_with_tools(
        "advocate", messages, WEB_TOOL_SCHEMAS
    )

    assert isinstance(response, ToolTurnResponse)
    assert response.content is None
    assert response.finish_reason == "tool_calls"
    assert len(response.tool_calls) == 1
    assert isinstance(response.tool_calls[0], ToolCallRequest)
    assert response.tool_calls[0].id == "call_1"
    assert response.tool_calls[0].name == "search_web"
    assert response.tool_calls[0].arguments_json == '{"query": "x"}'
    assert isinstance(response.usage, LLMUsage)
    assert response.usage.model == ADVOCATE_MODEL_ID
    assert response.usage.prompt_tokens == 11
    assert response.usage.completion_tokens == 7
    assert response.usage.latency_ms >= 0.0
    assert calls[0]["messages"] == messages
    assert calls[0]["tools"] == WEB_TOOL_SCHEMAS
    assert calls[0]["max_tokens"] == DEFAULT_MAX_TOKENS
    assert calls[0]["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }


async def test_complete_with_tools_parses_dict_shape(monkeypatch) -> None:
    async def fake_acompletion(**kwargs: Any):
        return {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "planning",
                        "tool_calls": [
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {
                                    "name": "fetch_page",
                                    "arguments": {"url": "https://example.org"},
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4},
        }

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings())

    response = await client.complete_with_tools(
        "skeptic", [{"role": "user", "content": "hi"}], []
    )

    assert response.content == "planning"
    assert response.finish_reason == "tool_calls"
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].id == "call_2"
    assert response.tool_calls[0].name == "fetch_page"
    assert json.loads(response.tool_calls[0].arguments_json) == {
        "url": "https://example.org"
    }
    assert response.usage.prompt_tokens == 3
    assert response.usage.completion_tokens == 4


async def test_complete_with_tools_nim_bucket_and_extra_body_merge(
    monkeypatch,
) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any):
        calls.append(kwargs)
        return make_tool_turn(
            tool_calls=None,
            content="done",
            finish_reason="stop",
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings(nim_rpm_limit=60000))
    acquired = 0
    original_acquire = client._nim_bucket.acquire

    async def spy_acquire() -> float:
        nonlocal acquired
        acquired += 1
        return await original_acquire()

    monkeypatch.setattr(client._nim_bucket, "acquire", spy_acquire)

    response = await client.complete_with_tools(
        "advocate",
        [{"role": "user", "content": "hi"}],
        WEB_TOOL_SCHEMAS,
        sampling_overrides={
            "temperature": 0.1,
            "extra_body": {"top_k": 5},
        },
    )
    assert response.content == "done"
    assert acquired == 1
    assert calls[0]["temperature"] == 0.1
    assert calls[0]["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False},
        "top_k": 5,
    }

    # Skeptic default reasoning_effort survives an extra_body override.
    await client.complete_with_tools(
        "skeptic",
        [{"role": "user", "content": "hi"}],
        WEB_TOOL_SCHEMAS,
        sampling_overrides={"extra_body": {"top_k": 7}},
    )
    assert acquired == 2
    assert calls[1]["extra_body"] == {"reasoning_effort": "low", "top_k": 7}

    # Override can replace a default key without dropping the rest.
    await client.complete_with_tools(
        "skeptic",
        [{"role": "user", "content": "hi"}],
        WEB_TOOL_SCHEMAS,
        sampling_overrides={"extra_body": {"reasoning_effort": "medium"}},
    )
    assert calls[2]["extra_body"] == {"reasoning_effort": "medium"}

    # Nested extra_body dicts merge without dropping sibling defaults.
    await client.complete_with_tools(
        "advocate",
        [{"role": "user", "content": "hi"}],
        WEB_TOOL_SCHEMAS,
        sampling_overrides={"extra_body": {"chat_template_kwargs": {"max_thinking": 0}}},
    )
    assert calls[3]["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False, "max_thinking": 0}
    }

    # Non-NIM role does not touch the NIM bucket.
    await client.complete_with_tools(
        "framer", [{"role": "user", "content": "hi"}], WEB_TOOL_SCHEMAS
    )
    assert acquired == 4


async def test_complete_with_tools_truncation_retry(monkeypatch) -> None:
    truncated = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="length",
                message=SimpleNamespace(content=None, tool_calls=None),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
    )
    calls = 0

    async def recover(**kwargs: Any):
        nonlocal calls
        calls += 1
        if calls == 1:
            return truncated
        return make_tool_turn(
            tool_calls=None, content="recovered", finish_reason="stop"
        )

    monkeypatch.setattr(litellm, "acompletion", recover)
    client = HybridLLMClient(make_settings(max_retries=2), retry_base_delay=0.001)

    response = await client.complete_with_tools(
        "skeptic", [{"role": "user", "content": "hi"}], []
    )
    assert response.content == "recovered"
    assert calls == 2

    async def always_truncated(**kwargs: Any):
        nonlocal calls
        calls += 1
        return truncated

    monkeypatch.setattr(litellm, "acompletion", always_truncated)
    calls = 0
    client = HybridLLMClient(make_settings(max_retries=1), retry_base_delay=0.001)
    with pytest.raises(LLMTruncationError, match="length"):
        await client.complete_with_tools(
            "skeptic", [{"role": "user", "content": "hi"}], []
        )
    assert calls == 2


async def test_complete_with_tools_length_with_tool_calls_is_not_truncated(
    monkeypatch,
) -> None:
    async def fake_acompletion(**kwargs: Any):
        return make_tool_turn(
            tool_calls=[
                ("call_1", "search_web", '{"query": "q"}')
            ],
            content=None,
            finish_reason="length",
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(make_settings(), retry_base_delay=0.001)
    response = await client.complete_with_tools(
        "advocate", [{"role": "user", "content": "hi"}], WEB_TOOL_SCHEMAS
    )
    assert response.finish_reason == "length"
    assert len(response.tool_calls) == 1


def test_tool_models_forbid_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ToolCallRequest(
            id="1", name="x", arguments_json="{}", unexpected=True  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        ToolTurnResponse(
            content=None,
            tool_calls=[],
            usage=LLMUsage(model="m"),
            finish_reason="stop",
            extra_field="nope",  # type: ignore[call-arg]
        )


# ---------------------------------------------------------------------------
# run_research_agent
# ---------------------------------------------------------------------------


async def test_run_research_agent_happy_path_and_storage(
    monkeypatch, tmp_path
) -> None:
    patch_trafilatura(
        monkeypatch,
        text="Study shows X works in trials.",
        title="Paper Title",
        date="2025-01-01",
    )

    def post_handler(url: str, kwargs: dict[str, Any]) -> FakeResponse:
        assert url == EXA_SEARCH_URL
        return FakeResponse(
            json_data={
                "results": [
                    {
                        "title": "Paper Title",
                        "url": PUBLIC_URL,
                        "highlights": ["Study shows X works in trials."],
                        "publishedDate": "2025-01-01",
                    }
                ]
            }
        )

    def get_handler(url: str, kwargs: dict[str, Any]) -> FakeResponse:
        assert url == PUBLIC_URL
        return FakeResponse(
            content=b"<html><body>Study shows X works in trials.</body></html>",
            headers={"content-type": "text/html"},
            url=url,
        )

    http = FakeHTTPClient(post_handler=post_handler, get_handler=get_handler)
    settings = make_settings(exa_api_key="exa-key")
    toolkit = make_toolkit(settings, http)

    tool_turns = [
        make_tool_turn(
            tool_calls=[
                ("call_search", "search_web", json.dumps({"query": "does X work"}))
            ]
        ),
        make_tool_turn(
            tool_calls=[
                ("call_fetch", "fetch_page", json.dumps({"url": PUBLIC_URL}))
            ]
        ),
        make_tool_turn(
            tool_calls=None,
            content="I have enough evidence.",
            finish_reason="stop",
        ),
    ]
    tool_turn_index = 0
    tool_call_kwargs: list[dict[str, Any]] = []
    structured_kwargs: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any):
        nonlocal tool_turn_index
        if "tools" in kwargs:
            recorded = dict(kwargs)
            recorded["messages"] = list(kwargs["messages"])
            tool_call_kwargs.append(recorded)
            response = tool_turns[tool_turn_index]
            tool_turn_index += 1
            return response
        structured_kwargs.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content=brief_json(
                            side="PRO", model_used=ADVOCATE_MODEL_ID
                        )
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=30, completion_tokens=20),
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    client = HybridLLMClient(settings)

    store = EvidenceStore(tmp_path / "phase2.db")
    store.init_db()
    store.create_run("run-happy", "Does X improve outcomes?", "STANDARD")

    result = await run_research_agent(
        "advocate",
        make_frame(),
        client,
        toolkit,
        storage=store,
        run_id="run-happy",
    )

    assert isinstance(result, AgentRunResult)
    assert result.brief.side == "PRO"
    assert result.brief.model_used == ADVOCATE_MODEL_ID
    assert result.steps_used == 3
    assert len(tool_call_kwargs) == 3
    assert len(structured_kwargs) == 1

    # Fetched page is cached under its URL for the Phase 3 quote gate.
    assert PUBLIC_URL in result.fetched_pages
    page = result.fetched_pages[PUBLIC_URL]
    assert page.text == "Study shows X works in trials."
    assert page.title == "Paper Title"
    assert page.char_count == len(page.text)
    assert len(http.post_calls) == 1
    assert len(http.get_calls) == 1

    assert len(result.tool_traces) == 2
    assert all(isinstance(t, ToolTraceEntry) for t in result.tool_traces)
    assert [t.step for t in result.tool_traces] == [1, 2]
    assert [t.tool_name for t in result.tool_traces] == [
        "search_web",
        "fetch_page",
    ]
    assert all(t.ok for t in result.tool_traces)
    assert all(t.error is None for t in result.tool_traces)
    assert all(t.duration_ms >= 0.0 for t in result.tool_traces)
    assert result.tool_traces[0].arguments == {"query": "does X work"}
    assert result.tool_traces[1].arguments == {"url": PUBLIC_URL}

    # 3 tool turns (10/5 each) + 1 structured call (30/20).
    assert result.total_usage.model == ADVOCATE_MODEL_ID
    assert result.total_usage.prompt_tokens == 60
    assert result.total_usage.completion_tokens == 35
    assert result.total_usage.latency_ms >= 0.0

    stages = store.get_run_stages("run-happy")
    assert len(stages) == 1
    assert stages[0]["stage_name"] == "agent_advocate"
    assert stages[0]["payload"] == result.brief.model_dump(mode="json")
    assert stages[0]["model_used"] == ADVOCATE_MODEL_ID
    assert stages[0]["prompt_tokens"] == 60
    assert stages[0]["completion_tokens"] == 35
    assert stages[0]["latency_ms"] == pytest.approx(
        result.total_usage.latency_ms
    )

    # Assistant tool calls and tool messages were passed back to the model.
    second_messages = tool_call_kwargs[1]["messages"]
    assert second_messages[-2]["role"] == "assistant"
    assert second_messages[-2]["tool_calls"][0]["function"]["name"] == "search_web"
    assert second_messages[-1]["role"] == "tool"
    assert second_messages[-1]["tool_call_id"] == "call_search"
    payload = json.loads(second_messages[-1]["content"])
    assert payload["ok"] is True
    assert payload["results"][0]["url"] == PUBLIC_URL


async def test_run_research_agent_hard_step_cap(monkeypatch) -> None:
    def post_handler(url: str, kwargs: dict[str, Any]) -> FakeResponse:
        return FakeResponse(
            json_data={
                "results": [
                    {
                        "title": "R",
                        "url": "https://example.org/r",
                        "highlights": ["snippet"],
                    }
                ]
            }
        )

    http = FakeHTTPClient(post_handler=post_handler)
    toolkit = make_toolkit(make_settings(exa_api_key="exa-key"), http)
    client = HybridLLMClient(make_settings(exa_api_key="exa-key"))

    tool_call_count = 0
    structured_call_count = 0

    async def fake_acompletion(**kwargs: Any):
        nonlocal tool_call_count, structured_call_count
        if "tools" in kwargs:
            tool_call_count += 1
            return make_tool_turn(
                tool_calls=[
                    (
                        f"call_{tool_call_count}",
                        "search_web",
                        json.dumps({"query": f"query {tool_call_count}"}),
                    )
                ]
            )
        structured_call_count += 1
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content=brief_json(
                            side="PRO", model_used=ADVOCATE_MODEL_ID
                        )
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2),
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    result = await run_research_agent(
        "advocate",
        make_frame(),
        client,
        toolkit,
        max_steps=2,
    )

    assert tool_call_count == 2
    assert structured_call_count == 1
    assert result.steps_used == 2
    assert len(result.tool_traces) == 2
    assert [trace.step for trace in result.tool_traces] == [1, 2]
    assert all(trace.ok for trace in result.tool_traces)
    assert result.brief.side == "PRO"
    assert result.brief.model_used == ADVOCATE_MODEL_ID
    assert result.total_usage.prompt_tokens == 2 * 10 + 5
    assert result.total_usage.completion_tokens == 2 * 5 + 2
    assert len(http.post_calls) == 2


async def test_run_research_agent_tool_error_recovery(monkeypatch) -> None:
    http = FakeHTTPClient(
        get_handler=lambda url, kwargs: (_ for _ in ()).throw(
            AssertionError("SSRF target must not hit HTTP")
        )
    )
    toolkit = make_toolkit(make_settings(exa_api_key="exa-key"), http)
    client = HybridLLMClient(make_settings(exa_api_key="exa-key"))

    tool_turn_calls = 0
    captured_messages: list[list[dict[str, Any]]] = []

    async def fake_acompletion(**kwargs: Any):
        nonlocal tool_turn_calls
        if "tools" in kwargs:
            tool_turn_calls += 1
            captured_messages.append(list(kwargs["messages"]))
            if tool_turn_calls == 1:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            finish_reason="tool_calls",
                            message=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        id="bad-json",
                                        type="function",
                                        function=SimpleNamespace(
                                            name="fetch_page",
                                            arguments="{not valid json",
                                        ),
                                    ),
                                    SimpleNamespace(
                                        id="bad-url",
                                        type="function",
                                        function=SimpleNamespace(
                                            name="fetch_page",
                                            arguments=json.dumps(
                                                {
                                                    "url": "http://127.0.0.1/secret"
                                                }
                                            ),
                                        ),
                                    ),
                                ],
                            ),
                        )
                    ],
                    usage=SimpleNamespace(
                        prompt_tokens=10, completion_tokens=5
                    ),
                )
            return make_tool_turn(
                tool_calls=None,
                content="Recovered from tool errors.",
                finish_reason="stop",
            )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content=brief_json(
                            side="PRO", model_used=ADVOCATE_MODEL_ID
                        )
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=6),
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    result = await run_research_agent(
        "advocate", make_frame(), client, toolkit, max_steps=3
    )

    assert result.brief.side == "PRO"
    assert result.brief.model_used == ADVOCATE_MODEL_ID
    assert result.steps_used == 2
    assert result.fetched_pages == {}
    assert http.get_calls == []
    assert len(result.tool_traces) == 2
    assert all(trace.ok is False for trace in result.tool_traces)
    assert all(trace.error for trace in result.tool_traces)
    assert result.tool_traces[0].arguments == {}
    assert "Invalid JSON" in (result.tool_traces[0].error or "")
    assert result.tool_traces[1].arguments == {
        "url": "http://127.0.0.1/secret"
    }
    assert result.tool_traces[1].error

    # The second model turn must include two role="tool" error payloads.
    messages = captured_messages[1]
    tool_messages = [m for m in messages if m.get("role") == "tool"]
    assert len(tool_messages) == 2
    assert [m["tool_call_id"] for m in tool_messages] == [
        "bad-json",
        "bad-url",
    ]
    for message in tool_messages:
        payload = json.loads(message["content"])
        assert payload["ok"] is False
        assert payload["error"]
    assert "Invalid JSON" in json.loads(tool_messages[0]["content"])["error"]


async def test_run_research_agent_skeptic_mapping_and_model_pinning(
    monkeypatch,
) -> None:
    http = FakeHTTPClient()
    toolkit = make_toolkit(make_settings(), http)
    client = HybridLLMClient(make_settings())
    captured: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any):
        captured.append(kwargs)
        if "tools" in kwargs:
            return make_tool_turn(
                tool_calls=None,
                content="No tools needed.",
                finish_reason="stop",
            )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content=brief_json(
                            side="CON", model_used="made-up-model"
                        )
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=4, completion_tokens=2),
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    result = await run_research_agent(
        "skeptic", make_frame(), client, toolkit
    )

    assert result.brief.side == "CON"
    # model_used is pinned to the actual routed model.
    assert result.brief.model_used == SKEPTIC_MODEL_ID
    assert result.steps_used == 1
    assert result.tool_traces == []
    assert result.fetched_pages == {}
    assert captured[0]["model"] == SKEPTIC_MODEL_ID
    initial_user = captured[0]["messages"][1]["content"]
    assert "CON" in initial_user
    assert "X does not improve outcomes." in initial_user
    assert "SKEPTIC" in captured[0]["messages"][0]["content"]


async def test_run_research_agent_rejects_wrong_side_and_bad_steps(
    monkeypatch,
) -> None:
    http = FakeHTTPClient()
    toolkit = make_toolkit(make_settings(), http)
    client = HybridLLMClient(make_settings())

    async def fake_acompletion(**kwargs: Any):
        if "tools" in kwargs:
            return make_tool_turn(
                tool_calls=None, content="done", finish_reason="stop"
            )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content=brief_json(
                            side="CON", model_used=ADVOCATE_MODEL_ID
                        )
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    with pytest.raises(ValueError, match="expected 'PRO'"):
        await run_research_agent("advocate", make_frame(), client, toolkit)

    with pytest.raises(ValueError, match="positive integer"):
        await run_research_agent(
            "advocate", make_frame(), client, toolkit, max_steps=0
        )

    with pytest.raises(ValueError, match="role"):
        await run_research_agent(
            "judge",  # type: ignore[arg-type]
            make_frame(),
            client,
            toolkit,
        )


def test_phase2_models_are_strict() -> None:
    with pytest.raises(ValidationError):
        SearchResult(
            title="t", url="u", snippet="s", extra="nope"  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        FetchedPage(
            url="u",
            final_url="u",
            title=None,
            text="t",
            published_at=None,
            retrieved_at="2025-01-01T00:00:00Z",  # type: ignore[arg-type]
            char_count=1,
            truncated=False,
            extra="nope",  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        ToolTraceEntry(
            step=1,
            tool_name="x",
            arguments={},
            ok=True,
            error=None,
            duration_ms=1.0,
            extra="nope",  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        AgentRunResult(
            brief=ArgumentBrief(
                side="PRO",
                model_used=ADVOCATE_MODEL_ID,
                claims=[],
                strongest_point="p",
                acknowledged_limitations=[],
            ),
            fetched_pages={},
            tool_traces=[],
            total_usage=LLMUsage(model=ADVOCATE_MODEL_ID),
            steps_used=1,
            extra="nope",  # type: ignore[call-arg]
        )


async def test_fetch_page_aborts_streaming_body_over_limit() -> None:
    chunks_yielded = 0

    class ChunkedResponse(FakeResponse):
        async def aiter_bytes(self):
            nonlocal chunks_yielded
            for _ in range(10):
                chunks_yielded += 1
                yield b"x" * 60

    def get_handler(url: str, kwargs: dict[str, Any]) -> FakeResponse:
        return ChunkedResponse(
            headers={"content-type": "text/html"},
            url=url,
        )

    http = FakeHTTPClient(get_handler=get_handler)
    toolkit = make_toolkit(make_settings(fetch_max_bytes=100), http)
    with pytest.raises(ValueError, match="exceeds limit"):
        await toolkit.fetch_page(PUBLIC_URL)
    assert chunks_yielded == 2


async def test_run_research_agent_clamps_max_chars_and_deduplicates_pages(
    monkeypatch,
) -> None:
    long_text = "A" * 50
    patch_trafilatura(monkeypatch, text=long_text)

    def get_handler(url: str, kwargs: dict[str, Any]) -> FakeResponse:
        return FakeResponse(
            content=b"<html><body>content</body></html>",
            headers={"content-type": "text/html"},
            url=url,
        )

    http = FakeHTTPClient(get_handler=get_handler)
    settings = make_settings(fetch_max_chars=20)
    toolkit = make_toolkit(settings, http)
    client = HybridLLMClient(settings)
    structured_prompts: list[str] = []
    turn = 0

    async def fake_acompletion(**kwargs: Any):
        nonlocal turn
        if "tools" in kwargs:
            turn += 1
            if turn == 1:
                return make_tool_turn(
                    tool_calls=[
                        (
                            "f1",
                            "fetch_page",
                            json.dumps({"url": PUBLIC_URL, "max_chars": 9999}),
                        ),
                        (
                            "f2",
                            "fetch_page",
                            json.dumps({"url": PUBLIC_URL}),
                        ),
                    ]
                )
            return make_tool_turn(tool_calls=None, content="done", finish_reason="stop")
        structured_prompts.append(kwargs["messages"][1]["content"])
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content=brief_json(side="PRO", model_used=ADVOCATE_MODEL_ID)
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=5),
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    result = await run_research_agent("advocate", make_frame(), client, toolkit)
    assert result.fetched_pages[PUBLIC_URL].char_count == 20
    assert result.fetched_pages[PUBLIC_URL].truncated is True
    assert structured_prompts[0].count("A" * 20) == 1
