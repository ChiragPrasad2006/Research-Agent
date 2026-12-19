"""Async web search and page-fetch toolkit with an SSRF guard."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import time
import warnings
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.parse import urljoin, urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, SecretStr

from evidencelens.config import Settings

# trafilatura pulls in urllib3's optional SOCKS helper, which warns on import
# when PySocks is not installed. PySocks is not a project dependency.
with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"SOCKS support in urllib3 requires.*",
        category=Warning,
    )
    import trafilatura

EXA_SEARCH_URL = "https://api.exa.ai/search"
TAVILY_SEARCH_URL = "https://api.tavily.com/search"
MAX_RESULTS_MIN = 1
MAX_RESULTS_MAX = 10
MAX_REDIRECTS = 5
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_ALLOWED_CONTENT_TYPES = frozenset({"application/xhtml+xml"})
_NAT64_NETWORKS = (
    ipaddress.ip_network("64:ff9b::/96"),
    ipaddress.ip_network("64:ff9b:1::/48"),
)


class SearchResult(BaseModel):
    """One search result returned by a web search provider."""

    model_config = ConfigDict(extra="forbid")

    title: str
    url: str
    snippet: str
    published_at: str | None = None


class FetchedPage(BaseModel):
    """Cleaned text and metadata from a fetched web page."""

    model_config = ConfigDict(extra="forbid")

    url: str
    final_url: str
    title: str | None
    text: str
    published_at: str | None
    retrieved_at: datetime
    char_count: int
    truncated: bool


class UnsafeURLError(ValueError):
    """Raised when a URL fails the SSRF guard."""


def _resolve_hostname(hostname: str) -> list[str]:
    """Resolve a hostname to IP address strings.

    Kept as a module-level helper so offline tests can inject a resolver into
    WebToolkit instead of touching the real network or DNS.
    """
    infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    addresses: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        address = sockaddr[0]
        if isinstance(address, str) and address not in addresses:
            addresses.append(address)
    return addresses


def _is_forbidden_ip(ip: ipaddress._BaseAddress) -> bool:
    if (
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
        or not ip.is_global
    ):
        return True
    if isinstance(ip, ipaddress.IPv6Address):
        if any(ip in net for net in _NAT64_NETWORKS):
            return True
        if ip.ipv4_mapped is not None and _is_forbidden_ip(ip.ipv4_mapped):
            return True
        if ip.sixtofour is not None and _is_forbidden_ip(ip.sixtofour):
            return True
        if ip.teredo is not None and any(_is_forbidden_ip(addr) for addr in ip.teredo):
            return True
    return False


def _secret_value(secret: SecretStr | None) -> str:
    if secret is None:
        return ""
    value = secret.get_secret_value()
    return value.strip() if value else ""


def _header_value(response: Any, name: str) -> str | None:
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    try:
        value = headers.get(name)
        if value is not None:
            return str(value)
    except Exception:  # noqa: BLE001 - plain dict headers have no case folding
        pass
    lowered = name.lower()
    try:
        items = headers.items()
    except Exception:  # noqa: BLE001
        return None
    for key, value in items:
        if str(key).lower() == lowered and value is not None:
            return str(value)
    return None


def _status_code(response: Any) -> int:
    value = getattr(response, "status_code", 200)
    try:
        return int(value) if value is not None else 200
    except (TypeError, ValueError):
        return 200


def _meta_value(metadata: Any, name: str) -> Any:
    if metadata is None:
        return None
    if isinstance(metadata, dict):
        return metadata.get(name)
    return getattr(metadata, name, None)


def _extract_page_content(html: str, url: str) -> tuple[str | None, str | None, str | None]:
    """Run trafilatura extraction and metadata extraction (called in a thread)."""
    extracted = trafilatura.extract(
        html,
        url=url,
        include_comments=False,
        include_tables=False,
        favor_recall=True,
    )
    metadata = None
    try:
        metadata = trafilatura.extract_metadata(html, default_url=url)
    except Exception:  # noqa: BLE001 - metadata is best-effort
        metadata = None

    title_raw = _meta_value(metadata, "title")
    date_raw = _meta_value(metadata, "date")
    title = str(title_raw) if title_raw is not None else None
    published_at = str(date_raw) if date_raw is not None else None
    return extracted, title, published_at


class WebToolkit:
    """Provider-agnostic search and SSRF-guarded page fetching."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
        *,
        resolver: Callable[[str], list[str]] | None = None,
    ) -> None:
        self.settings = settings
        self._http = http_client
        self._owns_client = http_client is None
        self._resolver = resolver or _resolve_hostname

    async def __aenter__(self) -> "WebToolkit":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        await self.aclose()
        return False

    async def aclose(self) -> None:
        if self._http is not None and self._owns_client:
            await self._http.aclose()
            self._http = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(
                timeout=self.settings.fetch_timeout_seconds,
                follow_redirects=False,
            )
            self._owns_client = True
        return self._http

    # -- SSRF guard ------------------------------------------------------
    def _validate_url(self, url: str) -> None:
        if not isinstance(url, str) or not url.strip():
            raise UnsafeURLError("URL must be a non-empty string")
        try:
            parsed = urlsplit(url.strip())
        except ValueError as exc:
            raise UnsafeURLError(f"Invalid URL: {url!r}") from exc

        scheme = (parsed.scheme or "").lower()
        if scheme not in ("http", "https"):
            raise UnsafeURLError(
                f"Unsupported URL scheme {scheme or '(none)'!r}; only http and https are allowed"
            )
        if "\\" in parsed.netloc:
            raise UnsafeURLError(f"Blocked ambiguous backslash in URL authority: {url!r}")

        hostname = (parsed.hostname or "").strip().rstrip(".").lower()
        if not hostname:
            raise UnsafeURLError(f"URL has no hostname: {url!r}")
        if (
            hostname == "localhost"
            or hostname.endswith(".localhost")
            or hostname == "local"
            or hostname.endswith(".local")
        ):
            raise UnsafeURLError(f"Blocked local hostname: {hostname!r}")

        try:
            literal_ip = ipaddress.ip_address(hostname)
        except ValueError:
            literal_ip = None

        if literal_ip is not None:
            if _is_forbidden_ip(literal_ip):
                raise UnsafeURLError(
                    f"Blocked non-public IP address: {literal_ip}"
                )
            return

        try:
            addresses = self._resolver(hostname)
        except OSError as exc:
            raise UnsafeURLError(f"Could not resolve hostname: {hostname}") from exc
        except ValueError as exc:
            raise UnsafeURLError(f"Could not resolve hostname: {hostname}") from exc
        if not addresses:
            raise UnsafeURLError(f"Hostname resolved to no addresses: {hostname}")
        for address in addresses:
            try:
                resolved_ip = ipaddress.ip_address(str(address).split("%", 1)[0])
            except ValueError as exc:
                raise UnsafeURLError(
                    f"Invalid resolved IP address for {hostname}: {address!r}"
                ) from exc
            if _is_forbidden_ip(resolved_ip):
                raise UnsafeURLError(
                    f"Blocked non-public resolved IP {resolved_ip} for host {hostname!r}"
                )

    # -- search ----------------------------------------------------------
    def _select_provider(self) -> str:
        provider = self.settings.search_provider
        exa_key = _secret_value(self.settings.exa_api_key)
        tavily_key = _secret_value(self.settings.tavily_api_key)

        if provider == "exa":
            if not exa_key:
                raise ValueError(
                    "EXA_API_KEY is not set; cannot use search_provider='exa'"
                )
            return "exa"
        if provider == "tavily":
            if not tavily_key:
                raise ValueError(
                    "TAVILY_API_KEY is not set; cannot use search_provider='tavily'"
                )
            return "tavily"
        if provider == "auto":
            if exa_key:
                return "exa"
            if tavily_key:
                return "tavily"
            raise ValueError(
                "No web search API key configured. Set EXA_API_KEY or TAVILY_API_KEY."
            )
        raise ValueError(
            f"Unknown search_provider: {provider!r}. Expected auto, exa, or tavily."
        )

    async def _post_json(
        self, url: str, *, payload: dict[str, Any], headers: dict[str, str] | None = None
    ) -> Any:
        timeout = self.settings.fetch_timeout_seconds
        try:
            response = await asyncio.wait_for(
                self._get_client().post(url, json=payload, headers=headers or {}),
                timeout=timeout,
            )
        except asyncio.TimeoutError as exc:
            raise TimeoutError(f"Search request timed out: {url}") from exc

        status = _status_code(response)
        if status >= 400:
            raise RuntimeError(f"Search provider returned HTTP {status}")
        try:
            data = response.json()
        except Exception as exc:  # noqa: BLE001
            raise ValueError("Search provider returned invalid JSON") from exc
        if not isinstance(data, dict):
            raise ValueError("Search provider returned a non-object JSON payload")
        return data

    async def search_web(
        self,
        query: str,
        max_results: int = 5,
        include_domains: list[str] | None = None,
    ) -> list[SearchResult]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if isinstance(max_results, bool):
            raise ValueError("max_results must be an integer")
        try:
            normalized_max = int(max_results)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_results must be an integer") from exc
        clamped = max(MAX_RESULTS_MIN, min(MAX_RESULTS_MAX, normalized_max))
        if include_domains is not None and not isinstance(include_domains, (list, tuple)):
            raise ValueError("include_domains must be a list of strings")
        domains = (
            [str(d).strip() for d in include_domains if str(d).strip()]
            if include_domains
            else None
        )

        provider = self._select_provider()
        if provider == "exa":
            return await self._search_exa(query.strip(), clamped, domains)
        return await self._search_tavily(query.strip(), clamped, domains)

    async def _search_exa(
        self, query: str, max_results: int, include_domains: list[str] | None
    ) -> list[SearchResult]:
        api_key = _secret_value(self.settings.exa_api_key)
        payload: dict[str, Any] = {
            "query": query,
            "numResults": max_results,
            "contents": {"highlights": True},
        }
        if include_domains:
            payload["includeDomains"] = include_domains
        data = await self._post_json(
            EXA_SEARCH_URL,
            payload=payload,
            headers={"x-api-key": api_key},
        )
        raw_results = data.get("results") or []
        if not isinstance(raw_results, list):
            raise ValueError("Exa response 'results' must be a list")

        results: list[SearchResult] = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            url = item.get("url")
            if not url:
                continue
            snippet = ""
            highlights = item.get("highlights")
            if isinstance(highlights, list):
                snippet = " ".join(
                    str(h) for h in highlights if h is not None and str(h).strip()
                )
            elif isinstance(highlights, str):
                snippet = highlights
            if not snippet:
                snippet = str(
                    item.get("summary")
                    or item.get("snippet")
                    or item.get("text")
                    or ""
                )
            published = item.get("publishedDate")
            if published is None:
                published = item.get("published_date")
            results.append(
                SearchResult(
                    title=str(item.get("title") or ""),
                    url=str(url),
                    snippet=snippet.strip(),
                    published_at=(
                        str(published) if published is not None else None
                    ),
                )
            )
            if len(results) >= max_results:
                break
        return results

    async def _search_tavily(
        self, query: str, max_results: int, include_domains: list[str] | None
    ) -> list[SearchResult]:
        api_key = _secret_value(self.settings.tavily_api_key)
        payload: dict[str, Any] = {
            "api_key": api_key,
            "query": query,
            "max_results": max_results,
        }
        if include_domains:
            payload["include_domains"] = include_domains
        data = await self._post_json(TAVILY_SEARCH_URL, payload=payload)
        raw_results = data.get("results") or []
        if not isinstance(raw_results, list):
            raise ValueError("Tavily response 'results' must be a list")

        results: list[SearchResult] = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            url = item.get("url")
            if not url:
                continue
            snippet = str(item.get("content") or item.get("snippet") or "")
            published = item.get("published_date")
            if published is None:
                published = item.get("publishedDate")
            results.append(
                SearchResult(
                    title=str(item.get("title") or ""),
                    url=str(url),
                    snippet=snippet.strip(),
                    published_at=(
                        str(published) if published is not None else None
                    ),
                )
            )
            if len(results) >= max_results:
                break
        return results

    # -- fetch -----------------------------------------------------------
    async def fetch_page(
        self, url: str, max_chars: int | None = None
    ) -> FetchedPage:
        # shortcut: DNS is checked before connect without IP pinning; add a pinned transport if serving untrusted multi-tenant traffic.
        await asyncio.to_thread(self._validate_url, url)

        limit = self.settings.fetch_max_chars if max_chars is None else max_chars
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("max_chars must be a positive integer")

        timeout = self.settings.fetch_timeout_seconds
        deadline = time.monotonic() + timeout
        max_bytes = self.settings.fetch_max_bytes
        current_url = url.strip()
        redirects = 0

        def _remaining() -> float:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"Fetch timed out after {timeout}s: {current_url}")
            return left

        while True:
            next_url: str | None = None
            try:
                async with self._get_client().stream(
                    "GET",
                    current_url,
                    follow_redirects=False,
                    timeout=_remaining(),
                    headers={"User-Agent": "EvidenceLens/0.1"},
                ) as response:
                    status = _status_code(response)
                    location = _header_value(response, "location")
                    if status in _REDIRECT_STATUSES and location:
                        redirects += 1
                        if redirects > MAX_REDIRECTS:
                            raise ValueError("Too many redirects")
                        next_url = urljoin(current_url, location)
                    else:
                        if status >= 400:
                            raise RuntimeError(
                                f"Fetch failed with HTTP {status} for {current_url}"
                            )
                        final_url = str(
                            getattr(response, "url", current_url) or current_url
                        )
                        # Re-check the final URL after redirects as defense in depth.
                        await asyncio.to_thread(self._validate_url, final_url)

                        content_type_raw = _header_value(response, "content-type")
                        content_type = (
                            (content_type_raw or "").split(";", 1)[0].strip().lower()
                        )
                        if not content_type:
                            raise ValueError(
                                "Response has no Content-Type; only HTML/text pages are supported"
                            )
                        if not (
                            content_type.startswith("text/")
                            or content_type in _ALLOWED_CONTENT_TYPES
                        ):
                            raise ValueError(
                                f"Unsupported Content-Type {content_type!r}; only HTML/text pages are supported"
                            )

                        content_length_raw = _header_value(response, "content-length")
                        declared_length: int | None = None
                        if content_length_raw is not None:
                            try:
                                declared_length = int(str(content_length_raw).strip())
                            except (TypeError, ValueError):
                                declared_length = None
                        if declared_length is not None and declared_length > max_bytes:
                            raise ValueError(
                                f"Response Content-Length {declared_length} exceeds limit {max_bytes}"
                            )

                        chunks: list[bytes] = []
                        total_bytes = 0
                        async for chunk in response.aiter_bytes():
                            _remaining()
                            total_bytes += len(chunk)
                            if total_bytes > max_bytes:
                                raise ValueError(
                                    f"Response body exceeds limit {max_bytes} bytes"
                                )
                            chunks.append(chunk)
                        body_bytes = b"".join(chunks)
                        encoding = getattr(response, "encoding", None) or "utf-8"
                        try:
                            html = body_bytes.decode(str(encoding), errors="replace")
                        except LookupError:
                            html = body_bytes.decode("utf-8", errors="replace")
                        break
            except asyncio.TimeoutError as exc:
                raise TimeoutError(
                    f"Fetch timed out after {timeout}s: {current_url}"
                ) from exc

            if next_url is not None:
                _remaining()
                await asyncio.to_thread(self._validate_url, next_url)
                current_url = next_url

        extracted, title, published_at = await asyncio.to_thread(
            _extract_page_content, html, final_url
        )
        full_text = extracted or ""
        truncated = len(full_text) > limit
        page_text = full_text[:limit] if truncated else full_text

        return FetchedPage(
            url=url.strip(),
            final_url=final_url,
            title=title,
            text=page_text,
            published_at=published_at,
            retrieved_at=datetime.now(timezone.utc),
            char_count=len(page_text),
            truncated=truncated,
        )


WEB_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": (
                "Search the web and return ranked results with titles, URLs, "
                "snippets, and optional publication dates."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query.",
                    },
                    "max_results": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "default": 5,
                        "description": "Number of results to return (1-10).",
                    },
                    "include_domains": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of domains to restrict results to.",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": (
                "Fetch a public HTTP/HTTPS page and extract clean main text "
                "plus title and publication date when available."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Public http or https URL to fetch.",
                    },
                    "max_chars": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional maximum characters of extracted text.",
                    },
                },
                "required": ["url"],
                "additionalProperties": False,
            },
        },
    },
]
