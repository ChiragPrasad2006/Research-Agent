"""Stage 3: pure-Python deterministic evidence gate (zero LLM calls)."""

from __future__ import annotations

import re
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict

from evidencelens.schemas import ArgumentBrief, EvidenceClaim, SourceTier
from evidencelens.tools.web import FetchedPage

MIN_EXCERPT_CHARS = 15

_TRACKING_PARAMS = frozenset({"fbclid", "gclid", "ref", "source"})

_CHAR_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
    }
)
_WS_RE = re.compile(r"\s+")

_TIER_1_DOMAINS = frozenset(
    {
        "learn.microsoft.com",
        "github.com",
        "peps.python.org",
        "rfc-editor.org",
        "w3.org",
        "ietf.org",
        "sqlite.org",
        "postgresql.org",
        "pytorch.org",
        "kubernetes.io",
    }
)
_TIER_2_DOMAINS = frozenset(
    {
        "lwn.net",
        "martinfowler.com",
        "infoq.com",
        "arstechnica.com",
        "thenewstack.io",
        "arxiv.org",
        "openreview.net",
        "substack.com",
        "cloudflare.com",
        "tailscale.com",
        "huggingface.co",
    }
)
_TIER_3_DOMAINS = frozenset(
    {
        "reddit.com",
        "news.ycombinator.com",
        "stackoverflow.com",
        "quora.com",
        "medium.com",
        "x.com",
        "twitter.com",
        "youtube.com",
        "wikipedia.org",
    }
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DroppedClaim(_StrictModel):
    side: Literal["PRO", "CON"]
    claim_id: str
    source_url: str
    reason: Literal[
        "invalid_url",
        "page_not_fetched",
        "excerpt_too_short",
        "excerpt_not_found",
        "duplicate_claim",
    ]


class GatedBrief(_StrictModel):
    side: Literal["PRO", "CON"]
    model_used: str
    verified_claims: list[EvidenceClaim]
    dropped_claims: list[DroppedClaim]
    strongest_point: str
    acknowledged_limitations: list[str]


class EvidenceGateResult(_StrictModel):
    pro_brief: GatedBrief
    con_brief: GatedBrief
    unique_verified_urls: list[str]
    verified_primary_source_count: int
    total_claims_submitted: int
    total_claims_verified: int
    total_claims_dropped: int


def normalize_url(url: str) -> str:
    """Validate and canonicalize an http(s) URL for deterministic matching."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL must be a non-empty string")
    try:
        parsed = urlsplit(url.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid URL: {url!r}") from exc

    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {scheme!r}")

    hostname = (parsed.hostname or "").strip().rstrip(".").lower()
    if not hostname:
        raise ValueError(f"URL has no hostname: {url!r}")

    host_part = f"[{hostname}]" if ":" in hostname else hostname
    netloc = host_part
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in URL: {url!r}") from exc
    if port is not None and not (
        (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    ):
        netloc = f"{host_part}:{port}"

    path = parsed.path or ""
    if path == "/":
        path = ""
    elif path.endswith("/"):
        path = path.rstrip("/")

    pairs = parse_qsl(parsed.query, keep_blank_values=True)
    filtered = [
        (key, value)
        for key, value in pairs
        if not key.lower().startswith("utm_")
        and key.lower() not in _TRACKING_PARAMS
    ]
    filtered.sort(key=lambda item: (item[0], item[1]))
    query = urlencode(filtered)

    return urlunsplit((scheme, netloc, path, query, ""))


def _host_matches(hostname: str, domain: str) -> bool:
    return hostname == domain or hostname.endswith("." + domain)


def classify_source_tier(url: str) -> SourceTier:
    """Deterministically classify a source URL into a source tier."""
    try:
        parsed = urlsplit(url.strip())
    except (AttributeError, ValueError):
        return SourceTier.TIER_3_SECONDARY
    hostname = (parsed.hostname or "").strip().rstrip(".").lower()
    if not hostname:
        return SourceTier.TIER_3_SECONDARY

    if (
        hostname.startswith("docs.")
        or hostname.startswith("developer.")
        or hostname.endswith(".readthedocs.io")
        or hostname.endswith(".gov")
        or hostname.endswith(".edu")
        or any(_host_matches(hostname, domain) for domain in _TIER_1_DOMAINS)
    ):
        return SourceTier.TIER_1_PRIMARY

    if (
        hostname.startswith("engineering.")
        or hostname.startswith("blog.")
        or any(_host_matches(hostname, domain) for domain in _TIER_2_DOMAINS)
    ):
        return SourceTier.TIER_2_INDEPENDENT

    if any(_host_matches(hostname, domain) for domain in _TIER_3_DOMAINS):
        return SourceTier.TIER_3_SECONDARY
    return SourceTier.TIER_3_SECONDARY


def normalize_text(text: str) -> str:
    """Normalize Unicode punctuation and whitespace for exact comparison."""
    if not text:
        return ""
    translated = text.translate(_CHAR_TRANSLATION)
    return _WS_RE.sub(" ", translated).strip().lower()


def verify_excerpt(excerpt: str, page_text: str, min_chars: int = MIN_EXCERPT_CHARS) -> bool:
    """Return True only when the normalized excerpt appears in the page text."""
    normalized_excerpt = normalize_text(excerpt)
    if len(normalized_excerpt) < min_chars:
        return False
    return normalized_excerpt in normalize_text(page_text)


def _build_page_lookup(fetched_pages: dict[str, FetchedPage]) -> dict[str, FetchedPage]:
    lookup: dict[str, FetchedPage] = {}
    for key, page in fetched_pages.items():
        for candidate in (key, page.url, page.final_url):
            try:
                lookup[normalize_url(candidate)] = page
            except ValueError:
                continue
    return lookup


def gate_brief(
    brief: ArgumentBrief,
    fetched_pages: dict[str, FetchedPage],
) -> GatedBrief:
    """Verify every claim against cached fetched page text, in pure Python."""
    lookup = _build_page_lookup(fetched_pages)
    verified: list[EvidenceClaim] = []
    dropped: list[DroppedClaim] = []
    seen: set[tuple[str, str]] = set()

    for claim in brief.claims:
        try:
            claimed_url = normalize_url(claim.source_url)
        except ValueError:
            dropped.append(
                DroppedClaim(
                    side=brief.side,
                    claim_id=claim.claim_id,
                    source_url=claim.source_url,
                    reason="invalid_url",
                )
            )
            continue

        page = lookup.get(claimed_url)
        if page is None:
            dropped.append(
                DroppedClaim(
                    side=brief.side,
                    claim_id=claim.claim_id,
                    source_url=claim.source_url,
                    reason="page_not_fetched",
                )
            )
            continue

        norm_excerpt = normalize_text(claim.exact_excerpt)
        if len(norm_excerpt) < MIN_EXCERPT_CHARS:
            dropped.append(
                DroppedClaim(
                    side=brief.side,
                    claim_id=claim.claim_id,
                    source_url=claim.source_url,
                    reason="excerpt_too_short",
                )
            )
            continue

        if norm_excerpt not in normalize_text(page.text):
            dropped.append(
                DroppedClaim(
                    side=brief.side,
                    claim_id=claim.claim_id,
                    source_url=claim.source_url,
                    reason="excerpt_not_found",
                )
            )
            continue

        try:
            canonical_url = normalize_url(page.final_url)
            canonical_source_url = page.final_url
        except ValueError:
            canonical_url = normalize_url(page.url)
            canonical_source_url = page.url
        dedup_key = (canonical_url, norm_excerpt)
        if dedup_key in seen:
            dropped.append(
                DroppedClaim(
                    side=brief.side,
                    claim_id=claim.claim_id,
                    source_url=claim.source_url,
                    reason="duplicate_claim",
                )
            )
            continue
        seen.add(dedup_key)

        verified.append(
            EvidenceClaim(
                claim_id=claim.claim_id,
                claim_text=claim.claim_text,
                source_url=canonical_source_url,
                exact_excerpt=claim.exact_excerpt,
                published_at=claim.published_at or page.published_at,
                retrieved_at=claim.retrieved_at,
                source_tier=classify_source_tier(canonical_source_url),
                quote_verified=True,
            )
        )

    return GatedBrief(
        side=brief.side,
        model_used=brief.model_used,
        verified_claims=verified,
        dropped_claims=dropped,
        strongest_point=brief.strongest_point,
        acknowledged_limitations=brief.acknowledged_limitations,
    )


def run_evidence_gate(
    pro_brief: ArgumentBrief,
    con_brief: ArgumentBrief,
    fetched_pages: dict[str, FetchedPage],
) -> EvidenceGateResult:
    """Gate both briefs against the combined fetched-page pool."""
    gated_pro = gate_brief(pro_brief, fetched_pages)
    gated_con = gate_brief(con_brief, fetched_pages)

    unique_urls: list[str] = []
    seen_urls: set[str] = set()
    for gated in (gated_pro, gated_con):
        for claim in gated.verified_claims:
            normalized = normalize_url(claim.source_url)
            if normalized not in seen_urls:
                seen_urls.add(normalized)
                unique_urls.append(normalized)

    primary_count = sum(
        1
        for url in unique_urls
        if classify_source_tier(url) == SourceTier.TIER_1_PRIMARY
    )
    submitted = len(pro_brief.claims) + len(con_brief.claims)
    verified = len(gated_pro.verified_claims) + len(gated_con.verified_claims)
    dropped = len(gated_pro.dropped_claims) + len(gated_con.dropped_claims)

    return EvidenceGateResult(
        pro_brief=gated_pro,
        con_brief=gated_con,
        unique_verified_urls=unique_urls,
        verified_primary_source_count=primary_count,
        total_claims_submitted=submitted,
        total_claims_verified=verified,
        total_claims_dropped=dropped,
    )
