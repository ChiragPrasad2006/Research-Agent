"""Single-agent baseline control group for EvidenceLens Phase 5."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from evidencelens.agent import (
    ToolTraceEntry,
    _accumulate_usage,
    _assistant_tool_message,
    _cap_fetched_pages,
    _execute_tool_call,
)
from evidencelens.costs import estimate_usage_cost
from evidencelens.evidence_gate import (
    gate_brief,
    normalize_url,
)
from evidencelens.llm_client import HybridLLMClient, LLMUsage
from evidencelens.schemas import ArgumentBrief, EvidenceClaim, SourceTier
from evidencelens.storage import EvidenceStore as Storage
from evidencelens.tools.web import WEB_TOOL_SCHEMAS, FetchedPage, WebToolkit

BaselineRole = Literal["advocate", "skeptic", "framer", "judge"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BaselineReport(_StrictModel):
    """Single-agent research report with claims subject to the quote gate."""

    query: str
    model_used: str
    stance: str
    executive_summary: str
    claims: list[EvidenceClaim]
    acknowledged_limitations: list[str]


class BaselineRunResult(_StrictModel):
    """Baseline report plus deterministic gate outcomes and diagnostics."""

    run_id: str
    query: str
    report: BaselineReport
    verified_claims: list[EvidenceClaim]
    dropped_claims: list[dict[str, Any]]
    verified_primary_source_count: int
    tool_traces: list[ToolTraceEntry]
    total_usage: LLMUsage
    estimated_cost_usd: float
    latency_ms: float


def _initial_messages(query: str) -> list[dict[str, Any]]:
    system_prompt = (
        "You are a single neutral research agent for EvidenceLens. "
        "Investigate the research question in a balanced way using the "
        "provided web tools. Find credible primary sources, fetch their "
        "pages, and record exact quotes and publication dates. Do not invent "
        "sources. Do not argue for a preselected side. When you have enough "
        "evidence, reply with a short summary and no tool calls."
    )
    user_prompt = (
        f"Research question: {query}\n\n"
        "Use search_web to find sources and fetch_page to read the most "
        "relevant pages. Prefer primary sources. Keep exact wording for "
        "quotes you may use.\n\n"
        "RULE: After search_web, call fetch_page on the strongest URLs "
        "before finalizing. Copy every exact_excerpt verbatim from fetched "
        "page text with no Markdown backticks or reformatting. Claims based "
        "only on search snippets are rejected by the deterministic verifier."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _finalization_prompts(
    query: str,
    expected_model: str,
    tool_messages: list[dict[str, Any]],
    fetched_pages: dict[str, FetchedPage],
) -> tuple[str, str]:
    system_prompt = (
        "You are the neutral research agent for EvidenceLens. Return ONLY "
        "one JSON object that matches the BaselineReport schema. Do not "
        "include markdown fences or extra text. "
        f"query must be {json.dumps(query, ensure_ascii=False)}. "
        f"model_used must be '{expected_model}'. "
        "Set stance to 'NEUTRAL' and write a balanced executive_summary. "
        "Every claim must include a verbatim exact_excerpt copied "
        "character-for-character from a fetched page's text field, with its "
        "source_url, retrieved_at ISO timestamp, and source_tier. Do not "
        "invent quotes or sources. If evidence is limited, say so in "
        "acknowledged_limitations (MUST be a JSON array of strings, or [] if "
        "none — never a plain string). "
        "STRICT CITATION RULES: "
        "1. Cite ONLY URLs listed in 'Allowed fetched URLs' (returned by "
        "fetch_page). "
        "2. NEVER cite search-result snippets or unfetched URLs — they are "
        "rejected by the deterministic verifier. "
        "3. NEVER add Markdown backticks, surrounding quotes, bullet "
        "prefixes, ellipses, or reformatting inside exact_excerpt; copy "
        "plain contiguous substrings straight from the fetched page's text."
    )
    schema = json.dumps(BaselineReport.model_json_schema(), ensure_ascii=False)
    observations: list[dict[str, Any]] = []
    for message in tool_messages:
        raw_content = message.get("content", "")
        try:
            parsed: Any = json.loads(raw_content)
        except Exception:  # noqa: BLE001
            parsed = raw_content
        if (
            message.get("name") == "fetch_page"
            and isinstance(parsed, dict)
            and parsed.get("ok") is True
        ):
            continue
        observations.append({"tool": message.get("name"), "result": parsed})
    unique_pages, allowed_urls = _cap_fetched_pages(fetched_pages)
    user_prompt = (
        f"Research question: {query}\n"
        f"Required model_used value: {expected_model}\n\n"
        "Allowed fetched URLs (cite ONLY from this list; NEVER cite "
        "search-result snippets or unfetched URLs):\n"
        f"{json.dumps(allowed_urls, ensure_ascii=False)}\n\n"
        "Search results and tool errors (for discovery context only — do NOT "
        "copy excerpts from search snippets):\n"
        f"{json.dumps(observations, ensure_ascii=False, default=str)}\n\n"
        "Fetched pages (deduplicated, capped for synthesis):\n"
        f"{json.dumps(unique_pages, ensure_ascii=False, default=str)}\n\n"
        "BaselineReport JSON schema:\n"
        f"{schema}\n\n"
        "Write the final BaselineReport now."
    )
    return system_prompt, user_prompt


def _count_primary_sources(claims: list[EvidenceClaim]) -> int:
    unique_urls: set[str] = set()
    for claim in claims:
        if claim.source_tier != SourceTier.TIER_1_PRIMARY:
            continue
        try:
            unique_urls.add(normalize_url(claim.source_url))
        except ValueError:
            continue
    return len(unique_urls)


async def run_baseline_research(
    query: str,
    client: HybridLLMClient,
    toolkit: WebToolkit,
    *,
    role: BaselineRole = "skeptic",
    max_steps: int | None = None,
    storage: Storage | None = None,
) -> BaselineRunResult:
    """Run one neutral research agent and apply the deterministic quote gate."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if role not in ("advocate", "skeptic", "framer", "judge"):
        raise ValueError(
            f"Unknown baseline role: {role!r}. Expected advocate, skeptic, "
            "framer, or judge."
        )

    step_limit = (
        max_steps if max_steps is not None else client.settings.max_agent_steps
    )
    if (
        not isinstance(step_limit, int)
        or isinstance(step_limit, bool)
        or step_limit < 1
    ):
        raise ValueError("max_steps must be a positive integer")

    cleaned_query = query.strip()
    run_id = uuid4().hex
    expected_model = client.model_for_role(role)
    total_usage = LLMUsage(model=expected_model)
    fetched_pages: dict[str, FetchedPage] = {}
    tool_traces: list[ToolTraceEntry] = []
    tool_messages: list[dict[str, Any]] = []

    if storage is not None:
        storage.create_run(run_id, cleaned_query, "BASELINE")

    try:
        messages = _initial_messages(cleaned_query)
        for step in range(1, step_limit + 1):
            response = await client.complete_with_tools(
                role=role,
                messages=messages,
                tools=WEB_TOOL_SCHEMAS,
            )
            _accumulate_usage(total_usage, response.usage)

            if not response.tool_calls:
                if response.content:
                    messages.append(
                        {"role": "assistant", "content": response.content}
                    )
                break

            messages.append(
                _assistant_tool_message(response.content, response.tool_calls)
            )
            step_results = await asyncio.gather(
                *(
                    _execute_tool_call(step, tool_call, toolkit, fetched_pages)
                    for tool_call in response.tool_calls
                )
            )
            for trace, tool_message in step_results:
                tool_traces.append(trace)
                tool_messages.append(tool_message)
                messages.append(tool_message)

        system_prompt, user_prompt = _finalization_prompts(
            cleaned_query, expected_model, tool_messages, fetched_pages
        )
        synthesis_overrides: dict[str, Any] | None = None
        if "nemotron-3.5-super-vl" in expected_model.lower():
            synthesis_overrides = {"extra_body": {"reasoning_effort": "none"}}
        report, final_usage = await client.complete_structured(
            role=role,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=BaselineReport,
            sampling_overrides=synthesis_overrides,
        )
        _accumulate_usage(total_usage, final_usage)

        updates: dict[str, Any] = {}
        if report.query != cleaned_query:
            updates["query"] = cleaned_query
        if report.model_used != expected_model:
            updates["model_used"] = expected_model
        if updates:
            report = report.model_copy(update=updates)

        gated = gate_brief(
            ArgumentBrief(
                side="PRO",
                model_used=expected_model,
                claims=list(report.claims),
                strongest_point=report.executive_summary,
                acknowledged_limitations=list(report.acknowledged_limitations),
            ),
            fetched_pages,
        )
        verified_claims = list(gated.verified_claims)
        dropped_claims = [
            dropped.model_dump(mode="json")
            for dropped in gated.dropped_claims
        ]
        report = report.model_copy(update={"claims": verified_claims})

        estimated_cost_usd = estimate_usage_cost(total_usage).total_cost_usd
        result = BaselineRunResult(
            run_id=run_id,
            query=cleaned_query,
            report=report,
            verified_claims=verified_claims,
            dropped_claims=dropped_claims,
            verified_primary_source_count=_count_primary_sources(
                verified_claims
            ),
            tool_traces=tool_traces,
            total_usage=total_usage,
            estimated_cost_usd=estimated_cost_usd,
            latency_ms=total_usage.latency_ms,
        )

        if storage is not None:
            storage.save_stage_output(
                run_id,
                "baseline_report",
                report,
                model_used=report.model_used,
                prompt_tokens=total_usage.prompt_tokens,
                completion_tokens=total_usage.completion_tokens,
                latency_ms=total_usage.latency_ms,
            )
            storage.update_run_status(run_id, "completed")
        return result
    except asyncio.CancelledError:
        raise
    except Exception:
        if storage is not None:
            try:
                storage.update_run_status(run_id, "failed")
            except Exception:  # noqa: BLE001 - status update is best effort
                pass
        raise
