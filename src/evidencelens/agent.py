"""Bounded single-agent tool-calling research loop for EvidenceLens Phase 2."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from evidencelens.llm_client import (
    HybridLLMClient,
    LLMUsage,
    ToolCallRequest,
)
from evidencelens.schemas import ArgumentBrief, ResearchFrame
from evidencelens.storage import EvidenceStore as Storage
from evidencelens.tools.web import WEB_TOOL_SCHEMAS, FetchedPage, WebToolkit


class ToolTraceEntry(BaseModel):
    """One tool call attempt and its outcome."""

    model_config = ConfigDict(extra="forbid")

    step: int
    tool_name: str
    arguments: dict[str, Any]
    ok: bool
    error: str | None
    duration_ms: float


class AgentRunResult(BaseModel):
    """Final agent brief plus ground-truth pages and diagnostics."""

    model_config = ConfigDict(extra="forbid")

    brief: ArgumentBrief
    fetched_pages: dict[str, FetchedPage]
    tool_traces: list[ToolTraceEntry]
    total_usage: LLMUsage
    steps_used: int


def _accumulate_usage(total: LLMUsage, usage: LLMUsage) -> None:
    total.prompt_tokens += usage.prompt_tokens
    total.completion_tokens += usage.completion_tokens
    total.latency_ms += usage.latency_ms


def _tool_message(tool_call: ToolCallRequest, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": tool_call.id,
        "name": tool_call.name,
        "content": json.dumps(payload, ensure_ascii=False, default=str),
    }


def _assistant_tool_message(content: str | None, tool_calls: list[ToolCallRequest]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments_json},
            }
            for tc in tool_calls
        ],
    }


async def _dispatch_tool(
    tool_name: str,
    args: dict[str, Any],
    toolkit: WebToolkit,
    fetched_pages: dict[str, FetchedPage],
) -> dict[str, Any]:
    if tool_name == "search_web":
        if "query" not in args:
            raise ValueError("search_web requires 'query'")
        query = args.get("query")
        max_results = args.get("max_results", 5)
        include_domains = args.get("include_domains")
        if include_domains is not None and not isinstance(include_domains, list):
            raise ValueError("include_domains must be a list of strings")
        results = await toolkit.search_web(
            query=query,
            max_results=max_results,
            include_domains=include_domains,
        )
        return {
            "ok": True,
            "results": [result.model_dump(mode="json") for result in results],
        }

    if tool_name == "fetch_page":
        url = args.get("url")
        if not isinstance(url, str) or not url.strip():
            raise ValueError("fetch_page requires a non-empty 'url'")
        max_chars = args.get("max_chars")
        if isinstance(max_chars, int) and not isinstance(max_chars, bool) and max_chars > 0:
            max_chars = min(max_chars, toolkit.settings.fetch_max_chars)
        page = await toolkit.fetch_page(url, max_chars=max_chars)
        fetched_pages[page.url] = page
        if page.final_url != page.url:
            fetched_pages[page.final_url] = page
        return {"ok": True, "page": page.model_dump(mode="json")}

    raise ValueError(f"Unknown tool: {tool_name!r}")


async def _execute_tool_call(
    step: int,
    tool_call: ToolCallRequest,
    toolkit: WebToolkit,
    fetched_pages: dict[str, FetchedPage],
) -> tuple[ToolTraceEntry, dict[str, Any]]:
    started = time.perf_counter()
    raw_arguments = (tool_call.arguments_json or "").strip()
    try:
        arguments = json.loads(raw_arguments) if raw_arguments else {}
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
    except Exception as exc:  # noqa: BLE001 - malformed model output is recoverable
        duration_ms = (time.perf_counter() - started) * 1000.0
        error = f"Invalid JSON arguments: {exc}"
        trace = ToolTraceEntry(
            step=step,
            tool_name=tool_call.name,
            arguments={},
            ok=False,
            error=error,
            duration_ms=duration_ms,
        )
        return trace, _tool_message(tool_call, {"ok": False, "error": error})

    try:
        payload = await _dispatch_tool(
            tool_call.name, arguments, toolkit, fetched_pages
        )
    except Exception as exc:  # noqa: BLE001 - tool failures recover in-band
        duration_ms = (time.perf_counter() - started) * 1000.0
        error = f"{type(exc).__name__}: {exc}"
        trace = ToolTraceEntry(
            step=step,
            tool_name=tool_call.name,
            arguments=arguments,
            ok=False,
            error=error,
            duration_ms=duration_ms,
        )
        return trace, _tool_message(tool_call, {"ok": False, "error": error})

    duration_ms = (time.perf_counter() - started) * 1000.0
    trace = ToolTraceEntry(
        step=step,
        tool_name=tool_call.name,
        arguments=arguments,
        ok=True,
        error=None,
        duration_ms=duration_ms,
    )
    return trace, _tool_message(tool_call, payload)


def _initial_messages(
    role: Literal["advocate", "skeptic"],
    frame: ResearchFrame,
    side: str,
    thesis: str,
) -> list[dict[str, Any]]:
    if role == "advocate":
        role_instruction = (
            "You are the ADVOCATE (PRO) research agent in EvidenceLens. "
            "Investigate the PRO thesis using the provided web tools. Find "
            "credible primary sources, fetch their pages, and record exact "
            "quotes and publication dates. Do not invent sources. When you "
            "have enough evidence, reply with a short summary and no tool calls."
        )
    else:
        role_instruction = (
            "You are the SKEPTIC (CON) research agent in EvidenceLens. "
            "Investigate the CON thesis and look for counter-evidence, "
            "contradicting data, and failure modes using the provided web "
            "tools. Find credible primary sources, fetch their pages, and "
            "record exact quotes and publication dates. Do not invent "
            "sources. When you have enough evidence, reply with a short "
            "summary and no tool calls."
        )
    system_prompt = role_instruction
    user_prompt = (
        f"Research question: {frame.query}\n"
        f"Side: {side}\n"
        f"Thesis to investigate: {thesis}\n"
        f"Rubric criteria: {json.dumps(frame.rubric_criteria, ensure_ascii=False)}\n\n"
        "Use search_web to find sources and fetch_page to read the most "
        "relevant pages. Prefer primary sources. Keep exact wording for "
        "quotes you may use.\n\n"
        "RULE: After search_web, call fetch_page on the strongest URLs "
        "before finalizing. Copy every exact_excerpt verbatim from fetched "
        "page text. Claims based only on search snippets are rejected by the "
        "deterministic verifier."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _finalization_prompts(
    role: Literal["advocate", "skeptic"],
    frame: ResearchFrame,
    side: str,
    expected_model: str,
    tool_messages: list[dict[str, Any]],
    fetched_pages: dict[str, FetchedPage],
) -> tuple[str, str]:
    agent_label = "ADVOCATE (PRO)" if role == "advocate" else "SKEPTIC (CON)"
    system_prompt = (
        f"You are the {agent_label} research agent for EvidenceLens. Return "
        "ONLY one JSON object that matches the ArgumentBrief schema. Do not "
        "include markdown fences or extra text. "
        f"side must be '{side}'. model_used must be '{expected_model}'. "
        "Every claim must include a verbatim exact_excerpt copied from a "
        "fetched page, with its source_url, retrieved_at ISO timestamp, and "
        "source_tier. Do not invent quotes or sources. If evidence is limited, "
        "say so in acknowledged_limitations. Only include claims whose "
        "exact_excerpt is copied verbatim from fetch_page results; "
        "snippet-only claims are rejected by the deterministic verifier."
    )
    schema = json.dumps(ArgumentBrief.model_json_schema(), ensure_ascii=False)
    observations: list[dict[str, Any]] = []
    for message in tool_messages:
        raw_content = message.get("content", "")
        try:
            parsed: Any = json.loads(raw_content)
        except Exception:  # noqa: BLE001
            parsed = raw_content
        # Full fetched page bodies are included once below to avoid duplicating 12k pages.
        if (
            message.get("name") == "fetch_page"
            and isinstance(parsed, dict)
            and parsed.get("ok") is True
        ):
            continue
        observations.append({"tool": message.get("name"), "result": parsed})
    seen_pages: set[int] = set()
    unique_pages: list[dict[str, Any]] = []
    for page in fetched_pages.values():
        if id(page) in seen_pages:
            continue
        seen_pages.add(id(page))
        unique_pages.append(page.model_dump(mode="json"))
    user_prompt = (
        f"Research question: {frame.query}\n"
        f"Side: {side}\n"
        f"Rubric criteria: {json.dumps(frame.rubric_criteria, ensure_ascii=False)}\n"
        f"Required model_used value: {expected_model}\n\n"
        "Search results and tool errors:\n"
        f"{json.dumps(observations, ensure_ascii=False, default=str)}\n\n"
        "Fetched pages (deduplicated):\n"
        f"{json.dumps(unique_pages, ensure_ascii=False, default=str)}\n\n"
        "ArgumentBrief JSON schema:\n"
        f"{schema}\n\n"
        "Write the final ArgumentBrief for this side."
    )
    return system_prompt, user_prompt


async def run_research_agent(
    role: Literal["advocate", "skeptic"],
    frame: ResearchFrame,
    client: HybridLLMClient,
    toolkit: WebToolkit,
    *,
    max_steps: int | None = None,
    storage: Storage | None = None,
    run_id: str | None = None,
) -> AgentRunResult:
    """Run one bounded research agent loop, then finalize into an ArgumentBrief."""
    if role not in ("advocate", "skeptic"):
        raise ValueError(
            f"Unknown agent role: {role!r}. Expected 'advocate' or 'skeptic'."
        )

    if role == "advocate":
        expected_side = "PRO"
        thesis = frame.pro_thesis
    else:
        expected_side = "CON"
        thesis = frame.con_thesis

    step_limit = (
        max_steps if max_steps is not None else client.settings.max_agent_steps
    )
    if (
        not isinstance(step_limit, int)
        or isinstance(step_limit, bool)
        or step_limit < 1
    ):
        raise ValueError("max_steps must be a positive integer")

    expected_model = client.model_for_role(role)
    total_usage = LLMUsage(model=expected_model)
    fetched_pages: dict[str, FetchedPage] = {}
    tool_traces: list[ToolTraceEntry] = []
    tool_messages: list[dict[str, Any]] = []

    messages = _initial_messages(role, frame, expected_side, thesis)
    steps_used = 0

    for step in range(1, step_limit + 1):
        steps_used = step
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
        role, frame, expected_side, expected_model, tool_messages, fetched_pages
    )
    brief, final_usage = await client.complete_structured(
        role=role,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_model=ArgumentBrief,
    )
    _accumulate_usage(total_usage, final_usage)

    if brief.side != expected_side:
        raise ValueError(
            f"Structured brief returned side {brief.side!r}, "
            f"expected {expected_side!r} for role {role!r}"
        )
    if brief.model_used != expected_model:
        brief = brief.model_copy(update={"model_used": expected_model})

    if storage is not None and run_id is not None:
        storage.save_stage_output(
            run_id,
            f"agent_{role}",
            brief,
            model_used=brief.model_used,
            prompt_tokens=total_usage.prompt_tokens,
            completion_tokens=total_usage.completion_tokens,
            latency_ms=total_usage.latency_ms,
        )

    return AgentRunResult(
        brief=brief,
        fetched_pages=fetched_pages,
        tool_traces=tool_traces,
        total_usage=total_usage,
        steps_used=steps_used,
    )
