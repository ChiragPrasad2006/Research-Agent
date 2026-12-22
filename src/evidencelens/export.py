"""Deterministic Markdown report export for EvidenceLens Phase 5."""

from __future__ import annotations

from typing import Any

from evidencelens.costs import summarize_stage_costs
from evidencelens.evidence_gate import normalize_url


def _stage_map(stage_outputs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    for stage in stage_outputs:
        if not isinstance(stage, dict):
            continue
        name = stage.get("stage_name")
        if isinstance(name, str) and name:
            mapping[name] = stage
    return mapping


def _payload(stage: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(stage, dict):
        return {}
    payload = stage.get("payload")
    return payload if isinstance(payload, dict) else {}


def _md_cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def _quote_block(text: Any) -> str:
    raw = "" if text is None else str(text)
    lines = raw.splitlines() or [""]
    return "\n".join(f"> {line}" for line in lines)


def _count_primary_sources(claims: list[dict[str, Any]]) -> int:
    urls: set[str] = set()
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        if claim.get("source_tier") != "TIER_1_PRIMARY":
            continue
        url = claim.get("source_url")
        if isinstance(url, str) and url.strip():
            try:
                urls.add(normalize_url(url))
            except ValueError:
                continue
    return len(urls)


def _claim_lines(claim: dict[str, Any]) -> list[str]:
    claim_id = _md_cell(claim.get("claim_id", "?"))
    tier = _md_cell(claim.get("source_tier", "UNKNOWN"))
    source_url = _md_cell(claim.get("source_url", ""))
    published = _md_cell(claim.get("published_at") or "unknown")
    return [
        f"#### Claim `{claim_id}`",
        "",
        f"- **Tier:** `{tier}`",
        f"- **Source:** {source_url}",
        f"- **Published:** {published}",
        "",
        _quote_block(claim.get("exact_excerpt", "")),
        "",
    ]


def _render_claims(
    lines: list[str], claims: list[Any]
) -> None:
    if not claims:
        lines.extend(["No verified claims were recorded.", ""])
        return
    for claim in claims:
        if isinstance(claim, dict):
            lines.extend(_claim_lines(claim))


def render_run_markdown(
    run_record: dict[str, Any], stage_outputs: list[dict[str, Any]]
) -> str:
    """Render a stored run as deterministic Markdown without LLM calls."""
    record = run_record if isinstance(run_record, dict) else {}
    stages = stage_outputs if isinstance(stage_outputs, list) else []
    stage_map = _stage_map(stages)
    summary = summarize_stage_costs(stages)

    run_id = str(record.get("run_id") or "unknown")
    query = str(record.get("query") or "")
    mode = str(record.get("mode") or "UNKNOWN")
    status = str(record.get("status") or "unknown")
    status_lower = status.lower()

    is_baseline = mode.upper() == "BASELINE" or "baseline_report" in stage_map
    is_fast = (not is_baseline) and (
        "fast_path" in stage_map or mode.upper() == "QUICK"
    )

    lines: list[str] = [
        "# EvidenceLens Research Report",
        "",
        "## Run Metadata",
        "",
        f"- **Run ID:** `{_md_cell(run_id)}`",
        f"- **Query:** {_md_cell(query)}",
        f"- **Mode:** `{_md_cell(mode)}`",
        f"- **Status:** `{_md_cell(status)}`",
        (
            f"- **Total tokens:** {summary['total_tokens']} "
            f"({summary['prompt_tokens']} prompt + "
            f"{summary['completion_tokens']} completion)"
        ),
        f"- **Estimated cost (USD):** {summary['total_cost_usd']:.6f}",
        f"- **Latency (ms):** {summary['latency_ms']:.1f}",
    ]
    if not summary["pricing_known"]:
        lines.append(
            "- **Pricing note:** One or more models have unknown pricing; "
            "the USD cost is a lower bound."
        )
    lines.append("")

    incomplete = status_lower not in ("completed", "fast_completed")
    if incomplete:
        lines.extend(
            [
                "## Run Incomplete",
                "",
                f"This run has status `{_md_cell(status)}`. The sections below "
                "show only the data that was persisted before the run stopped.",
                "",
            ]
        )
    if not stages:
        lines.extend(
            [
                "## Graceful Fallback",
                "",
                "No stage outputs were recorded for this run.",
                "",
            ]
        )

    judge = _payload(stage_map.get("judge_verdict"))
    gate = _payload(stage_map.get("evidence_gate"))
    fast = _payload(stage_map.get("fast_path"))
    baseline_report = _payload(stage_map.get("baseline_report"))
    fast_brief = (
        fast.get("brief") if isinstance(fast.get("brief"), dict) else {}
    )

    outcome = "UNKNOWN"
    confidence: Any = None
    primary_count = 0
    thresholds: list[str] = []
    verdict_summary: str | None = None
    stance: str | None = None

    if is_baseline:
        outcome = "BASELINE"
        claims = baseline_report.get("claims")
        primary_count = _count_primary_sources(
            claims if isinstance(claims, list) else []
        )
        raw_summary = baseline_report.get("executive_summary")
        if isinstance(raw_summary, str) and raw_summary.strip():
            verdict_summary = raw_summary
        raw_stance = baseline_report.get("stance")
        if isinstance(raw_stance, str) and raw_stance.strip():
            stance = raw_stance
        elif baseline_report:
            stance = "NEUTRAL"
    elif is_fast:
        if fast:
            outcome = "FAST_PATH"
            claims = fast_brief.get("verified_claims")
            primary_count = _count_primary_sources(
                claims if isinstance(claims, list) else []
            )
            verdict_summary = (
                "Fast path completed without a debate or Judge verdict."
            )
        else:
            outcome = "INCOMPLETE"
            verdict_summary = "Run did not reach completion."
    else:
        if judge:
            outcome = str(judge.get("outcome") or "UNKNOWN")
            confidence = judge.get("confidence")
            raw_count = judge.get(
                "verified_primary_source_count",
                gate.get("verified_primary_source_count", 0),
            )
            try:
                primary_count = int(raw_count or 0)
            except (TypeError, ValueError):
                primary_count = 0
            raw_thresholds = judge.get("conditional_thresholds")
            if isinstance(raw_thresholds, list):
                thresholds = [
                    str(item).strip()
                    for item in raw_thresholds
                    if str(item).strip()
                ]
            raw_summary = judge.get("winning_side_summary")
            if isinstance(raw_summary, str) and raw_summary.strip():
                verdict_summary = raw_summary
        elif gate or incomplete:
            outcome = "INCOMPLETE"
            raw_count = gate.get("verified_primary_source_count", 0)
            try:
                primary_count = int(raw_count or 0)
            except (TypeError, ValueError):
                primary_count = 0

    lines.extend(
        [
            "## Verdict & Confidence",
            "",
            f"- **Outcome:** `{_md_cell(outcome)}`",
            (
                f"- **Confidence:** {float(confidence):.2f}"
                if isinstance(confidence, (int, float))
                else "- **Confidence:** N/A"
            ),
            f"- **Verified primary sources:** {primary_count}",
        ]
    )
    if stance:
        lines.append(f"- **Stance:** {_md_cell(stance)}")
    if verdict_summary:
        lines.extend(["", verdict_summary])
    lines.extend(["", "### Conditional Thresholds", ""])
    if thresholds:
        lines.extend(f"- {threshold}" for threshold in thresholds)
    else:
        lines.append("None.")

    lines.extend(["", "## Rubric Scorecard", ""])
    rubric_scores = judge.get("rubric_scores") if judge else None
    if isinstance(rubric_scores, list) and rubric_scores:
        lines.extend(
            [
                "| Criterion | Pro | Con | Rationale |",
                "| --- | ---: | ---: | --- |",
            ]
        )
        for score in rubric_scores:
            if not isinstance(score, dict):
                continue
            lines.append(
                "| "
                f"{_md_cell(score.get('criterion', ''))} | "
                f"{_md_cell(score.get('pro_score', ''))} | "
                f"{_md_cell(score.get('con_score', ''))} | "
                f"{_md_cell(score.get('rationale', ''))} |"
            )
    else:
        lines.append("No rubric scores were recorded for this run.")

    lines.extend(["", "## Verified Evidence", ""])
    if is_baseline:
        lines.extend(["### Baseline (Neutral)", ""])
        claims = baseline_report.get("claims")
        _render_claims(lines, claims if isinstance(claims, list) else [])
    elif is_fast:
        lines.extend(["### Pro", ""])
        claims = fast_brief.get("verified_claims")
        _render_claims(lines, claims if isinstance(claims, list) else [])
    else:
        for stage_key, heading in (
            ("pro_brief", "### Pro"),
            ("con_brief", "### Con"),
        ):
            lines.extend([heading, ""])
            brief = gate.get(stage_key)
            claims = (
                brief.get("verified_claims")
                if isinstance(brief, dict)
                else []
            )
            _render_claims(lines, claims if isinstance(claims, list) else [])

    lines.extend(["", "## Rejected Claims & Open Gaps", "", "### Rejected Claims", ""])
    rejected_lines: list[str] = []
    if is_baseline:
        rejected_lines.append(
            "Rejected claim details are not persisted for baseline runs."
        )
    elif is_fast:
        dropped = fast_brief.get("dropped_claims")
        if isinstance(dropped, list):
            for item in dropped:
                if not isinstance(item, dict):
                    continue
                rejected_lines.append(
                    f"- **PRO** claim `{_md_cell(item.get('claim_id', '?'))}` "
                    f"from {_md_cell(item.get('source_url', ''))}: "
                    f"`{_md_cell(item.get('reason', 'unknown'))}`"
                )
    else:
        for stage_key, label in (("pro_brief", "PRO"), ("con_brief", "CON")):
            brief = gate.get(stage_key)
            dropped = (
                brief.get("dropped_claims") if isinstance(brief, dict) else []
            )
            if isinstance(dropped, list):
                for item in dropped:
                    if not isinstance(item, dict):
                        continue
                    rejected_lines.append(
                        f"- **{label}** claim "
                        f"`{_md_cell(item.get('claim_id', '?'))}` from "
                        f"{_md_cell(item.get('source_url', ''))}: "
                        f"`{_md_cell(item.get('reason', 'unknown'))}`"
                    )
        raw_rejected = judge.get("rejected_claims") if judge else None
        if isinstance(raw_rejected, list):
            for item in raw_rejected:
                if str(item).strip():
                    rejected_lines.append(
                        f"- **Judge:** {_md_cell(item)}"
                    )
    if rejected_lines:
        lines.extend(rejected_lines)
    else:
        lines.append("None recorded.")

    lines.extend(["", "### Open Gaps", ""])
    gap_lines: list[str] = []
    if is_baseline:
        limitations = baseline_report.get("acknowledged_limitations")
        if isinstance(limitations, list):
            gap_lines.extend(
                f"- {_md_cell(item)}"
                for item in limitations
                if str(item).strip()
            )
    elif is_fast:
        limitations = fast_brief.get("acknowledged_limitations")
        if isinstance(limitations, list):
            gap_lines.extend(
                f"- {_md_cell(item)}"
                for item in limitations
                if str(item).strip()
            )
    else:
        raw_gaps = judge.get("open_gaps") if judge else None
        if isinstance(raw_gaps, list):
            gap_lines.extend(
                f"- {_md_cell(item)}"
                for item in raw_gaps
                if str(item).strip()
            )
        if not gap_lines:
            for stage_key, label in (("pro_brief", "PRO"), ("con_brief", "CON")):
                brief = gate.get(stage_key)
                limitations = (
                    brief.get("acknowledged_limitations")
                    if isinstance(brief, dict)
                    else []
                )
                if isinstance(limitations, list):
                    gap_lines.extend(
                        f"- **{label} limitation:** {_md_cell(item)}"
                        for item in limitations
                        if str(item).strip()
                    )
    if gap_lines:
        lines.extend(gap_lines)
    else:
        lines.append("None recorded.")

    lines.append("")
    return "\n".join(lines)
