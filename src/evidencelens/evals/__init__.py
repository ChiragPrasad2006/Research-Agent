"""Offline evaluation harness for EvidenceLens Phase 5."""

from __future__ import annotations

from evidencelens.evals.dataset import DEFAULT_EVAL_CASES, EvalCase
from evidencelens.evals.runner import (
    CaseComparison,
    EvalAggregate,
    EvalSuiteReport,
    SystemMetrics,
    render_eval_markdown,
    run_eval_suite,
)

__all__ = [
    "CaseComparison",
    "DEFAULT_EVAL_CASES",
    "EvalAggregate",
    "EvalCase",
    "EvalSuiteReport",
    "SystemMetrics",
    "render_eval_markdown",
    "run_eval_suite",
]
