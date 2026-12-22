"""Curated technical evaluation cases for the EvidenceLens baseline comparison."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class EvalCase(BaseModel):
    """One evaluation question with its expected debatable classification."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    query: str
    category: str
    expected_debatable: bool


DEFAULT_EVAL_CASES: list[EvalCase] = [
    EvalCase(
        case_id="monolith-microservices",
        query=(
            "Should a startup migrate from a monolith to microservices "
            "before reaching fifty engineers?"
        ),
        category="architecture",
        expected_debatable=True,
    ),
    EvalCase(
        case_id="asyncio-threads",
        query=(
            "Should Python services use asyncio instead of a thread pool "
            "for I/O-bound workloads?"
        ),
        category="concurrency",
        expected_debatable=True,
    ),
    EvalCase(
        case_id="event-sourcing",
        query=(
            "Should a mid-sized order management team adopt event sourcing "
            "instead of a mutable relational state table?"
        ),
        category="data_architecture",
        expected_debatable=True,
    ),
    EvalCase(
        case_id="vector-db-rag",
        query=(
            "Should an ML platform use a dedicated vector database instead "
            "of PostgreSQL full-text search for retrieval-augmented "
            "generation?"
        ),
        category="ai_infrastructure",
        expected_debatable=True,
    ),
    EvalCase(
        case_id="fine-tune-vs-hosted",
        query=(
            "Should a customer support team fine-tune a small open model "
            "instead of calling a larger hosted model?"
        ),
        category="ml_operations",
        expected_debatable=True,
    ),
    EvalCase(
        case_id="kubernetes-default",
        query=(
            "Should a small internal web application be deployed on "
            "Kubernetes by default instead of a single managed container "
            "service?"
        ),
        category="platform_engineering",
        expected_debatable=True,
    ),
    EvalCase(
        case_id="arrow-flight-jdbc",
        query=(
            "Should an internal analytics team adopt Arrow Flight SQL "
            "instead of JDBC for high-volume query traffic?"
        ),
        category="data_transport",
        expected_debatable=True,
    ),
    EvalCase(
        case_id="passkeys-totp",
        query=(
            "Should a security team require passkeys instead of TOTP codes "
            "for employee authentication?"
        ),
        category="security",
        expected_debatable=True,
    ),
    EvalCase(
        case_id="tracing-jit-aot",
        query=(
            "Should a compiler team invest in a tracing JIT instead of an "
            "ahead-of-time optimizing compiler for a new dynamic language?"
        ),
        category="compilers",
        expected_debatable=True,
    ),
    EvalCase(
        case_id="python-match-version",
        query=(
            "Which Python version first introduced structural pattern "
            "matching with the match statement?"
        ),
        category="factual_control",
        expected_debatable=False,
    ),
]
