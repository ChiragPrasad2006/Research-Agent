# EvidenceLens Evaluation Report

- **Generated at:** 2026-12-22T21:06:57.891717+00:00
- **Cases:** 10

## Aggregate Comparison

| Metric | Baseline | Debate |
| --- | ---: | ---: |
| Cases total | 10 | 10 |
| Cases succeeded | 10 | 10 |
| Avg quote verification rate | 0.73 | 0.63 |
| Avg unsupported claim rate | 0.27 | 0.37 |
| Avg verified primary sources | 0.80 | 2.00 |
| Avg latency (ms) | 54291.1 | 174314.2 |
| Total estimated cost (USD) | 0.000000 | 0.025314 |

## Per-Case Results

| Case | Query | Debatable (expected / detected) | Baseline verified/submitted | Baseline quote rate | Baseline primary sources | Baseline cost (USD) | Debate verified/submitted | Debate quote rate | Debate primary sources | Debate cost (USD) | Verdict | Confidence | Errors |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| monolith-microservices | Should a startup migrate from a monolith to microservices before reaching fifty engineers? | True / True | 9/9 | 1.00 | 0 | 0.000000 | 10/20 | 0.50 | 1 | 0.002099 | CON | 0.88 | - |
| asyncio-threads | Should Python services use asyncio instead of a thread pool for I/O-bound workloads? | True / True | 3/6 | 0.50 | 2 | 0.000000 | 10/20 | 0.50 | 4 | 0.003821 | CONDITIONAL | 0.61 | - |
| event-sourcing | Should a mid-sized order management team adopt event sourcing instead of a mutable relational state table? | True / True | 4/7 | 0.57 | 1 | 0.000000 | 18/24 | 0.75 | 5 | 0.003454 | CONDITIONAL | 0.86 | - |
| vector-db-rag | Should an ML platform use a dedicated vector database instead of PostgreSQL full-text search for retrieval-augmented generation? | True / True | 3/6 | 0.50 | 0 | 0.000000 | 9/14 | 0.64 | 1 | 0.003023 | CONDITIONAL | 0.62 | - |
| fine-tune-vs-hosted | Should a customer support team fine-tune a small open model instead of calling a larger hosted model? | True / True | 9/11 | 0.82 | 1 | 0.000000 | 10/14 | 0.71 | 0 | 0.003572 | CONDITIONAL | 0.78 | - |
| kubernetes-default | Should a small internal web application be deployed on Kubernetes by default instead of a single managed container service? | True / True | 7/7 | 1.00 | 1 | 0.000000 | 15/22 | 0.68 | 5 | 0.001703 | CON | 0.78 | - |
| arrow-flight-jdbc | Should an internal analytics team adopt Arrow Flight SQL instead of JDBC for high-volume query traffic? | True / True | 8/8 | 1.00 | 1 | 0.000000 | 12/18 | 0.67 | 1 | 0.002172 | CONDITIONAL | 0.84 | - |
| passkeys-totp | Should a security team require passkeys instead of TOTP codes for employee authentication? | True / True | 7/8 | 0.88 | 2 | 0.000000 | 7/11 | 0.64 | 1 | 0.003761 | CONDITIONAL | 0.62 | - |
| tracing-jit-aot | Should a compiler team invest in a tracing JIT instead of an ahead-of-time optimizing compiler for a new dynamic language? | True / True | 5/5 | 1.00 | 0 | 0.000000 | 5/15 | 0.33 | 0 | 0.001527 | INSUFFICIENT_EVIDENCE | 0.96 | - |
| python-match-version | Which Python version first introduced structural pattern matching with the match statement? | False / False | 0/3 | 0.00 | 0 | 0.000000 | 5/6 | 0.83 | 2 | 0.000181 | - | - | - |
