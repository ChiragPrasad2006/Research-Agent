# EvidenceLens

An evidence-driven adversarial research engine built in plain Python `asyncio` (no LangGraph or agent frameworks). Instead of summarizing the top search results, EvidenceLens splits debatable technical questions into opposing **Advocate (Pro)** and **Skeptic (Con)** investigations, strips unverified quotes deterministically in Python, and forces a blinded Judge to score both briefs against a rubric.

**Status:** `v1.0.0` · **168 offline tests passing** (0 warnings) · **10/10 live benchmark completion** (0 errors)

---

## Architecture

```mermaid
flowchart TD
    U["User Query + Mode<br/>(QUICK / STANDARD / DEEP)"] --> F["1. Framer (OpenRouter)<br/>Builds Pro/Con Theses & 3-5 Rubric Criteria"]

    F -->|"Non-debatable lookup"| FAST["FAST Path<br/>Single Agent + Deterministic Gate"]
    F -->|"Debatable / Technical"| SPLIT["asyncio.gather() Parallel Fan-Out"]

    subgraph Agents ["2. Adversarial Sub-Agents (NVIDIA NIM · Max 3 Tool Loops)"]
        direction LR
        PRO["Advocate (Pro)<br/>Docs, benchmarks, wins"]
        CON["Skeptic (Con)<br/>Issues, postmortems, limits"]
    end

    SPLIT --> PRO
    SPLIT --> CON

    PRO <-->|"search_web / fetch_page"| TOOLS["WebToolkit<br/>Exa / Tavily + Trafilatura + SSRF Guard"]
    CON <-->|"search_web / fetch_page"| TOOLS

    PRO --> GATE["3. Deterministic Evidence Gate (Pure Python)<br/>URL dedup · Verbatim excerpt check · Domain tiering"]
    CON --> GATE

    GATE -->|"DEEP Mode (1 round)"| REB["4. Cross-Examination<br/>Methodology & source-quality critique"]
    GATE -->|"STANDARD Mode"| JUDGE
    REB --> JUDGE["5. Blinded Strict Judge (OpenRouter)<br/>Randomized Brief A/B · A1/B1 IDs · Forced verdict"]

    JUDGE --> OUT["FastAPI SSE / REST + SQLite WAL + Markdown Export"]
    FAST --> OUT
```

### Key Engineering Guardrails
- **Deterministic Quote Gate (`evidence_gate.py`):** Every claim's `exact_excerpt` is checked verbatim against the cached `fetch_page` text before reaching the Judge. Unfetched URLs, paraphrased quotes, and short fragments are auto-dropped; URLs are normalized and assigned `TIER_1_PRIMARY` / `TIER_2_INDEPENDENT` / `TIER_3_SECONDARY`.
- **Position-Bias & ID Blinding (`judge.py`):** Randomly maps `PRO`/`CON` to `Brief A`/`Brief B`, strips side/model labels, remaps claim IDs to `A1`/`B1` across briefs and cross-exam critiques, pins `verified_primary_source_count` deterministically in Python, and blocks `INSUFFICIENT_EVIDENCE` when `>= 3` primary sources exist.
- **Hybrid Rate-Limited Routing (`llm_client.py`):** Runs heavy tool-calling sub-agents on NVIDIA NIM behind a shared `AsyncTokenBucket` (`32 RPM` cap below NIM's `40 RPM` limit) with jittered backoff, while routing low-volume Framer/Judge calls to OpenRouter.
- **SSRF-Safe Streaming Extraction (`tools/web.py`):** Blocks private, loopback, link-local, NAT64, 6to4, and Teredo targets across redirects, enforces byte/time budgets via `httpx` streaming, and extracts clean text with `trafilatura` off the event loop.

---

## 10-Case Live Benchmark (Baseline vs. Standard Debate)

Evaluated sequentially across 9 debatable systems/AI engineering topics + 1 factual control (`python-match-version`) using model parity (`ADVOCATE_MODEL_ID=nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b`, `SKEPTIC=nemotron-3.5-super-vl-120b-a12b`, `FRAMER/JUDGE=openrouter/deepseek/deepseek-v4.1-flash-1214`). Full tables: [`docs/benchmarks/eval_report.md`](docs/benchmarks/eval_report.md) · Sample cited verdict: [`docs/benchmarks/event_sourcing_report.md`](docs/benchmarks/event_sourcing_report.md).

### Aggregate Comparison

| Metric | Single-Agent Baseline | Adversarial Debate (`STANDARD`) |
| --- | ---: | ---: |
| Cases succeeded | **10 / 10** | **10 / 10** (0 errors) |
| Debatable vs. factual routing | — | **10 / 10** (9 debate + 1 `FAST`) |
| Total verified / submitted claims | 55 / 70 | **101 / 164** |
| Avg quote verification rate | **0.73** | 0.63 |
| Avg unsupported claim rate | **0.27** | 0.37 |
| Avg verified `TIER_1_PRIMARY` sources | 0.80 | **2.00** (2.5×) |
| Avg latency per query | **54.3 s** | 174.3 s |
| Total estimated API cost (10 cases) | **$0.000000** | $0.025314 (~$0.0025/query) |

### Per-Case Highlights

| Case | Baseline Verified (Primary) | Debate Verified (Primary) | Verdict (Confidence) |
| --- | ---: | ---: | --- |
| `monolith-microservices` | 9/9 (0) | 10/20 (1) | `CON` (0.88) |
| `asyncio-threads` | 3/6 (2) | 10/20 (4) | `CONDITIONAL` (0.61) |
| `event-sourcing` | 4/7 (1) | **18/24 (5)** | **`CONDITIONAL` (0.86)** |
| `vector-db-rag` | 3/6 (0) | 9/14 (1) | `CONDITIONAL` (0.62) |
| `fine-tune-vs-hosted` | 9/11 (1) | 10/14 (0) | `CONDITIONAL` (0.78) |
| `kubernetes-default` | 7/7 (1) | **15/22 (5)** | `CON` (0.78) |
| `arrow-flight-jdbc` | 8/8 (1) | 12/18 (1) | `CONDITIONAL` (0.84) |
| `passkeys-totp` | 7/8 (2) | 7/11 (1) | `CONDITIONAL` (0.62) |
| `tracing-jit-aot` | 5/5 (0) | 5/15 (0) | `INSUFFICIENT_EVIDENCE` (0.96) |
| `python-match-version` *(control)* | 0/3 (0) | **5/6 (2)** | `FAST` path ($0.000181) |

### Honest Trade-Offs Observed
- **Why Debate beats Single-Agent:** Adversarial prompting pulls **2.5× more primary sources** and nearly **2× more verified claims**, catches counter-evidence, and enforces explicit `CONDITIONAL` thresholds or `INSUFFICIENT_EVIDENCE` abstentions.
- **Where Debate pays a real tax:** Runs **3.2× slower** (`174s` vs `54s`) due to parallel NIM RPM pacing and judging, and drops more quotes (`37%` vs `27%`) when agents push harder to build a full brief.
- **Known limits:** Default `nemotron-3.5-lightning-30b-a3b` (3B active) drops quotes at a much higher rate than `nemotron-3.5-super-vl-120b-a12b` (12B active); Judge prose can still mention `"Brief A"`/`"Brief B"` in free-text summaries (structured `outcome`, `rubric_scores`, and `rejected_claims` are unblinded); DNS is not IP-pinned between SSRF validation and socket connect.

---

## Quickstart

### 1. Install & Configure
```bash
pip install -e .
cp .env.example .env
```

Set keys in `.env` (`SEARCH_PROVIDER=auto` selects Exa first, then Tavily):
```env
NVIDIA_NIM_API_KEY=your_nim_key
OPENROUTER_API_KEY=your_openrouter_key
EXA_API_KEY=your_exa_key
# Optional: Tavily fallback & model-parity override used in the 10-case benchmark
# TAVILY_API_KEY=your_tavily_key
# ADVOCATE_MODEL_ID=nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b
```

### 2. Run via CLI
```bash
# Run a Standard or Deep adversarial investigation and export Markdown
evidencelens run "Is SQLite WAL mode safe for concurrent FastAPI writes?" --mode standard --export report.md

# Export any persisted SQLite run later
evidencelens export <run_id> --db evidencelens.db --out report.md

# Run the Baseline vs. Debate evaluation harness
evidencelens eval --limit 3 --mode standard --db eval.db --out-dir outputs/evals
```

### 3. Run the FastAPI SSE Server
```bash
uvicorn evidencelens.api:create_app --factory --reload
```
- `GET /health` — liveness check
- `POST /api/research` — synchronous JSON verdict & audit payload
- `POST /api/research/stream` — live Server-Sent Events (`framing_done`, `agents_done`, `evidence_gated`, `verdict_ready`, `run_completed`)
- `GET /api/runs/{run_id}` — persisted run record & stage JSON
- `GET /api/runs/{run_id}/export` — downloadable cited Markdown report

### 4. Run Offline Tests
```bash
pytest -v -W default
```
All 168 tests run completely offline (zero network or LLM calls).

---

## Planned Next Iteration (Phase 10)
- Port the plain-Python `asyncio` pipeline to a stateful **LangGraph** graph with durable checkpoints, iterative gap-filling loops, and human-in-the-loop query approval.
- Unblind `"Brief A"`/`"Brief B"` references inside Judge prose fields and add a lightweight web workspace consuming `/api/research/stream`.
