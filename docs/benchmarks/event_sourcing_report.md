# EvidenceLens Research Report

## Run Metadata

- **Run ID:** `c87c57b9180f4f6e8d2f87bf7d70bf04`
- **Query:** Should a mid-sized order management team adopt event sourcing instead of a mutable relational state table?
- **Mode:** `STANDARD`
- **Status:** `completed`
- **Total tokens:** 174566 (157703 prompt + 16863 completion)
- **Estimated cost (USD):** 0.003454
- **Latency (ms):** 182002.6

## Verdict & Confidence

- **Outcome:** `CONDITIONAL`
- **Confidence:** 0.86
- **Verified primary sources:** 5

No brief wins outright. Brief B slightly better covers the rubric's cost, query/reporting, and operability concerns with primary-source cautions, while Brief A better documents auditability and temporal-query benefits. Neither brief supplies the quantified scale, TCO, requirement counts, query latency, or before/after delivery metrics required for a decisive adoption recommendation. The deterministic verified_primary_source_count is exactly 5, and it was not altered.

### Conditional Thresholds

- Adopt event sourcing only if a 12–24 month TCO model, expressed in engineer-weeks per year plus infrastructure spend, shows event sourcing with snapshots, projection rebuilds, and upcasters is within budget and not higher than the mutable-table-plus-audit/history/CDC option after measured maintenance effort.
- Adopt event sourcing only if measured write contention on the same order rows, lost-update or reconciliation incidents, or p95 write latency under the current mutable relational design exceeds the team's agreed service thresholds despite optimistic locking and audit triggers.
- Adopt event sourcing only if the count of mandatory immutable-history, point-in-time reconstruction, and dispute-resolution requirements is material and cannot be met at lower TCO with audit tables, history tables, or CDC; otherwise keep the mutable relational table.
- Before adoption, run a defined before/after measurement window for change lead time, change failure rate, order-state MTTR, time-to-diagnose a corrupted order, and audit-driven investigations per quarter; adopt only if the measured direction favors event sourcing.

## Rubric Scorecard

| Criterion | Pro | Con | Rationale |
| --- | ---: | ---: | --- |
| Scale fit: quantify team size, sustained order write rate (orders/day and peak writes/sec), and current read/write ratio; state the threshold at which a single mutable relational table plus optimistic locking and audit triggers becomes operationally inadequate. | 2 | 2 | Both briefs acknowledge the missing team-size, order-rate, peak-write, and read/write figures, and neither states a quantified operational-inadequacy threshold. Brief A asserts contention but does not measure it; Brief B lists the missing inputs but does not supply them. |
| 12–24 month TCO: engineering hours and infrastructure spend to build and maintain the event store, snapshotting, projection rebuilds, and upcasters versus maintaining a mutable state table with history/audit tables; report both figures in engineer-weeks per year. | 2 | 3 | Neither reports engineer-weeks per year or infrastructure spend for either option. Brief B more explicitly surfaces event-store growth, snapshot, projection, versioning, and query-cost concerns from primary sources, while Brief A mainly asserts lower TCO and notes migration complexity without figures. |
| Auditability and temporal query need: count mandatory requirements for immutable history, point-in-time reconstruction ('state of order X at time T'), and dispute resolution; report audit-driven tickets or manual investigations per quarter. | 6 | 4 | Brief A better establishes the technical capabilities for immutable history, rehydration, temporal query, and point-in-time reconstruction using multiple primary and independent sources. However, it does not count mandatory requirements or report audit-driven tickets. Brief B mentions audit and temporal-query justification more briefly and provides less capability detail. |
| Reporting and query complexity: measure the share of read workload that is ad-hoc/aggregate reporting across multiple entities, and compare implementation effort and p95 latency of the top 5 such queries under projection-backed reads versus direct SQL joins. | 2 | 5 | Brief A does not quantify or meaningfully analyze reporting/query complexity. Brief B cites primary-source evidence that event-log querying can be slower and more intricate and that SQL querying beyond ID is difficult, implying projections are needed, but it still lacks read-workload share, top-5 query comparison, implementation effort, and p95 latency. |
| Delivery and operability deltas: track change lead time, change failure rate, MTTR for order-state incidents, and time-to-diagnose one corrupted order, measured before and after adoption over a defined window. | 3 | 4 | Neither provides measured before/after deltas. Brief A proposes falsifiable metrics around reconciliation/state-defect tickets and time to diagnose a corrupted order. Brief B names a broader metric set—change lead time, change failure rate, on-call toil, MTTR, and time-to-diagnose—over 12 months, but still as expectations rather than measured results. |

## Verified Evidence

### Pro

#### Claim `PRO-01`

- **Tier:** `TIER_1_PRIMARY`
- **Source:** https://learn.microsoft.com/en-us/azure/architecture/patterns/event-sourcing
- **Published:** 2026-03-28

> Because updates require read-modify-write cycles with row-level locking, concurrent writes to the same entity degrade performance and become a bottleneck under load.

#### Claim `PRO-02`

- **Tier:** `TIER_1_PRIMARY`
- **Source:** https://learn.microsoft.com/en-us/azure/architecture/patterns/event-sourcing
- **Published:** 2026-03-28

> CRUD systems only store the latest state of the data. If you don't implement an auditing mechanism that records the details of each operation in a separate log, you lose data history.

#### Claim `PRO-03`

- **Tier:** `TIER_1_PRIMARY`
- **Source:** https://learn.microsoft.com/en-us/azure/architecture/patterns/event-sourcing
- **Published:** 2026-03-28

> Each event represents a logical change to the object, such as AddedItemToOrder or OrderCanceled.

#### Claim `PRO-04`

- **Tier:** `TIER_1_PRIMARY`
- **Source:** https://learn.microsoft.com/en-us/azure/architecture/patterns/event-sourcing
- **Published:** 2026-03-28

> Applications derive the current state of an entity by replaying all the events in its stream. This process is known as rehydration.

#### Claim `PRO-05`

- **Tier:** `TIER_2_INDEPENDENT`
- **Source:** https://martinfowler.com/eaaDev/EventSourcing.html
- **Published:** 2005-12-12

> Temporal Query: We can determine the application state at any point in time. Notionally we do this by starting with a blank state and rerunning the events up to a particular time or event.

#### Claim `PRO-06`

- **Tier:** `TIER_2_INDEPENDENT`
- **Source:** https://martinfowler.com/eaaDev/EventSourcing.html
- **Published:** 2005-12-12

> Complete Rebuild: We can discard the application state completely and rebuild it by re-running the events from the event log on an empty application.

#### Claim `PRO-08`

- **Tier:** `TIER_1_PRIMARY`
- **Source:** https://learn.microsoft.com/en-us/azure/architecture/patterns/event-sourcing
- **Published:** 2026-03-28

> This approach can improve auditability and write performance in complex systems.

#### Claim `PRO-10`

- **Tier:** `TIER_1_PRIMARY`
- **Source:** https://learn.microsoft.com/en-us/azure/architecture/patterns/event-sourcing
- **Published:** 2026-03-28

> Event sourcing is a complex pattern that introduces significant trade-offs. It changes how you store data, handle concurrency, evolve schemas, and query state. It's costly to migrate to or from an event sourcing solution, and after you adopt the pattern, it constrains future design decisions in the parts of the system that use it. Adopt event sourcing when its benefits, like auditability and historical reconstruction, justify the pattern's complexity.

### Con

#### Claim `CON-1`

- **Tier:** `TIER_1_PRIMARY`
- **Source:** https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/event-sourcing-pattern.html
- **Published:** unknown

> Complexity: Implementing event sourcing necessitates a shift in mindset from traditional CRUD operations to event-driven thinking.

#### Claim `CON-2`

- **Tier:** `TIER_1_PRIMARY`
- **Source:** https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/event-sourcing-pattern.html
- **Published:** unknown

> Querying: Retrieving current or aggregate data from event logs can be more intricate and slower compared to traditional databases, particularly for complex queries and reporting tasks.

#### Claim `CON-3`

- **Tier:** `TIER_1_PRIMARY`
- **Source:** https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/event-sourcing-pattern.html
- **Published:** unknown

> Size and cost of the event store: The event store can experience exponential growth in size as events are continuously persisted, especially in systems that have high event throughput or extended retention periods.

#### Claim `CON-4`

- **Tier:** `TIER_1_PRIMARY`
- **Source:** https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/event-sourcing-pattern.html
- **Published:** unknown

> Eventual consistency: Data projections derived from the events are eventually consistent because of the latency in updating data by using the command query responsibility segregation (CQRS) pattern or materialized views.

#### Claim `CON-5`

- **Tier:** `TIER_1_PRIMARY`
- **Source:** https://github.com/eugene-khyst/postgresql-event-sourcing
- **Published:** 2021-04-25

> It's easy to find an aggregate by ID, but other queries are difficult. Since aggregates are stored as append-only lists of immutable events, querying the data using SQL, as we used to, is impossible.

#### Claim `CON-8`

- **Tier:** `TIER_1_PRIMARY`
- **Source:** https://github.com/handbook-academy/engineering-handbook/blob/main/content/hld/part-5-architecture-patterns/03-event-sourcing.md
- **Published:** 2026-05-11

> Use it when audit, temporal queries, and analytical flexibility justify the commitment. For everything else, keep your relational database.

#### Claim `CON-10`

- **Tier:** `TIER_2_INDEPENDENT`
- **Source:** https://martinfowler.com/eaaDev/EventSourcing.html
- **Published:** 2005-12-12

> The key to Event Sourcing is that we guarantee that all changes to the domain objects are initiated by the event objects.

#### Claim `CON-12`

- **Tier:** `TIER_1_PRIMARY`
- **Source:** https://github.com/akka/akka-core/blob/v2.10.18/akka-docs/src/main/paradox/persistence-schema-evolution.md
- **Published:** 2009-02-16

> The system needs to be able to continue to work in the presence of "old" events which were stored under the "old" schema.

#### Claim `CON-13`

- **Tier:** `TIER_1_PRIMARY`
- **Source:** https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/event-sourcing-pattern.html
- **Published:** unknown

> Optimistic concurrency control: This pattern stores every event that causes a state change in the system. Multiple users or services can try to update the same piece of data at the same time, causing event collisions.

#### Claim `CON-14`

- **Tier:** `TIER_1_PRIMARY`
- **Source:** https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/event-sourcing-pattern.html
- **Published:** unknown

> Snapshots: You must back up event logs at regular intervals with time-based activation.


## Rejected Claims & Open Gaps

### Rejected Claims

- **PRO** claim `PRO-07` from https://martinfowler.com/eaaDev/EventSourcing.html: `excerpt_not_found`
- **PRO** claim `PRO-09` from https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/event-sourcing-pattern.html: `excerpt_not_found`
- **CON** claim `CON-6` from https://github.com/eugene-khyst/postgresql-event-sourcing: `excerpt_not_found`
- **CON** claim `CON-7` from https://github.com/handbook-academy/engineering-handbook/blob/main/content/hld/part-5-architecture-patterns/03-event-sourcing.md: `excerpt_not_found`
- **CON** claim `CON-9` from https://martinfowler.com/eaaDev/EventSourcing.html: `excerpt_not_found`
- **CON** claim `CON-11` from https://github.com/akka/akka-core/blob/v2.10.18/akka-docs/src/main/paradox/persistence-schema-evolution.md: `excerpt_not_found`
- **Judge:** PRO-01 and PRO-10: the verified excerpts support row-locking contention and general event-sourcing complexity, but not a team-specific operational-inadequacy threshold or audit-trigger performance measurement.
- **Judge:** PRO-08: the excerpt supports a broad claim that event sourcing can improve auditability and write performance, but does not by itself quantify or fully prove the specific lock-contention mechanism for this order workflow.
- **Judge:** A thesis: the proposed reconciliation/state-defect and diagnosis metrics are falsifiable planning assumptions, not measured before/after results.
- **Judge:** CON-8: the handbook recommendation is a general normative guideline, not evidence of this team's actual audit, temporal-query, or dispute-resolution requirements.
- **Judge:** CON-10: the excerpt proves event-initiated domain changes but does not alone establish the full complete-rebuild, temporal-query, replay, and dual-storage indirection claim as stated.
- **Judge:** CON-13 and CON-14: the excerpts support collision and snapshot issue headers, but do not fully substantiate the additional resolution and RPO specifics in the claim text.
- **Judge:** B thesis: the projected worsening of change lead time, change failure rate, and on-call toil is not supported by measured 12-month before/after data.

### Open Gaps

- Team size, sustained orders/day, peak writes/sec, and current read/write ratio are not quantified.
- The write-contention threshold at which a mutable relational table with optimistic locking and audit triggers becomes operationally inadequate is not stated.
- Engineer-weeks per year and infrastructure spend for both options are absent.
- Counts of mandatory immutable-history, point-in-time reconstruction, and dispute-resolution requirements are absent, as are audit-driven tickets or manual investigations per quarter.
- Share of ad-hoc and aggregate reporting read workload, implementation effort, and p95 latency for top-5 queries under projections versus direct SQL joins are absent.
- Before/after change lead time, change failure rate, order-state MTTR, and time-to-diagnose one corrupted order are absent over a defined window.
