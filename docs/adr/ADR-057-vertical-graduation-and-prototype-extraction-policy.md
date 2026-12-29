---
status: accepted
date: 2026-12-29
decision-makers: Vinicius Caridá
extends:
  - ADR-007
  - ADR-035
---

# ADR-057: Vertical Graduation Criteria & PyTorch Prototype Extraction Policy

## Context

`ewm-engine` contains both CPU-certified domain packs (`ewm_engine.domains.finance`, `ewm_engine.domains.swe`) and `[PLANNED v2.0+]` research prototypes (`ewm_engine.routing`, `ewm_engine.graph`, `ewm_engine.financial`, `ewm_engine.aiops`) that depend on optional PyTorch / GPU stacks. Without explicit quantitative graduation criteria, experimental prototypes risk blurring the Apache-2.0 CPU-only core stability contract (`ADR-007`, `ADR-035`).

## Decision

### 1. Five-Gate Vertical Graduation Policy
A domain vertical may graduate from **In-Tree Beta / Experimental** to **Supported CPU-First Vertical** if and only if it passes all five gates:
1. **Zero GPU / LLM Requirement:** Full execution on CPU with standard extras (`[swe]` / `[finance]`), zero `torch` imports on the certified path.
2. **Typing & Coverage Floor:** Zero strict `mypy` errors and `>= 90%` branch coverage across the vertical's source modules.
3. **Deterministic Benchmark Suite:** Reproducible multi-topology benchmark with a canonical SHA-256 verification digest demonstrating measurable lift over simple baselines.
4. **Explicit Invariants & Safeguards:** Hard structural invariants (e.g., acyclicity, row-normalization, iteration caps, exact `Decimal` balance) enforced with unit & mutation tests.
5. **Apache-2.0 License Hygiene:** Zero in-process copyleft (`AGPL`/`GPL`) imports (`ADR-047`, `ADR-055`).

### 2. Graduation of `ewm_engine.domains.swe` (`DynamicRCASimulator` + `SWEState`)
- **Decision:** **GRADUATED** to Supported CPU-First Vertical.
- **Evidence:**
  - `src/ewm_engine/domains/swe/` runs 100% on CPU (`networkx` + `scipy.sparse`), passes strict `mypy` with 0 errors, and exceeds 90% branch coverage (`dynamic_rca.py` 98%, `scenario.py` 95%, `constraints.py` 93%).
  - Backed by the deterministic **CascadeBench-Aligned Multi-Topology Microservice RCA Benchmark** (`benchmarks/swe_cascade_rca.py`, verified in `tests/benchmark/test_swe_cascade_rca_graduation.py`), demonstrating higher Top-1 localization accuracy and MRR than static PageRank and degree-centrality baselines plus verified circuit-breaker blast-radius attenuation.

### 3. Policy for PyTorch Prototypes (`routing`, `graph`, `financial`, `aiops`)
- **Decision:** Keep `src/ewm_engine/{routing,graph,financial,aiops}` explicitly quarantined as **Experimental `[PLANNED v2.0+]` Research Prototypes** behind PEP 562 lazy loaders and optional `[ml]` extras, slated for extraction into a satellite package (`ewm-engine-neural` / `ewm-labs`) prior to `v2.0.0` unless a specific module independently clears all five graduation gates.

## Consequences

### Positive
- Keeps the Apache-2.0 `ewm-engine` distribution lean, reproducible on CPU, and honest about maturity boundaries.
- Gives contributors an objective, verifiable bar to graduate future verticals.

### Negative / Trade-Offs
- Neural vertical prototypes (`FinancialJEPAEncoder`, `EvolveGCN`, `STGCNEncoder`) remain excluded from `ewm_engine.__all__` and certified CPU coverage until external benchmark certification or satellite extraction.

## Links
- Extends [ADR-007](ADR-007-public-api-stable-surface.md)
- Extends [ADR-035](ADR-035-modern-packaging-dynamic-versioning-and-typing-excellence.md)
- Related: [Architecture Reconciliation Report](../architecture/reconciliation_report.md)
