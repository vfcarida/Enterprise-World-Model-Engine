---
status: accepted
date: 2026-12-29
decision-makers: [Vinicius Caridá]
---

# ADR-055: Native Apache-2.0 OCEL 2.0 Serialization and Restoration of AGPL-3.0 Quarantine

## Context and Problem Statement

[ADR-047](ADR-047-world-model-induction-and-agpl-isolation.md) established a strict licensing invariant: `ewm-engine` (Apache-2.0) MUST NEVER import the `AGPL-3.0-or-later` `pm4py` library in-process, confining optional PM4Py usage strictly to the out-of-process JSON worker (`src/ewm_engine/induction/pm4py_worker.py`).

During the OCEL 2.0 interoperability expansion, five executable in-process `pm4py` imports were introduced inside `src/ewm_engine/core/ocel.py`, and `pm4py>=2.7.0` was added to `[project.optional-dependencies].finance` in `pyproject.toml`. This created a direct copyleft contamination vector blocking dual-track enterprise adoption and contradicting ADR-047.

## Considered Options

1. **Retain in-process `pm4py` in `core/ocel.py` and waive ADR-047:** Rejected because AGPL-3.0 copyleft requirements are incompatible with Apache-2.0 enterprise SaaS and open-core distribution.
2. **Native Apache-2.0 OCEL 2.0 Implementation + AST Quarantine Fitness Gate (Chosen):** Implement all 24 OCEL 2.0 SQLite relational constraints, `OcelLogData` Pandas DataFrame retrieval, JSONOCEL 2.0 / XML-OCEL 2.0 export, and `jsonschema` Draft 2020-12 validation natively in pure Python inside `src/ewm_engine/core/ocel.py`, removing all in-process `pm4py` imports and enforcing the boundary with an automated AST test in `tests/architecture/test_import_boundaries.py`.
3. **Adopt Rust-backed MIT/Apache-2.0 `r4pm` immediately:** Deferred to `v1.7` (`N-02`) as an optional high-throughput extra so `v1.6.0` remains pure-Python with zero additional native binary wheel dependencies.

## Decision Outcome

Chosen option: **Option 2 (Native Apache-2.0 OCEL 2.0 Implementation + AST Quarantine Fitness Gate)**, which **Reinforces ADR-047**.

### Architectural Rules & Invariants

1. **Zero In-Process AGPL Imports:** `tests/architecture/test_import_boundaries.py::test_no_in_process_pm4py_imports_outside_agpl_worker` statically scans every module under `src/ewm_engine/` and fails CI if `pm4py` is imported anywhere outside `src/ewm_engine/induction/pm4py_worker.py`.
2. **Native 24-Constraint Validation & DataFrame Compatibility:** `validate_ocel2_sqlite()` verifies all 24 OCEL 2.0 relational integrity invariants via stdlib `sqlite3`, and `read_ocel2_sqlite()` / `read_ocel2_json()` return a native `OcelLogData` bundle exposing `.events`, `.objects`, `.relations`, `.o2o`, and `.object_changes` Pandas DataFrames with standard `ocel:*` columns.
3. **Clean Optional Extras:** `pm4py` is excluded from `[finance]` and `requirements.txt`.

## Consequences

### Positive
- Restores 100% Apache-2.0 license purity across the core engine and domain packs.
- Eliminates heavy AGPL runtime overhead for OCEL 2.0 export, import, and schema validation.
- Automated AST fitness function prevents regression in future commits.

### Negative / Trade-offs
- Native JSONOCEL 2.0 / XML-OCEL 2.0 serializers and the 24-constraint SQLite validator (~250 LOC) are maintained directly in `src/ewm_engine/core/ocel.py`.
