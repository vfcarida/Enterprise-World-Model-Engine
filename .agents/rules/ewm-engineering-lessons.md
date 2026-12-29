---
description: Verified engineering invariants, test/CI contracts, and architectural guardrails for Enterprise World Model Engine (ewm-engine).
---

# Enterprise World Model Engine — Persistent Engineering Lessons

These rules codify verified lessons learned from evolving `ewm-engine` (Apache-2.0 Open Core + Enterprise Seams) and apply to all future changes in this repository.

## 1. License & Import-Boundary Hygiene (`ADR-047`, `ADR-048`, `ADR-055`)
- **Zero in-process copyleft imports:** Never import `pm4py` (AGPL-3.0) or `tigramite` (GPL-3.0) in-process outside their isolated subprocess workers (`src/ewm_engine/induction/pm4py_worker.py`, `tigramite_worker.py`). Native OCEL 2.0 functionality lives in `src/ewm_engine/core/ocel.py` and is guarded by `tests/architecture/test_import_boundaries.py`.
- **Keep dependencies synchronized:** Whenever `pyproject.toml` extras change, immediately run `uv lock` (verify with `uv lock --check`) and keep `requirements.txt` aligned (minus AGPL packages) so `tests/core/test_e1_baseline_and_contracts.py` stays green.
- **OpenTelemetry boundary:** Never import `opentelemetry` inside `core/`, `simulation/`, `constraints/`, `dynamics/`, `hooks/`, `provenance/`, or `mcp/`. Keep `src/ewm_engine/integrations/otel.py` strictly `opentelemetry-api`-only (never `opentelemetry-sdk`).

## 2. Testing, Coverage & Windows Execution Hygiene
- **Single-pass branch coverage on Windows:** Never chain `--cov-append` across multiple `pytest -n auto` calls on Windows (causes SQLite `.coverage` lock contention). Run a single pass with `-n 4 --dist worksteal --cov=ewm_engine --cov-branch`, excluding wheel-building `tests/contract/test_packaging.py` and wall-clock-sensitive `tests/core/test_scientific_evaluation_framework.py` from branch-coverage instrumentation (they run in dedicated non-instrumented CI jobs).
- **`coverage json` exit code 2:** With `[tool.coverage.report] fail_under = 85`, `coverage json` returns exit code `2` when below threshold even after writing `coverage.json`; `scripts/check_coverage.py` accepts `(0, 2)` when the JSON file exists.
- **Guard optional test dependencies:** Keep `hypothesis`, `pyarrow`, `torch`, `fastapi`, `ortools`, `z3`, and `rtamt` guarded via `pytest.importorskip` or `try/except ImportError` so CPU-core environments never fail at collection time.
- **Fast iteration loop:** Validate new test files with `pytest --no-cov`, `ruff`, and `mypy` in <2 seconds before triggering multi-minute full coverage sweeps.

## 3. MCP & REST Enterprise Seams (`ADR-056`)
- **Never mutate MCP tool signatures for auth:** The MCP SDK introspects registered tool signatures to build JSON Schemas. Pass per-request credentials through `EwmMcpServer.request_context(credentials)` (`contextvars.ContextVar`) so Pydantic `extra="forbid"` tool schemas remain 100% intact.
- **Avoid `AuditEvent` collision:** `ewm_engine.mcp.provenance_strict` exports `AuditEvent`; use `SecurityAuditEvent` (`ewm_engine.service.security`) for access-control audit records.
- **Secret-free errors & telemetry:** Always coerce sensitive salts/tokens to `SecretStr` or constant-time `hmac.compare_digest` lookups; keep `GenAIMcpTelemetryAdapter(capture_content=False)` by default.

## 4. Documentation, ADRs & Release Truth Contracts
- **Strict `README.md` alignment (`tests/core/test_documentation_and_readme_alignment.py`):** Preserve all 8 exact numbered section headers (`## 1. Problem Statement` through `## 8. Security, Governance & Citation`), all 7 causal limitation terms, `>=4` executable Python snippets, and the `28-claim [Claim-to-Evidence Registry]` count. Never include `"World of Workflows"` or `"Business World Model"` inside `README.md` (cite `arXiv:2601.22130` in `docs/REFERENCES.md` only).
- **ADR linter reciprocal rule (`scripts/check_adr_links.py`):** Never write `"supersedes"` in an ADR unless the target ADR contains a reciprocal `"superseded-by"` backlink; use `Extends` or `Reinforces` instead.
- **MkDocs strict zero warnings:** Keep `exclude_docs: | legacy/**` in `mkdocs.yml` (preserving legacy archives on disk for `test_e10_documentation_architecture.py`), never hand-edit byte-checked generated benchmark reports, and point any link outside `docs/` to canonical GitHub blob URLs.
- **Pre-tag release truth & clean reproduction:** Keep version strings coherent across `pyproject.toml`, `CITATION.cff`, `src/ewm_engine/__init__.py`, and `.release-please-manifest.json`; commit `CHANGELOG.md` + `newsfragments/*.md` first so the worktree is clean, then run `python scripts/reproduce.py --require-clean` to stamp `CERTIFIED_RELEASE`.
- **Git & Authorship Hygiene (`tests/security/test_devsecops_hygiene.py`):** Never include `Co-Authored-By:` trailers in commits or `"Generated with Claude"` in docs; always pin GitHub Actions to 40-character commit SHAs (`scripts/check_action_pins.py`).
