# Security Architecture & Agentic Threat Model

This document maps the security posture of the **Enterprise World Model Engine (`ewm-engine`)** against three current authoritative standards:

1. **OWASP Application Security Verification Standard (ASVS) 5.0 (May 2025, Level 2)**
2. **OWASP Top 10 for Large Language Model Applications (2025)**
3. **OWASP Top 10 for Agentic Applications (2026: `ASI01`–`ASI10`)**

Every control listed below is mapped directly to concrete source modules and automated verification tests rather than aspirational claims. Residual risks and explicit open-core vs. enterprise deployment responsibilities are documented transparently.

---

## 1. System Trust Boundaries

`ewm-engine` separates untrusted external inputs from the deterministic simulation kernel through five explicit trust boundaries:

1. **Declarative Specification Boundary (`YAML` / `JSON` / `WSL` / `WMIF`):** Untrusted specs parsed via `StrictSafeLoader` (rejecting custom YAML tags and arbitrary code execution), strict Pydantic `extra="forbid"` schemas, and closed component registries (`WorldFactory`).
2. **Enterprise Data Connector Boundary (`connectors/`):** Strictly read-only (`read_only_enforced=True`), bitemporal point-in-time (`as_of`) anti-leakage guard (`BitemporalLeakageError`), and 128-bit HMAC-SHA256 PII pseudonymization (`ConnectorAuthConfig.pseudonymize_id`).
3. **REST & MCP Agent Service Boundary (`service/`, `mcp/`):** Schema-validated inputs (`extra="forbid"`), optional Open-Core `AuthProvider`, `RBACAuthorizer`, `AuditSink`, and tenant-isolated `BoundedStateStore` LRU caps (`ADR-056`).
4. **Optional LLM / CDA Reasoning Boundary (`core/dynamics.py`, `integrations/concordia.py`):** Sandboxed JSON diff parsing (`parse_sandboxed_state_diff`) with fail-safe no-op fallback (`is_noop=True`), zero LLM on the deterministic numerical path (`ADR-004`), and mandatory rule attribution.
5. **Supply Chain & Subprocess Isolation Boundary (`Dockerfile`, `.github/workflows/`, `induction/*_worker.py`):** 40-char commit-SHA pinned GitHub Actions, digest-pinned non-root container (`USER ewmuser`), locked `uv.lock`, CycloneDX SBOM, and out-of-process subprocess isolation for optional AGPL/GPL adapters (`ADR-047`, `ADR-048`, `ADR-055`).

---

## 2. OWASP ASVS 5.0 (Level 2) Control Mapping

| ASVS 5.0 Chapter | Control Requirement | Concrete Code Implementation | Verification Evidence | Residual Risk / Deployment Duty |
| :--- | :--- | :--- | :--- | :--- |
| **V1 — Encoding & Sanitization** | Reject unsafe deserialization and tag-based code injection | `StrictSafeLoader` in `ewm_engine/serialization/yaml.py`; AST allow-list evaluator `_safe_eval_expr` in `ewm_engine/core/dynamics.py` | `tests/security/test_yaml_deserialization.py`, `scripts/run_fuzz_smoke.py` | Operators exposing custom Python dynamics callbacks must review callback code |
| **V2 — Validation & Business Logic** | Strict schema validation, numeric finiteness, accounting/DAG invariants | Pydantic `extra="forbid"` models; `normalize_canonical_value` rejecting `NaN`/`Inf`; `ImmutableLedger` `Decimal` balance check; `validate_strict_dag` | `tests/unit/test_core.py`, `tests/test_finance_immutable_ledger.py`, `tests/test_causal_gcm.py` | Business logic validity depends on user-declared rules and SCM assumptions |
| **V6 & V8 — AuthN & AuthZ** | Fail-closed authentication, RBAC, and tenant isolation | `AuthProvider`, `RBACAuthorizer`, `Principal.tenant_id` in `ewm_engine/service/security.py` wired into `service/fastapi_app.py` and `mcp/server.py` (`ADR-056`) | `tests/unit/test_enterprise_seams.py` | Open-core ships reference `StaticBearerTokenAuthProvider`; production deployments should plug in OIDC/OAuth 2.1 JWKS adapters |
| **V10 — Secrets & Credentials** | Prevent credential/salt leakage in logs, reprs, and telemetry | `SecretStr` coercion on `ConnectorAuthConfig.pii_salt`, `client_secret`, `bearer_token`; `OpenTelemetryHook` `include_state_attributes=False`; `GenAIMcpTelemetryAdapter` `capture_content=False` | `tests/unit/test_connectors.py`, `tests/unit/test_otel_adapter.py`, `scripts/audit_secrets.sh` | Secret rotation and KMS storage remain the host platform's responsibility |
| **V11 — Cryptography** | Keyed cryptographic pseudonymization and artifact integrity | 128-bit `hmac.new(..., hashlib.sha256).hexdigest()[:32]` in `ConnectorAuthConfig.pseudonymize_id`; SHA-256 weight verification in `LearnedModelRegistry`; canonical SHA-256 state fingerprints | `tests/unit/test_connectors.py`, `tests/core/test_learned_calibration_and_ood.py` | Keyed HMAC pseudonymization is deterministic (not randomized encryption); rotate salts per environment |
| **V13 & V15 — Config, Containers & Supply Chain** | Non-root container, pinned digests, locked deps, SAST/SCA | `Dockerfile` (`@sha256:` base, `uv sync --locked`, `USER ewmuser`); 115/115 SHA-pinned Actions (`check_action_pins.py`); `pip-audit`; CodeQL; OSSF Scorecard | `tests/security/test_devsecops_hygiene.py`, `scripts/check_action_pins.py` | Base OS security patching requires periodic base digest refreshes |

---

## 3. OWASP Top 10 for LLM Applications (2025) Mapping

| ID | Risk Category | Mitigation in `ewm-engine` | Code & Test Evidence |
| :--- | :--- | :--- | :--- |
| **LLM01** | Prompt Injection | LLMs are strictly excluded from the deterministic core (`ADR-004`). Optional CDA / Concordia boundary outputs pass through `parse_sandboxed_state_diff` and constraint gates (`Pre-Rules -> Learned -> Post-Rules`). | `ewm_engine/core/dynamics.py`, `ewm_engine/dynamics/router.py` |
| **LLM02** | Sensitive Information Disclosure | Connector PII is pseudonymized with 128-bit HMAC-SHA256 prior to world ingestion; OTel GenAI/MCP spans default to `capture_content=False`; `SecretStr` masks credentials. | `ewm_engine/connectors/base.py`, `ewm_engine/integrations/otel.py` |
| **LLM03** | Supply Chain | `uv.lock` pinned dependencies, SHA-256 weight checksums in `LearnedModelRegistry`, native Apache-2.0 OCEL 2.0 replacing in-process AGPL `pm4py` (`ADR-055`). | `pyproject.toml`, `uv.lock`, `tests/architecture/test_import_boundaries.py` |
| **LLM05** | Improper Output Handling | Sandboxed JSON diff parser (`parse_sandboxed_state_diff`) rejects non-finite floats, unretrieved `rule_id` claims, and malformed JSON by returning a safe no-op (`is_noop=True`). | `ewm_engine/core/dynamics.py`, `tests/test_cda_dynamics.py` |
| **LLM06** | Excessive Agency | Read-only enterprise connectors (`read_only_enforced=True`), `ReadOnlySQLVerifier`, and fail-closed `RBACAuthorizer` on REST/MCP actions. | `ewm_engine/connectors/base.py`, `ewm_engine/evaluation/enterpriseops_gym.py`, `ewm_engine/service/security.py` |
| **LLM09** | Misinformation / Hallucinated Causality | `ProvenanceStrictPolicy` refuses non-identifiable counterfactuals (`NOT_IDENTIFIED`), enforces conservative `EvidenceLevel`, and verifies narrative explanations (`verify_explanation`). | `ewm_engine/mcp/provenance_strict.py`, `ewm_engine/provenance/explainability.py` |
| **LLM10** | Unbounded Consumption | `BoundedStateStore` LRU cap (`max_entries`) in MCP server, `MAX_SWE_GRAPH_NODES = 2000`, `BenchmarkTimeoutError` deadlines, and solver time/iteration caps (`ADR-018`). | `ewm_engine/service/security.py`, `ewm_engine/mcp/server.py`, `ewm_engine/evaluation/evaluator.py` |

*(Categories `LLM04` Data/Model Poisoning, `LLM07` System Prompt Leakage, and `LLM08` Vector/Embedding Weaknesses are mitigated via SHA-256 weight verification, static declarative `ConfigurationDatastore` rules without remote vector DBs, and deterministic core execution.)*

---

## 4. OWASP Top 10 for Agentic Applications (2026: `ASI01`–`ASI10`)

The **Lethal Trifecta** for agentic systems combines (1) access to private enterprise data, (2) exposure to untrusted inputs, and (3) external side-effecting write tools. `ewm-engine` structurally breaks the Lethal Trifecta by enforcing **Least Agency**: enterprise connectors are read-only (`read_only_enforced=True`) and simulation/counterfactual tools operate strictly on immutable in-memory branches without external write-back.

| ID | Agentic Risk (2026) | Control in `ewm-engine` | Verification / Residual Risk |
| :--- | :--- | :--- | :--- |
| **ASI01** | Agent Goal Hijack | Deterministic transition kernel and `WorldFactory` closed registries prevent untrusted prompts from altering physical/accounting transition equations. | `tests/test_cda_dynamics.py`, `tests/security/test_yaml_deserialization.py` |
| **ASI02** | Tool Misuse & Exploitation | Strict Pydantic `extra="forbid"` input models (`ewm_engine/mcp/safety.py`), `ReadOnlySQLVerifier`, and pre-action `check_constraints` gate. | `tests/unit/test_mcp_server.py`, `tests/benchmark/test_enterpriseops_gym_e8.py` |
| **ASI03** | Identity & Privilege Abuse | Optional `AuthProvider` + `RBACAuthorizer` + `Principal.tenant_id` scoping across REST and MCP boundaries (`ADR-056`), failing closed on missing/invalid credentials or cross-tenant access. | `tests/unit/test_enterprise_seams.py` |
| **ASI04** | Agentic Supply Chain Vulnerabilities | 115/115 SHA-pinned GitHub Actions, digest-pinned non-root `Dockerfile`, `pip-audit`, CycloneDX SBOM, and zero in-process AGPL imports (`ADR-055`). | `scripts/check_action_pins.py`, `tests/security/test_devsecops_hygiene.py`, `tests/architecture/test_import_boundaries.py` |
| **ASI05** | Unexpected Code Execution (RCE) | `StrictSafeLoader` blocks YAML object tags; `_safe_eval_expr` uses a restricted Python AST allow-list; `WSL` uses a sandboxed grammar parser. | `tests/security/test_yaml_deserialization.py`, `scripts/run_fuzz_smoke.py` |
| **ASI06** | Memory & Context Poisoning | `BoundedStateStore` enforces deterministic LRU eviction and `(tenant_id, key)` isolation on MCP run/trace/world stores, preventing cross-tenant contamination and unbounded memory growth. | `tests/unit/test_enterprise_seams.py` |
| **ASI07** | Insecure Inter-Agent Communication | `MultiAgentMediator` and `WorldState` immutability (`MappingProxyType`) prevent shared mutable state corruption across concurrent agents; signed `Provenance` hashes verify lineage. | `tests/core/test_state_immutability_and_branching.py`, `tests/core/test_swe_dag_and_concurrency.py` |
| **ASI08** | Cascading Failures | Hard post-transition constraint invalidation (`TrajectoryStatus.INVALID`), `MahalanobisOODAndDriftDetector` (`AbstainException`), and `ValidityLimitAbstentionGate` (`"DO_NOT_USE_ME_HERE"`). | `tests/core/test_learned_calibration_and_ood.py`, `tests/unit/test_validity_limits.py` |
| **ASI09** | Human-Agent Trust Exploitation | Mandatory epistemic disclaimers (`P_model != P_real`), conservative `EvidenceLevel` stamping, causal refusal (`NOT_IDENTIFIED`), and `verify_explanation` narrative fidelity checks. | `tests/unit/test_mcp_server.py`, `tests/unit/test_explainability_fidelity.py` |
| **ASI10** | Rogue Agents | Read-only airgap (`read_only_enforced=True`), immutable audit sinks (`SecurityAuditEvent`), and OPA Gatekeeper policy template (`opa_policies/remediation_policy.rego`). | `tests/unit/test_connectors.py`, `tests/unit/test_enterprise_seams.py`, `tests/security/test_devsecops_hygiene.py` |

---

## 5. Disclosure & Reporting

For vulnerability reporting timelines, supported versions, and private disclosure instructions, see [`SECURITY.md`](https://github.com/vfcarida/Enterprise-World-Model-Engine/blob/main/SECURITY.md).
