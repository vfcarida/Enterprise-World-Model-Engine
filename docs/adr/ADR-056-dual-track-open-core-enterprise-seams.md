---
status: accepted
date: 2026-12-29
decision-makers: Vinicius Caridá
extends:
  - ADR-029
  - ADR-045
---

# ADR-056: Dual-Track Open-Core Enterprise Seams for REST and MCP Boundaries

## Context

`ewm-engine` is distributed under an Apache-2.0 open-source license with a zero-dependency CPU core (`pydantic`, `numpy`, `pyyaml`) while increasingly serving enterprise evaluation pilots and agentic deployments over REST (`ewm_engine.service.fastapi_app`) and Model Context Protocol (`ewm_engine.mcp.server`).

Before this decision:
1. Both `BuiltInSimulationApp` / FastAPI routes (`ADR-029`) and `EwmMcpServer` (`ADR-045`) lacked pluggable authentication, role-based authorization, tenant isolation, and security audit seams.
2. `EwmMcpServer` persisted runs, traces, worlds, and induction reports in unbounded in-memory Python `dict`s, creating an OWASP Agentic Top 10 `ASI06` (memory/context exhaustion and cross-tenant leakage) risk in long-running server processes.
3. Neither service exposed a dedicated `/ready` readiness probe alongside `/health`, and service version strings were hardcoded rather than resolved from `ewm_engine.__version__`.

## Decision Drivers

- **Dual-Track Open-Core Clarity:** Keep the Apache-2.0 kernel 100% free of commercial IdP/RBAC SDKs while providing clean, typed, `@runtime_checkable` extension seams for enterprise adapters (OIDC/OAuth 2.1, OPA/Cedar, SIEM sinks).
- **Zero Breaking Changes:** Existing zero-argument callers of `create_simulation_app(...)` and `create_mcp_server(...)`, as well as all Pydantic `extra="forbid"` MCP tool schemas, must remain backwards-compatible.
- **Fail-Closed Security:** When an `AuthProvider` or `RBACAuthorizer` is configured, missing credentials, invalid tokens, unauthorized actions, or cross-tenant resource lookups must fail closed (`401`/`403` in REST, `AuthenticationError`/`AuthorizationError` in MCP) without echoing raw secrets.

## Considered Options (Design-It-Twice)

### Option 1: Bundle Full OIDC/JWKS, OPA, and External Cache Backends in Core
- Embed `python-jose`/`PyJWT`, `redis`, and IdP-specific middleware directly into `ewm_engine/service` and `ewm_engine/mcp`.
- **Rejected:** Violates minimal CPU-only dependency discipline, bloats supply-chain surface, and locks enterprise adopters into a single identity/policy stack.

### Option 2: Zero-Dependency Open-Core Ports & Minimal Reference Adapters (Selected)
- Introduce `src/ewm_engine/service/security.py` containing only standard-library + Pydantic primitives:
  - Frozen models: `Principal`, `SecurityAuditEvent` (distinct from `ewm_engine.mcp.provenance_strict.AuditEvent` to avoid namespace collision).
  - Runtime-checkable Protocols: `AuthProvider`, `RBACAuthorizer`, `AuditSink`.
  - `BoundedStateStore[T]`: deterministic `OrderedDict` LRU store keyed by `(tenant_id, key)` with configurable `max_entries` (default `1000`).
  - Four minimal reference adapters: `AllowAllLocalAuthProvider`, `StaticBearerTokenAuthProvider` (constant-time `hmac.compare_digest`), `RoleBasedAuthorizer`, and `InMemoryAuditSink`.
- Wire optional seams into `BuiltInSimulationApp`, `create_simulation_app`, and `EwmMcpServer` (via a `contextvars.ContextVar` `request_context(credentials)` manager so MCP tool JSON schemas remain completely unchanged), add `/ready`, and resolve version dynamically from `ewm_engine.__version__`.

## Consequences

### Positive
- Clean open-core boundary: OSS users enjoy zero-friction local execution, while enterprise deployments plug in OIDC/OAuth 2.1, RBAC/ABAC, and SIEM audit sinks without forking `ewm-engine`.
- Directly mitigates OWASP ASVS 5.0 V6/V8/V10 and OWASP Agentic Top 10 `ASI03` (Identity & Privilege Abuse) and `ASI06` (Memory & Context Poisoning).
- Eliminates version-string drift by resolving service versions dynamically from `ewm_engine.__version__`.

### Negative / Trade-Offs
- Production deployments requiring distributed OIDC token validation, remote HTTP `Origin` checks, or shared Redis-backed state stores must implement the `AuthProvider` / `AuditSink` protocols or adopt upcoming `v1.7` enterprise adapters.

## Links
- Extends [ADR-029](ADR-029-interop-cosim-multiagent-reporting-serving-trackers.md)
- Extends [ADR-045](ADR-045-model-context-protocol-server-and-agentic-substrate.md)
- Related: [Security Architecture & Agentic Threat Model](../explanation/threat-model.md)
