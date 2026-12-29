"""TDD verification suite for T-06 Open-Core enterprise seams (ADR-056)."""

from __future__ import annotations

import json
import time

import pytest

from ewm_engine import __version__ as ENGINE_VERSION
from ewm_engine.core.entities import Entity
from ewm_engine.core.resources import Resource
from ewm_engine.core.state import WorldState
from ewm_engine.core.world import World
from ewm_engine.mcp.server import EwmMcpServer, ServerConfig, create_mcp_server
from ewm_engine.service.fastapi_app import BuiltInSimulationApp, create_simulation_app
from ewm_engine.service.runner import JobStatus, LocalJobRunner
from ewm_engine.service.security import (
    AllowAllLocalAuthProvider,
    AuditSink,
    AuthenticationError,
    AuthorizationError,
    AuthProvider,
    BoundedStateStore,
    InMemoryAuditSink,
    Principal,
    RBACAuthorizer,
    RoleBasedAuthorizer,
    SecurityAuditEvent,
    StaticBearerTokenAuthProvider,
)
from ewm_engine.simulation.scenario import Scenario

SAMPLE_MCP_YAML = """
schema_version: "1.0.0"
world:
  name: "Enterprise_Seams_Test_World"
entities:
  - id: "node_1"
    type: "service"
resources:
  - id: "budget"
    current: 100.0
    min_value: 0.0
    max_value: 500.0
constraints: []
"""


def _build_world() -> World:
    return World(
        initial_state=WorldState(
            step=0,
            entities={"e1": Entity(id="e1", type="service")},
            resources={"budget": Resource(id="budget", current=100.0)},
        )
    )


def test_security_protocols_and_bounded_state_store_lru_and_tenant_isolation() -> None:
    """Verify Protocols, constant-time bearer auth, RBAC, audit sink, and LRU eviction."""
    p_a = Principal(subject="alice", tenant_id="tenant-a", roles=("operator",))
    p_b = Principal(subject="bob", tenant_id="tenant-b", roles=("viewer",))

    auth = StaticBearerTokenAuthProvider({"tok-alice-secret": p_a, "tok-bob-secret": p_b})
    authz = RoleBasedAuthorizer()
    sink = InMemoryAuditSink(max_events=10)

    assert isinstance(auth, AuthProvider)
    assert isinstance(AllowAllLocalAuthProvider(), AuthProvider)
    assert isinstance(authz, RBACAuthorizer)
    assert isinstance(sink, AuditSink)
    assert "tok-alice-secret" not in repr(auth)

    assert auth.authenticate({"Authorization": "Bearer tok-alice-secret"}) == p_a
    assert auth.authenticate({"X-API-Key": "tok-bob-secret"}) == p_b

    with pytest.raises(AuthenticationError) as exc_info:
        auth.authenticate({"Authorization": "Bearer wrong-secret-token"})
    assert "wrong-secret-token" not in str(exc_info.value)

    assert authz.authorize(p_a, "simulate", "/simulate") is True
    assert authz.authorize(p_b, "simulate", "/simulate") is False
    assert authz.authorize(p_b, "read", "/jobs/1") is True

    # BoundedStateStore LRU eviction and strict tenant isolation
    store: BoundedStateStore[str] = BoundedStateStore(max_entries=2)
    store.set("k1", "v1", tenant_id="tenant-a")
    store.set("k2", "v2", tenant_id="tenant-a")
    # Touch k1 so k2 becomes least-recently-used
    assert store.get("k1", tenant_id="tenant-a") == "v1"
    # Cross-tenant lookup returns None
    assert store.get("k1", tenant_id="tenant-b") is None
    assert store.tenant_owner("k1") == "tenant-a"
    # Inserting k3 evicts k2
    store.set("k3", "v3", tenant_id="tenant-b")
    assert len(store) == 2
    assert store.get("k2", tenant_id="tenant-a") is None
    assert store.get("k1", tenant_id="tenant-a") == "v1"
    assert store.get("k3", tenant_id="tenant-b") == "v3"

    with pytest.raises(ValueError, match="max_entries"):
        BoundedStateStore(max_entries=0)


def test_builtin_simulation_app_authn_rbac_tenant_isolation_audit_and_ready() -> None:
    """Verify REST app enforces AuthN (401), RBAC (403), tenant isolation (403), audit, and /ready."""
    p_ops_a = Principal(subject="alice", tenant_id="tenant-a", roles=("operator",))
    p_view_a = Principal(subject="carol", tenant_id="tenant-a", roles=("viewer",))
    p_ops_b = Principal(subject="bob", tenant_id="tenant-b", roles=("operator",))

    auth = StaticBearerTokenAuthProvider(
        {
            "secret-alice": p_ops_a,
            "secret-carol": p_view_a,
            "secret-bob": p_ops_b,
        }
    )
    authz = RoleBasedAuthorizer()
    sink = InMemoryAuditSink()

    runner = LocalJobRunner(max_workers=2)
    world = _build_world()
    app = BuiltInSimulationApp(
        runner=runner,
        world=world,
        auth_provider=auth,
        authorizer=authz,
        audit_sink=sink,
        max_store_entries=50,
    )

    # Health and readiness probes work without auth and report dynamic engine version
    health = app.get("/health")
    ready = app.get("/ready")
    assert health.status_code == 200
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert ready.json()["version"] == ENGINE_VERSION

    scenario_payload = {
        "scenario": Scenario(scenario_id="sec_scn", horizon=2, samples=1).model_dump()
    }

    # 1. Missing credentials -> 401 fail-closed
    r_unauth = app.post("/simulate", json=scenario_payload)
    assert r_unauth.status_code == 401

    # 2. Viewer role attempting POST /simulate -> 403 fail-closed
    r_forbid = app.post(
        "/simulate",
        json=scenario_payload,
        headers={"Authorization": "Bearer secret-carol"},
    )
    assert r_forbid.status_code == 403

    # 3. Operator in tenant-a succeeds
    r_ok = app.post(
        "/simulate",
        json=scenario_payload,
        headers={"Authorization": "Bearer secret-alice"},
    )
    assert r_ok.status_code == 200
    job_id = r_ok.json()["job_id"]
    fp = r_ok.json()["fingerprint"]

    # Wait briefly for completion
    for _ in range(50):
        if runner.get_job(job_id).status == JobStatus.COMPLETED:
            break
        time.sleep(0.05)

    # Same-tenant viewer can read job and result
    assert (
        app.get(f"/jobs/{job_id}", headers={"Authorization": "Bearer secret-carol"}).status_code
        == 200
    )
    assert (
        app.get(f"/results/{fp}", headers={"Authorization": "Bearer secret-carol"}).status_code
        == 200
    )

    # 4. Cross-tenant operator (tenant-b) attempting to read tenant-a job/result -> 403
    assert (
        app.get(f"/jobs/{job_id}", headers={"Authorization": "Bearer secret-bob"}).status_code
        == 403
    )
    assert (
        app.get(f"/results/{fp}", headers={"Authorization": "Bearer secret-bob"}).status_code == 403
    )

    # 5. Audit sink recorded allow/deny decisions with zero raw token leakage
    assert len(sink.events) >= 7
    assert any(isinstance(ev, SecurityAuditEvent) and ev.decision == "deny" for ev in sink.events)
    assert any(ev.decision == "allow" and ev.subject == "alice" for ev in sink.events)
    serialized_audit = json.dumps([ev.model_dump() for ev in sink.events])
    for secret in ("secret-alice", "secret-carol", "secret-bob"):
        assert secret not in serialized_audit

    # Zero-arg backwards compatibility on factory
    compat_app = create_simulation_app(runner=runner, world=world)
    assert compat_app is not None
    runner.shutdown(wait=True)


def test_mcp_server_enterprise_seams_bounded_store_and_tenant_isolation() -> None:
    """Verify EwmMcpServer enforces AuthN, RBAC, tenant isolation, LRU eviction, and dynamic version."""
    p_ops_a = Principal(subject="alice", tenant_id="tenant-a", roles=("operator",))
    p_view_a = Principal(subject="carol", tenant_id="tenant-a", roles=("viewer",))
    p_ops_b = Principal(subject="bob", tenant_id="tenant-b", roles=("operator",))

    auth = StaticBearerTokenAuthProvider(
        {
            "mcp-tok-alice": p_ops_a,
            "mcp-tok-carol": p_view_a,
            "mcp-tok-bob": p_ops_b,
        }
    )
    authz = RoleBasedAuthorizer()
    sink = InMemoryAuditSink()

    cfg = ServerConfig(server_name="ewm-enterprise", max_store_entries=2)
    assert cfg.version == ENGINE_VERSION

    server = EwmMcpServer(
        config=cfg,
        auth_provider=auth,
        authorizer=authz,
        audit_sink=sink,
    )

    # 1. Missing credentials fails closed
    with pytest.raises(AuthenticationError):
        server.simulate(world_yaml=SAMPLE_MCP_YAML, horizon=2, samples=1, seed=1)

    # 2. Viewer role denied simulate
    with server.request_context({"Authorization": "Bearer mcp-tok-carol"}):
        with pytest.raises(AuthorizationError):
            server.simulate(world_yaml=SAMPLE_MCP_YAML, horizon=2, samples=1, seed=1)

    # 3. Operator runs 3 simulations -> BoundedStateStore(max_entries=2) evicts run 1 cleanly
    run_ids: list[str] = []
    with server.request_context({"Authorization": "Bearer mcp-tok-alice"}):
        for seed_val in (1, 2, 3):
            res = server.simulate(world_yaml=SAMPLE_MCP_YAML, horizon=2, samples=1, seed=seed_val)
            run_ids.append(res["run_id"])

        assert len(server._runs_store) == 2
        # Oldest run was evicted; newest runs exist for tenant-a
        assert "error" in json.loads(server.get_run(run_ids[0]))
        assert json.loads(server.get_run(run_ids[2]))["run_id"] == run_ids[2]

    # 4. Cross-tenant isolation: tenant-b cannot read tenant-a's run via explain or get_run
    with server.request_context({"Authorization": "Bearer mcp-tok-bob"}):
        assert server.explain(run_ids[2])["status"] == "NOT_FOUND"
        assert "error" in json.loads(server.get_run(run_ids[2]))

    # 5. Audit sink captured events with zero raw token leakage
    assert len(sink.events) >= 5
    serialized = json.dumps([e.model_dump() for e in sink.events])
    for secret in ("mcp-tok-alice", "mcp-tok-carol", "mcp-tok-bob"):
        assert secret not in serialized

    # Backwards-compatible zero-auth factory still works identically
    default_server = create_mcp_server()
    assert default_server.config.version == ENGINE_VERSION
