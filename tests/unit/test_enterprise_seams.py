"""TDD verification suite for T-06 Open-Core enterprise seams (ADR-056)."""

from __future__ import annotations

import json
import time
from pathlib import Path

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


def test_security_store_edge_cases_and_authorizer_fail_closed(tmp_path: Path) -> None:
    """Cover BoundedStateStore utility APIs, fail-closed authorizer-only app, and safe path loading."""
    from ewm_engine.core.spec import WorldSpec
    from ewm_engine.induction.schema import induce_schema

    store: BoundedStateStore[str] = BoundedStateStore(max_entries=3)
    assert store.max_entries == 3
    store.set("a", "v1", tenant_id="t1")
    store.set("a", "v2", tenant_id="t1")  # update existing key path
    store.set("b", "v3", tenant_id="t2")
    assert store.contains("a", tenant_id="t1") is True
    assert store.contains("a", tenant_id="t2") is False
    assert store.keys() == ("a", "b")
    assert store.keys(tenant_id="t1") == ("a",)
    assert store.tenant_owner("missing") is None

    local_principal = AllowAllLocalAuthProvider().authenticate({})
    assert local_principal.subject == "local-dev"

    with pytest.raises(ValueError, match="at least one token"):
        StaticBearerTokenAuthProvider({})
    with pytest.raises(ValueError, match="max_events"):
        InMemoryAuditSink(max_events=0)

    # Authorizer without auth_provider must fail closed with 401
    runner = LocalJobRunner(max_workers=1)
    world = _build_world()
    sink = InMemoryAuditSink()
    authz_only = BuiltInSimulationApp(
        runner=runner,
        world=world,
        authorizer=RoleBasedAuthorizer(),
        audit_sink=sink,
    )
    assert authz_only.get("/jobs/missing").status_code == 401
    assert authz_only.get("/results/missing").status_code == 401
    runner.shutdown(wait=True)

    # Safe YAML and SQL file-path loading (guards against Linux Errno 36 on inline strings)
    yaml_file = tmp_path / "world.yaml"
    yaml_file.write_text(SAMPLE_MCP_YAML, encoding="utf-8")
    spec_from_path = WorldSpec.from_yaml(yaml_file)
    spec_from_str_path = WorldSpec.from_yaml(str(yaml_file))
    assert spec_from_path.world.name == "Enterprise_Seams_Test_World"
    assert spec_from_str_path.world.name == "Enterprise_Seams_Test_World"

    sql_file = tmp_path / "schema.sql"
    sql_file.write_text(
        "CREATE TABLE items (item_id TEXT PRIMARY KEY, stock REAL CHECK (stock >= 0));\n",
        encoding="utf-8",
    )
    spec_ddl, _rep_ddl = induce_schema(ddl=str(sql_file))
    spec_db, _rep_db = induce_schema(db=str(sql_file))
    assert len(spec_ddl.entities) >= 1
    assert len(spec_db.entities) >= 1


def test_fastapi_simulation_app_endpoints_when_fastapi_installed() -> None:
    """Exercise real FastAPI routes (/health, /ready, /simulate, /jobs, /results) when installed."""
    from ewm_engine.service.fastapi_app import is_fastapi_available

    if not is_fastapi_available():
        pytest.skip("fastapi optional extra not installed")

    from starlette.testclient import TestClient

    p_ops = Principal(subject="alice", tenant_id="t1", roles=("operator",))
    auth = StaticBearerTokenAuthProvider({"tok-ops": p_ops})
    authz = RoleBasedAuthorizer()
    sink = InMemoryAuditSink()
    runner = LocalJobRunner(max_workers=2)
    world = _build_world()

    app = create_simulation_app(
        runner=runner,
        world=world,
        auth_provider=auth,
        authorizer=authz,
        audit_sink=sink,
    )
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200

    # Missing auth -> 401
    scenario_payload = {
        "scenario": Scenario(scenario_id="fa_scn", horizon=2, samples=1).model_dump()
    }
    assert client.post("/simulate", json=scenario_payload).status_code == 401

    hdrs = {"Authorization": "Bearer tok-ops"}
    resp = client.post("/simulate", json=scenario_payload, headers=hdrs)
    assert resp.status_code == 200
    body = resp.json()
    job_id = body["job_id"]
    fp = body["fingerprint"]

    for _ in range(50):
        if runner.get_job(job_id).status == JobStatus.COMPLETED:
            break
        time.sleep(0.05)

    assert client.get(f"/jobs/{job_id}", headers=hdrs).status_code == 200
    assert client.get(f"/results/{fp}", headers=hdrs).status_code == 200
    assert client.get("/jobs/nonexistent", headers=hdrs).status_code == 404
    runner.shutdown(wait=True)


def test_genai_mcp_telemetry_error_and_optional_attributes() -> None:
    """Cover error status and optional GenAI/MCP span attributes in GenAIMcpTelemetryAdapter."""
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from ewm_engine.integrations.otel import GenAIMcpTelemetryAdapter

    exporter = InMemorySpanExporter()
    tp = TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    mp = MeterProvider(metric_readers=[reader])

    adapter = GenAIMcpTelemetryAdapter(tracer_provider=tp, meter_provider=mp, capture_content=True)
    adapter.record_mcp_invocation(
        method_name="ewm_simulate",
        resource_uri="ewm://runs/1",
        tenant_id="t1",
        fingerprint="abc123",
        duration_ms=12.5,
        status="error",
        error_message="constraint violation",
        tool_arguments='{"horizon": 5}',
        tool_result='{"error": "boom"}',
    )
    adapter.record_genai_invocation(
        operation_name="reason",
        model="local-rule-engine",
        input_tokens=10,
        output_tokens=5,
        rule_ids=("R1",),
        prompt_version="v1",
        duration_ms=4.2,
        error_message="rule parse failed",
        prompt_text="prompt",
        completion_text="completion",
    )
    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    assert spans[0].attributes is not None
    assert spans[0].attributes["mcp.resource.uri"] == "ewm://runs/1"
    assert spans[1].attributes is not None
    assert spans[1].attributes["ewm.prompt_version"] == "v1"


def test_ocel_file_path_and_inline_ingestion_guards(tmp_path: Path) -> None:
    """Cover file-path and inline-string branches in StateEncoder XML/CSV/XES ingestion."""
    from ewm_engine.core.ocel import StateEncoder

    xml_payload = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<log>"
        "<objects><object id='o1' type='order'/></objects>"
        "<events><event id='e1' type='created' time='2026-01-01T00:00:00Z'>"
        "<objects><relationship object-id='o1' qualifier='primary'/></objects>"
        "</event></events>"
        "</log>"
    )
    csv_payload = (
        "event_id,event_type,timestamp,objects\ne2,shipped,2026-01-01T01:00:00Z,order:o1\n"
    )
    xes_payload = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<log>"
        "<trace>"
        '<string key="concept:name" value="case_1"/>'
        "<event>"
        '<string key="concept:name" value="approved"/>'
        '<date key="time:timestamp" value="2026-01-01T02:00:00Z"/>'
        "</event>"
        "</trace>"
        "</log>"
    )

    xml_file = tmp_path / "events.xml"
    csv_file = tmp_path / "events.csv"
    xes_file = tmp_path / "events.xes"
    xml_file.write_text(xml_payload, encoding="utf-8")
    csv_file.write_text(csv_payload, encoding="utf-8")
    xes_file.write_text(xes_payload, encoding="utf-8")

    enc = StateEncoder(":memory:")
    enc_inline = StateEncoder(":memory:")
    try:
        assert enc.encode_xml(str(xml_file)) == 1
        assert enc.ingest_csv(str(csv_file)) == 1
        assert enc.ingest_xes(str(xes_file)) == 1
        # Also test inline strings (including >256-byte inline payload)
        assert enc_inline.encode_xml(xml_payload + (" " * 260)) == 1
        assert enc_inline.ingest_csv(csv_payload) == 1
        assert enc_inline.ingest_xes(xes_payload + (" " * 260)) == 1
    finally:
        enc.close()
        enc_inline.close()
