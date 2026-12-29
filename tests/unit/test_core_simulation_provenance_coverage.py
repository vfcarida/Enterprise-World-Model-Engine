"""Targeted unit tests for core, simulation, and provenance modules (T-04)."""

from __future__ import annotations

import json
import sys
import types
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pytest

from ewm_engine.actors.base import Actor, ActorContext
from ewm_engine.constraints.results import ConstraintResult, ConstraintSeverity
from ewm_engine.core._canonical import (
    canonical_json_dumps,
    canonical_sha256,
    fast_canonical_sha256,
    normalize_canonical_value,
)
from ewm_engine.core.actions import Action, Intervention
from ewm_engine.core.context import (
    AuditMetadataContextDiscovery,
    AutomationRuleConfig,
    ContextSnapshot,
    ContractTermConfig,
    ServiceEndpointConfig,
    WorkflowConfig,
)
from ewm_engine.core.dynamics import (
    BusinessRule,
    RuleGuidedReasoningClient,
    _safe_eval_expr,
    parse_sandboxed_state_diff,
)
from ewm_engine.core.entities import Entity, Relationship
from ewm_engine.core.events import ExogenousEvent, ExogenousEventSource
from ewm_engine.core.migration import (
    migrate_v1_to_v2,
    migrate_v2_to_v1,
    validate_migration_roundtrip,
)
from ewm_engine.core.resources import Resource
from ewm_engine.core.seed import seed_everything
from ewm_engine.core.state import WorldState
from ewm_engine.core.trust import UnqualifiedCausalClaimError
from ewm_engine.core.world import World
from ewm_engine.dynamics.base import TransitionResult
from ewm_engine.dynamics.deterministic import DeterministicDynamics
from ewm_engine.exceptions import InvalidWorldStateError, SimulationConfigurationError
from ewm_engine.provenance.evidence import EvidenceLevel
from ewm_engine.provenance.manifest import (
    _resolve_git_commit,
    create_run_manifest,
)
from ewm_engine.provenance.metadata import Provenance
from ewm_engine.simulation.backends import (
    ArrayBackend,
    BackendType,
    CertificationStatus,
    CuPyBackend,
    JaxBackend,
    NumPyBackend,
    resolve_backend,
)
from ewm_engine.simulation.executors import (
    DaskExecutor,
    MultiprocessingExecutor,
    RayExecutor,
    SerialExecutor,
    _dask_worker_entrypoint,
    _mp_worker_entrypoint,
    _ray_worker_entrypoint,
    resolve_executor,
)
from ewm_engine.simulation.scenario import Scenario, ScheduledAction
from ewm_engine.simulation.trajectory import (
    SimulationResult,
    StepRecord,
    Trajectory,
    TrajectoryStatus,
)


def _minimal_state(step: int = 0) -> WorldState:
    return WorldState(
        step=step,
        timestamp=float(step),
        entities={
            "e1": Entity(id="e1", type="Service", attributes={"status": "ok"}),
            "e2": Entity(id="e2", type="Service", attributes={"status": "ok"}),
        },
        resources={
            "cash": Resource(id="cash", current=100.0, max_value=500.0),
            "reserve": Resource(id="reserve", current=50.0, max_value=500.0),
        },
        relationships=(Relationship(source="e1", target="e2", type="depends_on"),),
    )


class _DummyActor(Actor):
    def __init__(self, actor_id: str = "actor_1") -> None:
        self._actor_id = actor_id

    @property
    def actor_id(self) -> str:
        return self._actor_id

    def act(
        self,
        state: WorldState,
        context: ActorContext,
    ) -> list[Action]:
        _ = (state, context)
        return []


class _DummyEventSource(ExogenousEventSource):
    def sample(
        self,
        state: WorldState,
        step: int,
        rng: Any,
    ) -> list[ExogenousEvent]:
        _ = (state, step, rng)
        return []


def _minimal_world() -> World:
    return World(
        initial_state=_minimal_state(),
        dynamics=DeterministicDynamics(transition_fn=lambda s, a, e: s),
        actors=[_DummyActor("ops_actor")],
        event_sources=[_DummyEventSource()],
    )


# ---------------------------------------------------------------------------
# core/_canonical.py
# ---------------------------------------------------------------------------


def test_canonical_normalization_and_fast_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    naive_dt = datetime(2026, 1, 1, 12, 0, 0)
    aware_dt = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    assert normalize_canonical_value(naive_dt) == normalize_canonical_value(aware_dt)
    assert normalize_canonical_value(-0.0) == 0.0
    assert normalize_canonical_value(b"abc") == "abc"
    assert normalize_canonical_value(None) is None
    assert normalize_canonical_value({3, 1, 2}) == [1, 2, 3]
    assert normalize_canonical_value(frozenset({"b", "a"})) == ["a", "b"]
    assert normalize_canonical_value((1, 2)) == [1, 2]
    assert isinstance(normalize_canonical_value(_minimal_state()), dict)

    class _CustomObj:
        def __str__(self) -> str:
            return "custom_token"

    assert normalize_canonical_value(_CustomObj()) == "custom_token"

    with pytest.raises(InvalidWorldStateError, match="non-finite"):
        normalize_canonical_value(float("nan"))
    with pytest.raises(InvalidWorldStateError, match="non-finite"):
        normalize_canonical_value(float("inf"))

    assert canonical_json_dumps({"b": 2, "a": 1}) == '{"a":1,"b":2}'
    expected = canonical_sha256({"a": 1})
    assert fast_canonical_sha256({"a": 1}) == expected

    # Exercise native accelerator hit + fallback
    fake_native = types.ModuleType("ewm_engine_native")
    fake_native.canonical_sha256 = lambda _obj: "a" * 64  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ewm_engine_native", fake_native)
    monkeypatch.setattr(
        "ewm_engine.core._canonical.is_native_accel_available",
        lambda: True,
    )
    assert fast_canonical_sha256({"a": 1}) == "a" * 64

    def _boom(_obj: Any) -> str:
        raise RuntimeError("native failure")

    fake_native.canonical_sha256 = _boom  # type: ignore[attr-defined]
    assert fast_canonical_sha256({"a": 1}) == expected


# ---------------------------------------------------------------------------
# core/migration.py
# ---------------------------------------------------------------------------


def test_migration_v1_v2_roundtrip_and_errors() -> None:
    st_v1 = _minimal_state()
    assert validate_migration_roundtrip(st_v1) is True

    raw_dict = st_v1.to_dict()
    st_v2_from_dict = migrate_v1_to_v2(raw_dict)
    assert st_v2_from_dict.schema_version == "2.0.0"
    assert st_v2_from_dict.entities["e1"].attributes["temporal_valid_from"] is None
    assert st_v2_from_dict.relationships[0].attributes["weight"] == 1.0

    # Down-migrate from dict as well
    st_v1_from_dict = migrate_v2_to_v1(st_v2_from_dict.to_dict())
    assert st_v1_from_dict.schema_version == "1.0.0"
    assert "temporal_valid_from" not in st_v1_from_dict.entities["e1"].attributes

    with pytest.raises(InvalidWorldStateError, match="Unsupported source type"):
        migrate_v1_to_v2(123)  # type: ignore[arg-type]

    with pytest.raises(InvalidWorldStateError, match="Unsupported source type"):
        migrate_v2_to_v1("invalid")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# core/seed.py
# ---------------------------------------------------------------------------


def test_seed_everything_with_mocked_torch_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    flags_cpu = seed_everything(123, deterministic=True, warn_cuda=False)
    assert flags_cpu["master_seed"] == 123
    assert flags_cpu["numpy_seeded"] is True

    class _FakeCudnn:
        deterministic = False
        benchmark = True

    class _FakeBackends:
        cudnn = _FakeCudnn()

    class _FakeCuda:
        def __init__(self, available: bool) -> None:
            self._available = available
            self.seeded: int | None = None

        def is_available(self) -> bool:
            return self._available

        def manual_seed_all(self, seed: int) -> None:
            self.seeded = seed

    fake_torch = types.ModuleType("torch")
    fake_torch.manual_seed = lambda _s: None  # type: ignore[attr-defined]
    fake_torch.use_deterministic_algorithms = lambda _b: None  # type: ignore[attr-defined]
    fake_torch.cuda = _FakeCuda(True)  # type: ignore[attr-defined]
    fake_torch.backends = _FakeBackends()  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)

    with pytest.warns(UserWarning, match="CUBLAS_WORKSPACE_CONFIG"):
        flags_warn = seed_everything(7, deterministic=True, warn_cuda=True)
    assert flags_warn["torch_available"] is True
    assert flags_warn["cuda_deterministic"] is True
    assert flags_warn["cublas_warning"] is True

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    flags_ok = seed_everything(7, deterministic=True, warn_cuda=True)
    assert flags_ok["cuda_deterministic"] is True
    assert "cublas_warning" not in flags_ok


# ---------------------------------------------------------------------------
# core/context.py
# ---------------------------------------------------------------------------


def test_context_snapshot_projection_evolution_and_discovery() -> None:
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    t1 = datetime(2026, 12, 31, tzinfo=UTC)
    ctx = ContextSnapshot(
        context_id="ctx_main",
        version="1.0.0",
        tenant_id="tenant_a",
        environment_regime="stress",
        effective_from=t0,
        effective_until=t1,
        workflow_definitions={"wf1": WorkflowConfig(workflow_id="wf1")},
        enabled_automations={"auto1": AutomationRuleConfig(automation_id="auto1")},
        policy_versions={"pol1": "2.0.0"},
        feature_flags={"ff1": True},
        topology_config={"region": "us-east-1"},
        external_services={"svc1": ServiceEndpointConfig(service_id="svc1")},
        active_contracts={"con1": ContractTermConfig(contract_id="con1")},
        parameters={"tax_rate": 0.15},
    )

    # Dotted paths for all 8 domains
    proj_dotted = ctx.project(
        [
            "tenant_id",
            "environment_regime",
            "effective_from",
            "workflow_definitions.wf1",
            "enabled_automations.auto1",
            "policy_versions.pol1",
            "feature_flags.ff1",
            "topology_config.region",
            "external_services.svc1",
            "active_contracts.con1",
            "parameters.tax_rate",
        ]
    )
    assert proj_dotted.tenant_id == "tenant_a"
    assert "wf1" in proj_dotted.workflow_definitions
    assert "auto1" in proj_dotted.enabled_automations
    assert proj_dotted.policy_versions["pol1"] == "2.0.0"
    assert proj_dotted.feature_flags["ff1"] is True
    assert proj_dotted.topology_config["region"] == "us-east-1"
    assert "svc1" in proj_dotted.external_services
    assert "con1" in proj_dotted.active_contracts
    assert proj_dotted.parameters["tax_rate"] == 0.15

    # Full-domain keys
    proj_domains = ctx.project(
        [
            "workflow_definitions",
            "enabled_automations",
            "policy_versions",
            "feature_flags",
            "topology_config",
            "external_services",
            "active_contracts",
            "parameters",
        ]
    )
    assert "wf1" in proj_domains.workflow_definitions
    assert "con1" in proj_domains.active_contracts

    # Bare keys fallback across all 8 dicts
    proj_bare = ctx.project(["wf1", "auto1", "pol1", "ff1", "region", "svc1", "con1", "tax_rate"])
    assert "wf1" in proj_bare.workflow_definitions
    assert "svc1" in proj_bare.external_services
    assert "con1" in proj_bare.active_contracts

    assert ctx.domain_fingerprint(None) == ctx.fingerprint
    assert len(ctx.domain_fingerprint(["parameters.tax_rate"])) == 64

    evolved = ctx.evolve(new_version="1.1.0", environment_regime="nominal")
    assert evolved.parent_version == "1.0.0"
    assert evolved.version == "1.1.0"
    with pytest.raises(ValueError, match="Unknown ContextSnapshot field"):
        ctx.evolve(new_version="1.2.0", nonexistent_field=True)

    assert ctx.is_effective_at(datetime(2026, 6, 1, tzinfo=UTC)) is True
    assert ctx.is_effective_at(datetime(2025, 1, 1, tzinfo=UTC)) is False
    assert ctx.is_effective_at(datetime(2027, 1, 1, tzinfo=UTC)) is False
    assert ContextSnapshot.from_dict(ctx.to_dict()).fingerprint == ctx.fingerprint

    # AuditMetadataContextDiscovery fail-closed check
    discovery = AuditMetadataContextDiscovery()
    with pytest.raises(UnqualifiedCausalClaimError):
        discovery.discover_context({"evidence_level": EvidenceLevel.INTERVENTIONAL})
    certified = discovery.discover_context(
        {
            "evidence_level": "interventional",
            "identification_certificate_id": "cert_001",
            "parameters": {"k": 1},
        }
    )
    assert certified.evidence_level == EvidenceLevel.INTERVENTIONAL


# ---------------------------------------------------------------------------
# core/dynamics.py (RuleGuidedReasoningClient + parse_sandboxed_state_diff)
# ---------------------------------------------------------------------------


def test_rule_guided_reasoning_all_verbs_and_sandboxed_parser() -> None:
    # _safe_eval_expr coverage
    env: dict[str, Any] = {"x": 10.0, "y": 4.0, "nested": {"k": 3.0}, "a.b": 7.0}
    assert _safe_eval_expr("min(x, y)", env) == 4.0
    assert _safe_eval_expr("max(x, y)", env) == 10.0
    assert _safe_eval_expr("abs(-5)", env) == 5
    assert _safe_eval_expr("round(3.14159, 2)", env) == 3.14
    assert _safe_eval_expr("true and (x > y)", env) is True
    assert _safe_eval_expr("false or (x > y)", env) is True
    assert _safe_eval_expr("-y", env) == -4.0
    assert _safe_eval_expr("null", env) is None
    assert _safe_eval_expr("nested.k", env) == 3.0
    assert _safe_eval_expr("a.b", env) == 7.0
    assert _safe_eval_expr("20% * x", env) == pytest.approx(2.0)

    with pytest.raises(ValueError, match="Unknown attribute"):
        _safe_eval_expr("nested.missing", env)
    with pytest.raises(ValueError, match="Unsupported AST node"):
        _safe_eval_expr("[1, 2, 3]", env)

    # RuleGuidedReasoningClient covering every verb + WHEN/IF/ELSE + assignments
    rules = [
        {
            "rule_id": "r_tx",
            "version": "1.0.0",
            "rule_text": (
                "WHEN action.type == 'settle' THEN "
                "TRANSFER 10 FROM cash TO reserve; "
                "DEDUCT 5 FROM cash; "
                "DECREASE reserve BY 2; "
                "ADD 3 TO cash; "
                "INCREASE reserve BY 4; "
                "resource.cash += 1; "
                "resource:reserve -= 1; "
                "delta cash = 2"
            ),
        },
        {
            "rule_id": "r_skip",
            "version": "1.0.0",
            "rule_text": "WHEN action.type == 'other' THEN ADD 99 TO cash",
        },
        {
            "rule_id": "r_if_else",
            "version": "1.0.0",
            "rule_text": "IF cash < 0 THEN set context.flag = true ELSE set memory.last_ok = true",
        },
        {
            "rule_id": "r_ctx",
            "version": "1.0.0",
            "rule_text": "set context.mode = 'strict'; set resource.cash = 95.0",
        },
    ]
    prompt = (
        f"<state_json>{json.dumps({'resources': {'cash': 100.0, 'reserve': 50.0}, 'memory': {}, 'context': {}, 'entities': {}})}</state_json>\n"
        f"<action_json>{json.dumps({'action_type': 'settle', 'parameters': {}})}</action_json>\n"
        f"<retrieved_rules_json>{json.dumps(rules)}</retrieved_rules_json>"
    )
    client = RuleGuidedReasoningClient()
    raw = client.complete("sys", prompt)
    parsed = json.loads(raw)
    assert parsed["resource_deltas"]["cash"] == pytest.approx(-10.0 - 5.0 + 3.0 + 1.0 + 2.0)
    assert parsed["resource_deltas"]["reserve"] == pytest.approx(10.0 - 2.0 + 4.0 - 1.0)
    assert parsed["memory_updates"]["last_ok"] is True
    assert parsed["context_updates"]["mode"] == "strict"
    assert parsed["resource_overrides"]["cash"] == pytest.approx(95.0)

    with pytest.raises(ValueError, match="Missing <foo>"):
        RuleGuidedReasoningClient._extract_tag_json("no tags", "foo")

    # parse_sandboxed_state_diff edge cases and fail-safe no-op
    br = BusinessRule(rule_id="r1", rule_text="ADD 1 TO cash", version="1.0.0")
    fenced = '```json\n{"resource_deltas": {"cash": 5}, "resource_overrides": {"reserve": 40}, "memory_updates": {"k": 1}}\n```'
    diff_ok = parse_sandboxed_state_diff(fenced, [br])
    assert diff_ok.is_noop is False
    assert len(diff_ok.rule_attributions) == 3

    for bad_input in (
        "",
        "[]",
        12345,
        {"resource_deltas": {"cash": float("nan")}},
        {"resource_overrides": {"cash": float("inf")}},
        {"entity_updates": {"e1": "not-a-dict"}},
        {"rule_attributions": "not-a-list"},
        {"rule_attributions": ["not-a-dict"]},
        {"rule_attributions": [{"target_key": "x"}]},
        {"rule_attributions": [{"rule_id": "unretrieved_rule"}]},
    ):
        noop_diff = parse_sandboxed_state_diff(bad_input, [br])
        assert noop_diff.is_noop is True
        assert noop_diff.parse_error is not None

    noop_no_rules = parse_sandboxed_state_diff({"resource_deltas": {"cash": 1.0}}, [])
    assert noop_no_rules.is_noop is True


# ---------------------------------------------------------------------------
# simulation/scenario.py
# ---------------------------------------------------------------------------


def test_scenario_branching_intervention_and_fingerprint() -> None:
    st = _minimal_state()
    act = Action(id="a1", actor_id="ops", type="noop")
    iv = Intervention(id="iv1", description="tighten_policy", parameters={"cap": 10})

    base = Scenario(
        scenario_id="base",
        initial_state=st,
        scheduled_actions=[{"step": 0, "action": act}],  # type: ignore[arg-type]
        metadata={"tag": "v1"},
    )
    assert len(base.scheduled_actions) == 1

    # Non-list coercion fallback
    coerced = Scenario(scheduled_actions=None)  # type: ignore[arg-type]
    assert coerced.scheduled_actions == ()

    branched = base.branch(
        scenario_id="branch_1",
        name="Branched",
        scheduled_actions=[ScheduledAction(step=1, action=act)],
        seed=99,
        intervention=iv,
        metadata={"extra": "ok"},
        horizon=5,
        samples=3,
    )
    assert branched.name == "Branched"
    assert branched.seed == 99
    assert branched.horizon == 5
    assert branched.samples == 3
    assert branched.metadata == {"tag": "v1", "extra": "ok"}
    assert len(branched.fingerprint) == 64

    with_iv = base.with_intervention(iv)
    assert with_iv.scenario_id == "base_iv1"
    assert with_iv.fingerprint != base.fingerprint


# ---------------------------------------------------------------------------
# simulation/backends.py
# ---------------------------------------------------------------------------


def test_simulation_backends_numpy_jax_cupy_and_resolve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    np_b = NumPyBackend()
    assert isinstance(np_b, ArrayBackend)
    assert np_b.backend_type == BackendType.NUMPY
    assert np_b.certification == CertificationStatus.BITWISE_REPRODUCIBLE
    assert np_b.certification_status == CertificationStatus.BITWISE_REPRODUCIBLE
    assert np_b.tolerance_contract == {"rtol": 0.0, "atol": 0.0}
    assert np_b.is_available is True
    assert np.allclose(np_b.zeros((2,)), [0.0, 0.0])
    assert np.allclose(np_b.ones((2,)), [1.0, 1.0])
    assert np.allclose(np_b.clip([-1.0, 5.0], 0.0, 2.0), [0.0, 2.0])
    assert np.allclose(np_b.matmul([[1.0, 2.0]], [[3.0], [4.0]]), [[11.0]])
    assert np.allclose(np_b.to_numpy(np_b.asarray([1, 2])), [1.0, 2.0])

    # JAX uninstalled path
    jax_b = JaxBackend()
    assert jax_b.backend_type == BackendType.JAX
    assert jax_b.certification_status == CertificationStatus.NUMERICALLY_EQUIVALENT_WITH_TOLERANCE
    assert jax_b.tolerance_contract == {"rtol": 1e-6, "atol": 1e-7}
    monkeypatch.setattr("importlib.util.find_spec", lambda _name: None)
    with pytest.raises(SimulationConfigurationError, match="jax"):
        jax_b.asarray([1.0])
    with pytest.raises(SimulationConfigurationError, match="jax"):
        resolve_backend("jax")

    # CuPy uninstalled path
    cp_b = CuPyBackend()
    assert cp_b.backend_type == BackendType.CUPY
    assert cp_b.certification_status == CertificationStatus.NON_CERTIFIED_BACKEND
    assert cp_b.tolerance_contract is None
    with pytest.raises(SimulationConfigurationError, match="cupy"):
        cp_b.asarray([1.0])
    with pytest.raises(SimulationConfigurationError, match="cupy"):
        resolve_backend("cuda")

    class _FakeGpuArr:
        def get(self) -> list[float]:
            return [1.0, 2.0]

    assert np.allclose(cp_b.to_numpy(_FakeGpuArr()), [1.0, 2.0])
    assert np.allclose(cp_b.to_numpy([3.0, 4.0]), [3.0, 4.0])

    # Mocked JAX & CuPy available paths
    fake_jax = types.ModuleType("jax")
    fake_jax_cfg = types.SimpleNamespace(update=lambda _k, _v: None)
    fake_jax.config = fake_jax_cfg  # type: ignore[attr-defined]
    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.float64 = np.float64  # type: ignore[attr-defined]
    fake_jnp.asarray = np.asarray  # type: ignore[attr-defined]
    fake_jnp.zeros = np.zeros  # type: ignore[attr-defined]
    fake_jnp.ones = np.ones  # type: ignore[attr-defined]
    fake_jnp.clip = np.clip  # type: ignore[attr-defined]
    fake_jnp.matmul = np.matmul  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)

    fake_cp = types.ModuleType("cupy")
    fake_cp.asarray = np.asarray  # type: ignore[attr-defined]
    fake_cp.zeros = np.zeros  # type: ignore[attr-defined]
    fake_cp.ones = np.ones  # type: ignore[attr-defined]
    fake_cp.clip = np.clip  # type: ignore[attr-defined]
    fake_cp.matmul = np.matmul  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cupy", fake_cp)
    monkeypatch.setattr("importlib.util.find_spec", lambda _name: object())

    assert np.allclose(jax_b.to_numpy(jax_b.asarray([1.0])), [1.0])
    assert np.allclose(jax_b.zeros((2,)), [0.0, 0.0])
    assert np.allclose(jax_b.ones((2,)), [1.0, 1.0])
    assert np.allclose(jax_b.clip([-1.0, 3.0], 0.0, 2.0), [0.0, 2.0])
    assert np.allclose(jax_b.matmul([[2.0]], [[3.0]]), [[6.0]])
    assert isinstance(resolve_backend("jax"), JaxBackend)

    assert np.allclose(cp_b.asarray([1.0]), [1.0])
    assert np.allclose(cp_b.zeros((2,)), [0.0, 0.0])
    assert np.allclose(cp_b.ones((2,)), [1.0, 1.0])
    assert np.allclose(cp_b.clip([-1.0, 3.0], 0.0, 2.0), [0.0, 2.0])
    assert np.allclose(cp_b.matmul([[2.0]], [[3.0]]), [[6.0]])
    assert isinstance(resolve_backend("cupy"), CuPyBackend)

    assert isinstance(resolve_backend(None), NumPyBackend)
    assert resolve_backend(np_b) is np_b
    with pytest.raises(SimulationConfigurationError, match="Unknown simulation backend"):
        resolve_backend("unknown_backend")


# ---------------------------------------------------------------------------
# simulation/executors.py
# ---------------------------------------------------------------------------


def test_simulation_executors_ray_dask_mp_and_resolve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _minimal_world()
    scenario = Scenario(horizon=2, samples=2, seed=42)
    seeds = np.random.SeedSequence(42).spawn(2)

    # Worker entrypoints
    r_mp = _mp_worker_entrypoint((world, scenario, 0, seeds[0]))
    r_ray = _ray_worker_entrypoint(world, scenario, 0, seeds[0])
    r_dask = _dask_worker_entrypoint(world, scenario, 0, seeds[0])
    assert r_mp.sample_id == r_ray.sample_id == r_dask.sample_id == 0

    # Mocked RayExecutor
    class _FakeRemoteTask:
        def __init__(self, fn: Any) -> None:
            self._fn = fn

        def options(self, **_kw: Any) -> _FakeRemoteTask:
            return self

        def remote(self, *args: Any) -> Any:
            return self._fn(*args)

    fake_ray = types.ModuleType("ray")
    fake_ray.is_initialized = lambda: False  # type: ignore[attr-defined]
    fake_ray.init = lambda **_kw: None  # type: ignore[attr-defined]
    fake_ray.put = lambda x: x  # type: ignore[attr-defined]
    fake_ray.remote = lambda fn: _FakeRemoteTask(fn)  # type: ignore[attr-defined]
    fake_ray.get = lambda futs: list(reversed(futs))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ray", fake_ray)

    ray_exec = RayExecutor(address="local", num_cpus=1, ray_remote_kwargs={"num_cpus": 1})
    ray_res = ray_exec.execute(world, scenario, seeds)
    assert [r.sample_id for r in ray_res] == [0, 1]

    # Mocked DaskExecutor
    class _FakeDaskClient:
        def submit(self, fn: Any, *args: Any) -> Any:
            return fn(*args)

        def gather(self, futs: list[Any]) -> list[Any]:
            return list(reversed(futs))

    fake_dask = types.ModuleType("dask")
    fake_dist = types.ModuleType("dask.distributed")
    fake_dist.default_client = lambda: _FakeDaskClient()  # type: ignore[attr-defined]
    fake_dask.distributed = fake_dist  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dask", fake_dask)
    monkeypatch.setitem(sys.modules, "dask.distributed", fake_dist)

    dask_res = DaskExecutor().execute(world, scenario, seeds)
    assert [r.sample_id for r in dask_res] == [0, 1]

    # resolve_executor branches
    assert isinstance(resolve_executor(None), SerialExecutor)
    assert isinstance(resolve_executor("serial"), SerialExecutor)
    assert isinstance(resolve_executor("multiprocessing"), MultiprocessingExecutor)
    assert isinstance(resolve_executor("ray"), RayExecutor)
    assert isinstance(resolve_executor("dask"), DaskExecutor)
    assert resolve_executor("batched").__class__.__name__ == "BatchedExecutor"
    assert resolve_executor("soa").__class__.__name__ == "BatchedExecutor"
    custom = SerialExecutor()
    assert resolve_executor(custom) is custom
    with pytest.raises(SimulationConfigurationError, match="Unknown executor"):
        resolve_executor("invalid_exec")


# ---------------------------------------------------------------------------
# simulation/trajectory.py
# ---------------------------------------------------------------------------


def test_simulation_result_metrics_forecast_extrapolation_and_html() -> None:
    st0 = _minimal_state(0)
    st1 = _minimal_state(1)
    scen = Scenario(scenario_id="s1", horizon=1, samples=3, seed=7)

    v_res = ConstraintResult(
        constraint_id="c1",
        satisfied=False,
        severity=ConstraintSeverity.HARD,
        message="breach",
    )
    tr = TransitionResult(next_state=st1)
    step_ok = StepRecord(
        step=1,
        timestamp=1.0,
        state_hash=st0.fingerprint,
        transition_result=tr,
        step_metrics={"cash": 100.0, "is_ood": 0.0},
    )
    step_ood = StepRecord(
        step=1,
        timestamp=1.0,
        state_hash=st0.fingerprint,
        transition_result=tr,
        constraint_violations=(v_res,),
        step_metrics={"cash": 80.0, "extrapolation_flag": 1.0},
    )

    t_completed = Trajectory(
        sample_id=0,
        seed=7,
        initial_state=st0,
        steps=[step_ok],
        status=TrajectoryStatus.COMPLETED,
    )
    t_invalid = Trajectory(
        sample_id=1,
        seed=8,
        initial_state=st0,
        steps=[step_ood],
        status=TrajectoryStatus.INVALID,
    )
    t_failed = Trajectory(
        sample_id=2,
        seed=9,
        initial_state=st0,
        steps=[],
        status=TrajectoryStatus.FAILED,
    )

    prov = Provenance(
        seed=7,
        initial_state_fingerprint=st0.fingerprint,
        scenario_fingerprint=scen.fingerprint,
        runtime_metadata={},
    )
    sim_res = SimulationResult(
        scenario=scen,
        trajectories=[t_completed, t_invalid, t_failed],
        provenance=prov,
    )

    assert sim_res.completed_count == 1
    assert sim_res.invalid_count == 1
    assert sim_res.failed_count == 1
    assert sim_res.violation_rate() == pytest.approx(1.0 / 3.0)
    assert sim_res.has_extrapolation is True

    dist_dict = sim_res.metric_distribution("cash")
    assert "p50" in dist_dict
    forecast = sim_res.get_forecast("cash", confidence_level=0.90)
    assert forecast.extrapolation_flag is True
    assert forecast.sample_count == 2
    assert "cash" in sim_res.uncertainty_by_metric

    html = sim_res._repr_html_()
    assert "Invalid:" in html and "Failed:" in html and "cash" in html

    # Empty trajectory edge cases + is_ood branch
    step_is_ood = StepRecord(
        step=1,
        timestamp=1.0,
        state_hash=st0.fingerprint,
        transition_result=tr,
        step_metrics={"cash": 90.0, "is_ood": 1.0},
    )
    t_is_ood = Trajectory(
        sample_id=0,
        seed=7,
        initial_state=st0,
        steps=[step_is_ood],
        status=TrajectoryStatus.COMPLETED,
    )
    ood_res = SimulationResult(scenario=scen, trajectories=[t_is_ood], provenance=prov)
    assert ood_res.has_extrapolation is True

    empty_res = SimulationResult(scenario=scen, trajectories=[], provenance=prov)
    assert empty_res.violation_rate() == 0.0
    assert empty_res.has_extrapolation is False
    assert empty_res.get_metric_distribution("cash").mean == 0.0
    assert empty_res.get_forecast("cash").sample_count == 1


# ---------------------------------------------------------------------------
# provenance/manifest.py
# ---------------------------------------------------------------------------


def test_run_manifest_creation_and_serialization(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _minimal_world()
    scen = Scenario(scenario_id="manifest_scn", horizon=3, samples=2, seed=11)

    m1 = create_run_manifest(
        world=world,
        scenario=scen,
        seeds=[11, 12],
        execution_duration_sec=0.42,
    )
    assert m1.scenario_id == "manifest_scn"
    assert "DeterministicDynamics" in m1.component_ids
    assert "ops_actor" in m1.component_ids
    assert "_DummyEventSource" in m1.component_ids
    assert m1.reproducibility_checklist["random_seeds_specified"] is True
    assert "reproducibility_checklist" in m1.to_dict()
    parsed = json.loads(m1.to_json())
    assert parsed["manifest_hash"] == m1.manifest_hash

    # Without world / scenario, with explicit resolved_config
    m2 = create_run_manifest(
        component_id="standalone",
        scenario_id="custom_scn",
        seed=99,
        resolved_config={"alpha": 0.5},
    )
    assert m2.scenario_id == "custom_scn"
    assert m2.initial_state_fingerprint == "state_0"

    # Git commit error fallback
    def _fail_run(*_a: Any, **_kw: Any) -> Any:
        raise OSError("git unavailable")

    monkeypatch.setattr("ewm_engine.provenance.manifest.subprocess.run", _fail_run)
    assert _resolve_git_commit() is None


# ---------------------------------------------------------------------------
# durability/replay.py
# ---------------------------------------------------------------------------


def test_durability_fold_events_replay_and_verify() -> None:
    from ewm_engine.durability.events import TransitionEvent
    from ewm_engine.durability.replay import (
        fold_events,
        replay_trajectory,
        verify_trajectory_replay,
    )

    st0 = _minimal_state(0)
    st1 = st0.update_resource("cash", delta=-10.0).model_copy(update={"step": 1, "timestamp": 1.0})
    st2 = st1.update_resource("cash", new_value=75.0).model_copy(
        update={"step": 2, "timestamp": 2.0}
    )

    ev1 = TransitionEvent(
        stream_id="stream_1",
        step=0,
        timestamp=1.0,
        seed=42,
        parent_fingerprint=st0.fingerprint,
        child_fingerprint=st1.fingerprint,
        applied_changes={"cash": -10.0},
        state_snapshot=st1,
        step_metrics={"cash": 90.0},
    )
    ev2_no_snap = TransitionEvent(
        stream_id="stream_1",
        step=1,
        timestamp=2.0,
        seed=42,
        parent_fingerprint=st1.fingerprint,
        child_fingerprint=st2.fingerprint,
        applied_changes={"cash": {"current": 75.0}},
        state_snapshot=None,
        step_metrics={"cash": 75.0},
    )

    folded = fold_events(st0, [ev1, ev2_no_snap], verify_fingerprints=True)
    assert folded.step == 2
    assert folded.resources["cash"].current == pytest.approx(75.0)

    # Divergent parent fingerprint must raise ValueError
    with pytest.raises(ValueError, match="Replay divergence"):
        fold_events(st1, [ev1], verify_fingerprints=True)

    # Corrupt child snapshot fingerprint must raise ValueError
    bad_child = ev1.model_copy(update={"child_fingerprint": "0" * 64})
    with pytest.raises(ValueError, match="corrupt"):
        fold_events(st0, [bad_child], verify_fingerprints=True)

    # Empty replay paths
    with pytest.raises(ValueError, match="Cannot replay empty"):
        replay_trajectory([])
    empty_traj = replay_trajectory([], initial_state=st0, sample_id=0, seed=42)
    assert empty_traj.final_state.fingerprint == st0.fingerprint

    # Missing initial_state or mismatched root
    with pytest.raises(ValueError, match="requires initial_state"):
        replay_trajectory([ev1], initial_state=None)
    with pytest.raises(ValueError, match="does not match"):
        replay_trajectory([ev1], initial_state=st1)

    # Full replay & verify_trajectory_replay
    traj = replay_trajectory([ev1], initial_state=st0, sample_id=0, seed=42)
    assert traj.is_finalized is True
    assert verify_trajectory_replay(traj, traj) is True
    assert verify_trajectory_replay(traj, empty_traj) is False


# ---------------------------------------------------------------------------
# core/ocel.py (CSV, O2O, E2O dict/sequence variants & error branches)
# ---------------------------------------------------------------------------


def test_ocel_csv_o2o_and_event_dict_variants(tmp_path: Any) -> None:
    import io

    from ewm_engine.core.ocel import (
        OcelObjectRelation,
        StateEncoder,
        StateEncodingError,
        _coerce_csv_scalar,
        _parse_csv_e2o_cell,
        _parse_csv_o2o_cell,
    )

    # Scalar coercions
    assert _coerce_csv_scalar("true") is True
    assert _coerce_csv_scalar("FALSE") is False
    assert _coerce_csv_scalar("42") == 42
    assert _coerce_csv_scalar("3.5") == pytest.approx(3.5)
    assert _coerce_csv_scalar("text") == "text"

    # CSV E2O & O2O parsing (JSON + delimited + error branches)
    assert _parse_csv_e2o_cell("") == []
    json_e2o = _parse_csv_e2o_cell(
        json.dumps([{"object_id": "o1", "object_type": "Order", "qualifier": "creates"}])
    )
    assert len(json_e2o) == 1 and json_e2o[0].object_id == "o1"
    delim_e2o = _parse_csv_e2o_cell("Order:o1:creates;Item:i1")
    assert len(delim_e2o) == 2
    with pytest.raises(StateEncodingError, match="Invalid CSV E2O"):
        _parse_csv_e2o_cell("badtoken")

    assert _parse_csv_o2o_cell("") == []
    json_o2o = _parse_csv_o2o_cell(
        json.dumps({"source_id": "o1", "target_id": "i1", "qualifier": "contains"})
    )
    assert len(json_o2o) == 1 and json_o2o[0].target_id == "i1"
    delim_o2o = _parse_csv_o2o_cell("o1->i1:contains;o1->i2")
    assert len(delim_o2o) == 2
    with pytest.raises(StateEncodingError, match="Invalid CSV O2O"):
        _parse_csv_o2o_cell("no_arrow")

    db_path = tmp_path / "ocel_variants.sqlite"
    with StateEncoder(db_path) as enc:
        enc.encode_object("o1", "Order", attributes={"priority": 1}, timestamp=1.0)
        enc.encode_object("i1", "Item", attributes={"sku": "A"}, timestamp=1.0)
        # Update existing object + encode O2O via object & standalone method
        enc.encode_object(
            "o1",
            "Order",
            attributes={"priority": 2},
            relationships=[OcelObjectRelation(source_id="o1", target_id="i1", qualifier="has")],
            timestamp=2.0,
        )
        enc.encode_o2o("o1", "i1", qualifier="linked")

        with pytest.raises(StateEncodingError, match="missing target_id"):
            enc.encode_object("o1", "Order", relationships=[{"source_id": "o1"}])
        with pytest.raises(StateEncodingError, match="non-empty"):
            enc.encode_o2o("", "i1")
        with pytest.raises(StateEncodingError, match="foreign key violation"):
            enc.encode_o2o("o1", "missing_target")

        # Event dict variants: Mapping[type -> list], Mapping[id -> dict], Mapping[id -> type], list[str]
        enc.encode_event(
            {
                "id": "e_map_list",
                "activity": "pack",
                "timestamp": 3.0,
                "objects": {"Order": ["o1"]},
                "o2o": [{"source_id": "o1", "target_id": "i1", "qualifier": "packs"}],
            }
        )
        enc.encode_event(
            {
                "event_id": "e_map_dict",
                "event_type": "ship",
                "time": 4.0,
                "objects": {
                    "o1": {"type": "Order", "qualifier": "ships", "attributes": {"dock": "D1"}},
                    "i1": "Item",
                },
            }
        )
        enc.encode_event(
            {
                "event_id": "e_list_str",
                "event_type": "deliver",
                "timestamp": 5.0,
                "objects": ["o1", {"object_id": "i1", "object_type": "Item"}],
            }
        )

        # Validation error branches in _parse_event_dict
        for bad_ev in (
            {"event_id": "", "event_type": "x", "timestamp": 1.0},
            {"event_id": "e1", "event_type": "", "timestamp": 1.0},
            {"event_id": "e1", "event_type": "x"},
            {
                "event_id": "e1",
                "event_type": "x",
                "timestamp": 1.0,
                "objects": [{"object_id": "z"}],
            },
            {"event_id": "e1", "event_type": "x", "timestamp": 1.0, "objects": ["unregistered"]},
        ):
            with pytest.raises(StateEncodingError):
                enc.encode_event(bad_ev)

        # CSV ingestion via raw string, file Path, and StringIO stream
        csv_text = (
            "event_id,event_type,timestamp,objects,o2o,amount\n"
            "e_csv_1,create,6.0,Order:o2:creates;Item:i2,o2->i2:contains,10.5\n"
        )
        assert enc.ingest_csv(csv_text) == 1
        csv_file = tmp_path / "events.csv"
        csv_file.write_text(
            "event_id,event_type,timestamp,objects,amount\n"
            "e_csv_2,close,7.0,Order:o2:closes,true\n",
            encoding="utf-8",
        )
        assert enc.ingest_csv(str(csv_file)) == 1
        assert (
            enc.ingest_csv(
                io.StringIO(
                    "event_id,event_type,timestamp,objects\ne_csv_3,archive,8.0,Order:o2:archives\n"
                )
            )
            == 1
        )


def test_world_and_spec_edge_branches(tmp_path: Any) -> None:
    from ewm_engine.core.observation import ObservationSpec
    from ewm_engine.core.spec import WorldSpec

    world = _minimal_world()
    ctx = ContextSnapshot(context_id="c1", version="2.0.0")
    w_ctx = world.with_runtime_context(ctx)
    assert w_ctx.runtime_context is not None
    assert w_ctx.runtime_context.version == "2.0.0"

    obs = ObservationSpec()
    w_obs = world.with_observation_spec(obs)
    assert w_obs.observation_spec is not None

    base_scn = Scenario(scenario_id="base_s", horizon=2, samples=1, seed=5)
    act = Action(id="a1", type="noop")
    iv = Intervention(id="iv_s", description="cap")
    res = world.simulate(
        scenario=base_scn,
        intervention=iv,
        actions=act,
        name="Named Run",
    )
    assert res.completed_count == 1
    assert res.scenario.name == "Named Run"
    assert res.scenario.intervention is not None

    # WorldSpec non-dict rejection
    with pytest.raises(SimulationConfigurationError, match="dictionary"):
        WorldSpec.from_json("[1, 2, 3]")
    yaml_file = tmp_path / "bad.yaml"
    yaml_file.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(SimulationConfigurationError, match="top-level dictionary"):
        WorldSpec.from_yaml(yaml_file)


def test_ewm_evaluator_fast_unit_coverage(tmp_path: Any) -> None:
    from ewm_engine.evaluation.evaluator import (
        BenchmarkTimeoutError,
        EnvironmentSpec,
        EWM_Evaluator,
    )

    env_spec = EnvironmentSpec(horizon_steps=5, parameters={"mode": "unit_fast"})
    evaluator = EWM_Evaluator(env_spec=env_spec, timeout_seconds=30.0)
    report = evaluator.evaluate(n_seeds=5, master_seed=42)
    assert report.n_seeds == 5
    assert report.significance_claim_permitted is False
    assert report.agent_summaries["EWMPolicyAgent"].constraint_violation_rate.mean == 0.0

    # Export JSON and CSV artifacts cleanly
    json_out, csv_out = evaluator.save_artifacts(report, output_dir=tmp_path, prefix="unit_eval")
    assert json_out.exists() and csv_out.exists()

    # Immediate timeout safeguard
    tight_eval = EWM_Evaluator(env_spec=env_spec, timeout_seconds=1e-9)
    with pytest.raises(BenchmarkTimeoutError):
        tight_eval.evaluate(n_seeds=2, master_seed=42)
