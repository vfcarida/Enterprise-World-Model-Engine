"""FastAPI simulation REST service (SERVE extra).

Provides idempotent, fingerprint-cached HTTP endpoints delegating execution
to JobRunner (never using FastAPI BackgroundTasks for compute), with optional
Open-Core authentication, RBAC authorization, tenant isolation, and security
audit seams (ADR-056).
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, Field

from ewm_engine.core.world import World
from ewm_engine.durability.protocol import ResultStore
from ewm_engine.exceptions import SimulationConfigurationError
from ewm_engine.service.enterprise_adapters import (
    OriginGuard,
    RateLimitExceededError,
    TokenBucketRateLimiter,
)
from ewm_engine.service.runner import JobRunner
from ewm_engine.service.security import (
    AuditSink,
    AuthenticationError,
    AuthorizationError,
    AuthProvider,
    BoundedStateStore,
    Principal,
    RBACAuthorizer,
    SecurityAuditEvent,
)
from ewm_engine.simulation.scenario import Scenario
from ewm_engine.simulation.trajectory import SimulationResult


def _resolve_engine_version() -> str:
    """Resolve current engine version dynamically from ewm_engine.__version__."""
    from ewm_engine import __version__

    return str(__version__)


def is_fastapi_available() -> bool:
    """Check if FastAPI is installed."""
    return importlib.util.find_spec("fastapi") is not None


class SimulateRequest(BaseModel):
    """Payload for submitting a simulation rollout."""

    scenario: Scenario = Field(description="Simulation scenario definition.")


class _AppResponse:
    """Lightweight HTTP response wrapper for zero-dependency service testing."""

    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


class BuiltInSimulationApp:
    """Zero-dependency simulation service dispatcher when FastAPI is not installed."""

    def __init__(
        self,
        runner: JobRunner,
        world: World,
        result_store: ResultStore | None = None,
        *,
        auth_provider: AuthProvider | None = None,
        authorizer: RBACAuthorizer | None = None,
        audit_sink: AuditSink | None = None,
        origin_guard: OriginGuard | None = None,
        rate_limiter: TokenBucketRateLimiter | None = None,
        max_store_entries: int = 1000,
    ) -> None:
        self.runner = runner
        self.world = world
        self.result_store = result_store
        self.auth_provider = auth_provider
        self.authorizer = authorizer
        self.audit_sink = audit_sink
        self.origin_guard = origin_guard
        self.rate_limiter = rate_limiter
        self._job_tenants: BoundedStateStore[str] = BoundedStateStore(max_entries=max_store_entries)
        self._result_tenants: BoundedStateStore[str] = BoundedStateStore(
            max_entries=max_store_entries
        )

    def _emit_audit(
        self,
        *,
        subject: str,
        tenant_id: str,
        action: str,
        resource: str,
        decision: Literal["allow", "deny"],
        reason: str = "",
    ) -> None:
        if self.audit_sink is not None:
            self.audit_sink.record(
                SecurityAuditEvent(
                    subject=subject,
                    tenant_id=tenant_id,
                    action=action,
                    resource=resource,
                    decision=decision,
                    reason=reason,
                )
            )

    def _enforce_access(
        self,
        *,
        action: str,
        resource: str,
        headers: Mapping[str, str] | None,
    ) -> tuple[Principal | None, _AppResponse | None]:
        """Authenticate and authorize an incoming request; fail closed when seams are configured."""
        if self.origin_guard is not None:
            try:
                self.origin_guard.validate(headers)
            except AuthorizationError as exc:
                self._emit_audit(
                    subject="anonymous",
                    tenant_id="default",
                    action=action,
                    resource=resource,
                    decision="deny",
                    reason="origin_rejected",
                )
                return None, _AppResponse(403, {"detail": str(exc)})

        principal: Principal | None = None
        if self.auth_provider is not None:
            try:
                principal = self.auth_provider.authenticate(headers or {})
            except AuthenticationError as exc:
                self._emit_audit(
                    subject="anonymous",
                    tenant_id="default",
                    action=action,
                    resource=resource,
                    decision="deny",
                    reason="authentication_failed",
                )
                return None, _AppResponse(401, {"detail": str(exc)})

        if self.rate_limiter is not None:
            rate_key = (
                f"{principal.tenant_id}:{principal.subject}"
                if principal is not None
                else "anonymous"
            )
            try:
                self.rate_limiter.enforce(rate_key)
            except RateLimitExceededError as exc:
                self._emit_audit(
                    subject=principal.subject if principal is not None else "anonymous",
                    tenant_id=principal.tenant_id if principal is not None else "default",
                    action=action,
                    resource=resource,
                    decision="deny",
                    reason="rate_limit_exceeded",
                )
                return principal, _AppResponse(
                    429,
                    {"detail": str(exc), "retry_after_seconds": exc.retry_after_seconds},
                )

        if self.authorizer is not None:
            if principal is None:
                self._emit_audit(
                    subject="anonymous",
                    tenant_id="default",
                    action=action,
                    resource=resource,
                    decision="deny",
                    reason="missing_principal_for_authorizer",
                )
                return None, _AppResponse(401, {"detail": "Authentication required."})
            if not self.authorizer.authorize(principal, action, resource):
                self._emit_audit(
                    subject=principal.subject,
                    tenant_id=principal.tenant_id,
                    action=action,
                    resource=resource,
                    decision="deny",
                    reason="rbac_denied",
                )
                return principal, _AppResponse(
                    403,
                    {
                        "detail": f"Principal '{principal.subject}' is not authorized for '{action}'."
                    },
                )

        if principal is not None:
            self._emit_audit(
                subject=principal.subject,
                tenant_id=principal.tenant_id,
                action=action,
                resource=resource,
                decision="allow",
                reason="authorized",
            )
        return principal, None

    def _check_tenant_ownership(
        self,
        *,
        store: BoundedStateStore[str],
        key: str,
        principal: Principal | None,
        action: str,
        resource: str,
    ) -> _AppResponse | None:
        if principal is None or self.auth_provider is None:
            return None
        owner = store.tenant_owner(key)
        if owner is not None and owner != principal.tenant_id:
            self._emit_audit(
                subject=principal.subject,
                tenant_id=principal.tenant_id,
                action=action,
                resource=resource,
                decision="deny",
                reason="cross_tenant_access_denied",
            )
            return _AppResponse(403, {"detail": "Cross-tenant resource access denied."})
        return None

    def _dump_result(self, r: SimulationResult) -> dict[str, Any]:
        return {
            "fingerprint": r.fingerprint,
            "scenario_id": r.scenario.scenario_id,
            "horizon": r.scenario.horizon,
            "sample_count": len(r.trajectories),
            "provenance": r.provenance.model_dump(),
            "metrics": r.run_metrics.model_dump(),
        }

    def get(self, path: str, headers: Mapping[str, str] | None = None) -> _AppResponse:
        if path == "/health":
            return _AppResponse(
                200,
                {"status": "healthy", "engine": "ewm-engine", "version": _resolve_engine_version()},
            )
        if path == "/ready":
            return _AppResponse(
                200,
                {"status": "ready", "engine": "ewm-engine", "version": _resolve_engine_version()},
            )
        if path.startswith("/jobs/"):
            principal, err = self._enforce_access(action="read", resource=path, headers=headers)
            if err is not None:
                return err
            job_id = path[len("/jobs/") :]
            tenant_err = self._check_tenant_ownership(
                store=self._job_tenants,
                key=job_id,
                principal=principal,
                action="read",
                resource=path,
            )
            if tenant_err is not None:
                return tenant_err
            try:
                rec = self.runner.get_job(job_id)
                return _AppResponse(200, rec.model_dump())
            except KeyError:
                return _AppResponse(404, {"detail": f"Job '{job_id}' not found."})
        if path.startswith("/results/"):
            principal, err = self._enforce_access(action="read", resource=path, headers=headers)
            if err is not None:
                return err
            fp = path[len("/results/") :]
            tenant_err = self._check_tenant_ownership(
                store=self._result_tenants,
                key=fp,
                principal=principal,
                action="read",
                resource=path,
            )
            if tenant_err is not None:
                return tenant_err
            res = self.runner.get_result(fp)
            if res is not None:
                return _AppResponse(200, self._dump_result(res))
            if self.result_store is not None:
                stored = self.result_store.get(fp)
                if stored is not None:
                    return _AppResponse(200, self._dump_result(stored))
            return _AppResponse(
                404, {"detail": f"Simulation result for fingerprint '{fp}' not found."}
            )
        return _AppResponse(404, {"detail": f"Route '{path}' not found."})

    def post(
        self,
        path: str,
        json: dict[str, Any],
        headers: Mapping[str, str] | None = None,
    ) -> _AppResponse:
        if path == "/simulate":
            principal, err = self._enforce_access(action="simulate", resource=path, headers=headers)
            if err is not None:
                return err
            try:
                req = SimulateRequest.model_validate(json)
                job_id = self.runner.submit_job(self.world, req.scenario)
                rec = self.runner.get_job(job_id)
                tenant_id = principal.tenant_id if principal is not None else "default"
                self._job_tenants.set(job_id, job_id, tenant_id=tenant_id)
                self._result_tenants.set(rec.fingerprint, rec.fingerprint, tenant_id=tenant_id)
                return _AppResponse(
                    200,
                    {
                        "job_id": rec.job_id,
                        "fingerprint": rec.fingerprint,
                        "status": rec.status.value,
                        "scenario_id": rec.scenario_id,
                    },
                )
            except Exception as exc:
                return _AppResponse(400, {"detail": str(exc)})
        return _AppResponse(404, {"detail": f"Route '{path}' not found."})


def create_simulation_app(
    runner: JobRunner,
    world: World,
    result_store: ResultStore | None = None,
    require_extra: bool = False,
    *,
    auth_provider: AuthProvider | None = None,
    authorizer: RBACAuthorizer | None = None,
    audit_sink: AuditSink | None = None,
    origin_guard: OriginGuard | None = None,
    rate_limiter: TokenBucketRateLimiter | None = None,
    max_store_entries: int = 1000,
) -> Any:
    """Factory creating a FastAPI application (or zero-dependency dispatcher) backed by JobRunner."""
    if require_extra and not is_fastapi_available():
        raise SimulationConfigurationError(
            "FastAPI is required for create_simulation_app. Install via `pip install ewm-engine[serve]`."
        )

    dispatcher = BuiltInSimulationApp(
        runner=runner,
        world=world,
        result_store=result_store,
        auth_provider=auth_provider,
        authorizer=authorizer,
        audit_sink=audit_sink,
        origin_guard=origin_guard,
        rate_limiter=rate_limiter,
        max_store_entries=max_store_entries,
    )

    if not is_fastapi_available():
        return dispatcher

    fastapi_mod = importlib.import_module("fastapi")
    FastAPI = fastapi_mod.FastAPI
    HTTPException = fastapi_mod.HTTPException
    Request = fastapi_mod.Request

    app = FastAPI(
        title="Enterprise World Model Engine - Simulation API",
        version=_resolve_engine_version(),
        description="Idempotent, fingerprint-cached simulation service.",
    )

    def _raise_on_error(resp: _AppResponse) -> dict[str, Any]:
        if resp.status_code >= 400:
            raise HTTPException(
                status_code=resp.status_code,
                detail=resp.json().get("detail", "Request failed."),
            )
        return resp.json()

    @app.get("/health")  # type: ignore[untyped-decorator]
    def health_check() -> dict[str, Any]:
        return dispatcher.get("/health").json()

    @app.get("/ready")  # type: ignore[untyped-decorator]
    def readiness_check() -> dict[str, Any]:
        return dispatcher.get("/ready").json()

    @app.post("/simulate")  # type: ignore[untyped-decorator]
    def submit_simulation(req: SimulateRequest, request: Any = Request) -> dict[str, Any]:
        """Submit scenario to JobRunner and return tracking job_id and predicted fingerprint."""
        hdrs = dict(request.headers) if hasattr(request, "headers") else None
        resp = dispatcher.post("/simulate", json=req.model_dump(), headers=hdrs)
        return _raise_on_error(resp)

    @app.get("/jobs/{job_id}")  # type: ignore[untyped-decorator]
    def get_job_status(job_id: str, request: Any = Request) -> dict[str, Any]:
        """Retrieve execution status and metadata for a job."""
        hdrs = dict(request.headers) if hasattr(request, "headers") else None
        return _raise_on_error(dispatcher.get(f"/jobs/{job_id}", headers=hdrs))

    @app.get("/results/{fingerprint}")  # type: ignore[untyped-decorator]
    def get_simulation_result(fingerprint: str, request: Any = Request) -> dict[str, Any]:
        """Retrieve completed simulation result by canonical SHA-256 fingerprint."""
        hdrs = dict(request.headers) if hasattr(request, "headers") else None
        return _raise_on_error(dispatcher.get(f"/results/{fingerprint}", headers=hdrs))

    return app
