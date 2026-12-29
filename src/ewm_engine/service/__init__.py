"""Simulation-as-a-service and orchestration module (T8).

Provides JobRunner protocol, concurrent LocalJobRunner, FastAPI REST service,
Open-Core security/multi-tenancy seams (ADR-056), and Prefect/Dagster
orchestration cache adapters.
"""

from __future__ import annotations

from ewm_engine.service.enterprise_adapters import (
    OIDCJWKSAuthProvider,
    OriginGuard,
    RateLimitExceededError,
    StructuredJsonAuditSink,
    TokenBucketRateLimiter,
    create_hs256_jwt,
)
from ewm_engine.service.fastapi_app import (
    BuiltInSimulationApp,
    SimulateRequest,
    create_simulation_app,
    is_fastapi_available,
)
from ewm_engine.service.orchestration import (
    DagsterAssetAdapter,
    PrefectTaskAdapter,
    is_dagster_available,
    is_prefect_available,
)
from ewm_engine.service.runner import (
    JobRecord,
    JobRunner,
    JobStatus,
    LocalJobRunner,
)
from ewm_engine.service.security import (
    DEFAULT_ROLE_PERMISSIONS,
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

__all__ = [
    "DEFAULT_ROLE_PERMISSIONS",
    "AllowAllLocalAuthProvider",
    "AuditSink",
    "AuthProvider",
    "AuthenticationError",
    "AuthorizationError",
    "BoundedStateStore",
    "BuiltInSimulationApp",
    "DagsterAssetAdapter",
    "InMemoryAuditSink",
    "JobRecord",
    "JobRunner",
    "JobStatus",
    "LocalJobRunner",
    "OIDCJWKSAuthProvider",
    "OriginGuard",
    "PrefectTaskAdapter",
    "Principal",
    "RBACAuthorizer",
    "RateLimitExceededError",
    "RoleBasedAuthorizer",
    "SecurityAuditEvent",
    "SimulateRequest",
    "StaticBearerTokenAuthProvider",
    "StructuredJsonAuditSink",
    "TokenBucketRateLimiter",
    "create_hs256_jwt",
    "create_simulation_app",
    "is_dagster_available",
    "is_fastapi_available",
    "is_prefect_available",
]
