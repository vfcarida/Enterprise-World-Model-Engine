"""Minimal zero-dependency Open-Core security & multi-tenancy seams (ADR-056).

Defines vendor-neutral Protocols and minimal reference implementations for
authentication, RBAC authorization, security audit logging, and tenant-isolated
bounded LRU state storage across REST (`service/fastapi_app.py`) and MCP
(`mcp/server.py`) boundaries.
"""

from __future__ import annotations

import hmac
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Generic, Literal, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class AuthenticationError(PermissionError):
    """Raised when incoming credentials are missing, malformed, or invalid."""


class AuthorizationError(PermissionError):
    """Raised when an authenticated principal lacks permission for an action or tenant resource."""


class Principal(BaseModel):
    """Authenticated caller identity with explicit tenant scope and roles."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    subject: str = Field(min_length=1, description="Unique principal identifier (sub).")
    tenant_id: str = Field(
        default="default",
        min_length=1,
        description="Tenant isolation boundary identifier.",
    )
    roles: tuple[str, ...] = Field(
        default_factory=tuple,
        description="Assigned RBAC role names.",
    )
    scopes: tuple[str, ...] = Field(
        default_factory=tuple,
        description="Assigned OAuth/API capability scopes.",
    )


class SecurityAuditEvent(BaseModel):
    """Structured, secret-free security audit record for REST and MCP access decisions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(),
        description="ISO-8601 UTC timestamp of the access decision.",
    )
    subject: str = Field(description="Authenticated subject or 'anonymous'.")
    tenant_id: str = Field(default="default", description="Target tenant identifier.")
    action: str = Field(description="Requested capability or HTTP/MCP action name.")
    resource: str = Field(description="Target endpoint, tool, or resource URI.")
    decision: Literal["allow", "deny"] = Field(description="Access control outcome.")
    reason: str = Field(default="", description="Machine-readable decision rationale.")


@runtime_checkable
class AuthProvider(Protocol):
    """Vendor-neutral authentication seam for REST and MCP boundaries."""

    def authenticate(self, credentials: Mapping[str, str]) -> Principal:
        """Validate credentials and return a typed Principal, or raise AuthenticationError."""
        ...


@runtime_checkable
class RBACAuthorizer(Protocol):
    """Vendor-neutral role/scope authorization seam."""

    def authorize(self, principal: Principal, action: str, resource: str) -> bool:
        """Return True iff principal is permitted to execute action on resource."""
        ...


@runtime_checkable
class AuditSink(Protocol):
    """Vendor-neutral security audit sink seam."""

    def record(self, event: SecurityAuditEvent) -> None:
        """Persist or forward an immutable SecurityAuditEvent."""
        ...


class BoundedStateStore(Generic[T]):
    """Deterministic LRU state store with strict `(tenant_id, key)` isolation (mitigates ASI06)."""

    def __init__(self, max_entries: int = 1000) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}.")
        self._max_entries = int(max_entries)
        self._store: OrderedDict[tuple[str, str], T] = OrderedDict()

    @property
    def max_entries(self) -> int:
        """Maximum entries retained before oldest-first LRU eviction."""
        return self._max_entries

    def set(self, key: str, value: T, *, tenant_id: str = "default") -> None:
        """Insert or update a tenant-scoped entry, evicting the oldest entry if over capacity."""
        composite = (tenant_id, key)
        if composite in self._store:
            self._store.move_to_end(composite)
            self._store[composite] = value
            return
        self._store[composite] = value
        while len(self._store) > self._max_entries:
            self._store.popitem(last=False)

    def get(
        self,
        key: str,
        default: T | None = None,
        *,
        tenant_id: str = "default",
    ) -> T | None:
        """Retrieve a tenant-scoped entry and refresh its LRU recency."""
        composite = (tenant_id, key)
        if composite not in self._store:
            return default
        self._store.move_to_end(composite)
        return self._store[composite]

    def contains(self, key: str, *, tenant_id: str = "default") -> bool:
        """Return True iff `(tenant_id, key)` exists in the store."""
        return (tenant_id, key) in self._store

    def tenant_owner(self, key: str) -> str | None:
        """Return the owning tenant_id for a stored key if present in any tenant namespace."""
        for t_id, k in self._store:
            if k == key:
                return t_id
        return None

    def keys(self, *, tenant_id: str | None = None) -> tuple[str, ...]:
        """List stored keys, optionally filtered to a single tenant."""
        if tenant_id is None:
            return tuple(k for _t, k in self._store)
        return tuple(k for t, k in self._store if t == tenant_id)

    def __len__(self) -> int:
        return len(self._store)


class AllowAllLocalAuthProvider:
    """Reference local-development auth provider returning a single local admin principal."""

    def __init__(
        self,
        subject: str = "local-dev",
        tenant_id: str = "default",
        roles: tuple[str, ...] = ("admin",),
    ) -> None:
        self._principal = Principal(
            subject=subject,
            tenant_id=tenant_id,
            roles=roles,
            scopes=("*",),
        )

    def authenticate(self, credentials: Mapping[str, str]) -> Principal:
        _ = credentials
        return self._principal


class StaticBearerTokenAuthProvider:
    """Reference constant-time bearer token auth provider (never echoes raw tokens)."""

    def __init__(self, token_principals: Mapping[str, Principal]) -> None:
        if not token_principals:
            raise ValueError("StaticBearerTokenAuthProvider requires at least one token mapping.")
        self._tokens: tuple[tuple[str, Principal], ...] = tuple(
            (str(tok), principal) for tok, principal in token_principals.items()
        )

    def __repr__(self) -> str:
        return f"StaticBearerTokenAuthProvider(principals={len(self._tokens)})"

    def authenticate(self, credentials: Mapping[str, str]) -> Principal:
        """Extract `Authorization: Bearer <token>` or `X-API-Key` and verify in constant time."""
        lowered = {k.lower(): v for k, v in credentials.items()}
        raw_token = ""
        auth_header = lowered.get("authorization", "").strip()
        if auth_header.lower().startswith("bearer "):
            raw_token = auth_header[7:].strip()
        elif "x-api-key" in lowered:
            raw_token = lowered["x-api-key"].strip()

        if not raw_token:
            raise AuthenticationError("Missing bearer credentials.")

        matched: Principal | None = None
        for expected_token, principal in self._tokens:
            if hmac.compare_digest(raw_token.encode("utf-8"), expected_token.encode("utf-8")):
                matched = principal
        if matched is None:
            raise AuthenticationError("Invalid bearer credentials.")
        return matched


DEFAULT_ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    "admin": frozenset({"*"}),
    "operator": frozenset(
        {
            "simulate",
            "counterfactual",
            "decide",
            "check_constraints",
            "check_abstention",
            "explain",
            "verify_explanation",
            "read",
        }
    ),
    "auditor": frozenset({"read", "explain", "verify_explanation", "check_abstention"}),
    "viewer": frozenset({"read"}),
}


class RoleBasedAuthorizer:
    """Reference fail-closed RBAC authorizer mapping roles to permitted action names."""

    def __init__(
        self,
        role_permissions: Mapping[str, Sequence[str] | set[str] | frozenset[str]] | None = None,
    ) -> None:
        source = role_permissions if role_permissions is not None else DEFAULT_ROLE_PERMISSIONS
        self._permissions: dict[str, frozenset[str]] = {
            role: frozenset(actions) for role, actions in source.items()
        }

    def authorize(self, principal: Principal, action: str, resource: str) -> bool:
        """Return True iff any role assigned to principal grants `action` or `*`."""
        _ = resource
        for role in principal.roles:
            allowed = self._permissions.get(role)
            if allowed is not None and ("*" in allowed or action in allowed):
                return True
        return False


class InMemoryAuditSink:
    """Reference bounded in-memory audit sink for testing and local verification."""

    def __init__(self, max_events: int = 10_000) -> None:
        if max_events < 1:
            raise ValueError(f"max_events must be >= 1, got {max_events}.")
        self._events: deque[SecurityAuditEvent] = deque(maxlen=max_events)

    def record(self, event: SecurityAuditEvent) -> None:
        self._events.append(event)

    @property
    def events(self) -> tuple[SecurityAuditEvent, ...]:
        """Immutable snapshot of recorded security audit events."""
        return tuple(self._events)


__all__ = [
    "DEFAULT_ROLE_PERMISSIONS",
    "AllowAllLocalAuthProvider",
    "AuditSink",
    "AuthProvider",
    "AuthenticationError",
    "AuthorizationError",
    "BoundedStateStore",
    "InMemoryAuditSink",
    "Principal",
    "RBACAuthorizer",
    "RoleBasedAuthorizer",
    "SecurityAuditEvent",
    "StaticBearerTokenAuthProvider",
]
