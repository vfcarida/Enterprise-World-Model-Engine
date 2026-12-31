"""Production-ready enterprise adapters implementing ADR-056 Open-Core security seams.

Provides:
- `OIDCJWKSAuthProvider`: RFC 7519 JWT / JWKS authentication with key-rotation cache,
  strict `alg` allow-list (`alg=none` rejected), `iss`/`aud`/`exp`/`nbf` validation,
  native HS256 (`kty=oct`), and optional RS256 (`cryptography` or custom verifier).
- `StructuredJsonAuditSink`: SIEM-ready NDJSON audit sink emitting `SecurityAuditEvent`
  records to a stream, file path, or callback without raw secret leakage.
- `OriginGuard`: Fail-closed HTTP `Origin` validator for remote REST and MCP HTTP/SSE
  endpoints (mitigates DNS rebinding and cross-origin hijacking).
- `TokenBucketRateLimiter`: Thread-safe, bounded per-tenant/subject rate limiter with
  injectable monotonic clock for deterministic verification.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from ewm_engine.service.security import (
    AuthenticationError,
    AuthorizationError,
    Principal,
    SecurityAuditEvent,
)


class RateLimitExceededError(AuthorizationError):
    """Raised when a tenant or principal exceeds its configured request rate budget."""

    def __init__(self, message: str, *, retry_after_seconds: float = 0.0) -> None:
        super().__init__(message)
        self.retry_after_seconds = max(0.0, float(retry_after_seconds))


def _b64url_decode(segment: str) -> bytes:
    """Decode an unpadded base64url segment strictly."""
    pad = "=" * ((4 - len(segment) % 4) % 4)
    try:
        return base64.urlsafe_b64decode((segment + pad).encode("ascii"))
    except Exception as exc:
        raise AuthenticationError("Malformed JWT base64url encoding.") from exc


def _b64url_encode(raw: bytes) -> str:
    """Encode bytes as unpadded base64url ASCII string."""
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def create_hs256_jwt(
    payload: Mapping[str, Any],
    secret: bytes | str,
    *,
    kid: str | None = None,
) -> str:
    """Create a standards-compliant HS256 JWT (helper for testing and local token minting)."""
    header: dict[str, Any] = {"alg": "HS256", "typ": "JWT"}
    if kid is not None:
        header["kid"] = kid
    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":"), sort_keys=True).encode())
    payload_b64 = _b64url_encode(
        json.dumps(dict(payload), separators=(",", ":"), sort_keys=True).encode()
    )
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    key_bytes = secret.encode("utf-8") if isinstance(secret, str) else secret
    sig = hmac.new(key_bytes, signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"


def _verify_rs256_jwk(jwk: Mapping[str, Any], signing_input: bytes, signature: bytes) -> bool:
    """Verify an RS256 signature against an RSA JWK using optional `cryptography`."""
    try:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import padding, rsa
    except ImportError as exc:
        raise AuthenticationError(
            "RS256 JWT verification requires the optional 'cryptography' package."
        ) from exc

    n_b64 = jwk.get("n")
    e_b64 = jwk.get("e")
    if not isinstance(n_b64, str) or not isinstance(e_b64, str):
        raise AuthenticationError("RSA JWK missing 'n' or 'e' modulus/exponent parameters.")

    n_int = int.from_bytes(_b64url_decode(n_b64), "big")
    e_int = int.from_bytes(_b64url_decode(e_b64), "big")
    pub_key = rsa.RSAPublicNumbers(e_int, n_int).public_key()
    try:
        pub_key.verify(signature, signing_input, padding.PKCS1v15(), hashes.SHA256())
        return True
    except Exception:
        return False


class OIDCJWKSAuthProvider:
    """OIDC / OAuth 2.1 JWT + JWKS authentication provider implementing `AuthProvider`.

    Validates signature, `alg` allow-list (always rejecting `none`), `iss`, `aud`,
    `exp`, `nbf`, and `sub`, and maps tenant/roles/scopes claims into a `Principal`.
    Supports automatic single-shot JWKS cache refresh on unknown `kid` for seamless
    key rotation.
    """

    def __init__(
        self,
        *,
        issuer: str,
        audience: str,
        jwks: Mapping[str, Any] | None = None,
        jwks_fetcher: Callable[[], Mapping[str, Any]] | None = None,
        allowed_algorithms: Sequence[str] = ("HS256", "RS256"),
        clock_skew_seconds: float = 30.0,
        jwks_cache_ttl_seconds: float = 300.0,
        tenant_claim: str = "tenant_id",
        roles_claim: str = "roles",
        scopes_claim: str = "scope",
        default_tenant: str = "default",
        clock: Callable[[], float] = time.time,
        signature_verifier: Callable[[str, Mapping[str, Any], bytes, bytes], bool] | None = None,
    ) -> None:
        if jwks is None and jwks_fetcher is None:
            raise ValueError("OIDCJWKSAuthProvider requires either `jwks` or `jwks_fetcher`.")
        alg_set = frozenset(str(a) for a in allowed_algorithms)
        if "none" in {a.lower() for a in alg_set} or not alg_set:
            raise ValueError("allowed_algorithms must be non-empty and must never include 'none'.")

        self._issuer = issuer
        self._audience = audience
        self._jwks_fetcher = jwks_fetcher
        self._allowed_algorithms = alg_set
        self._clock_skew = max(0.0, float(clock_skew_seconds))
        self._cache_ttl = max(0.0, float(jwks_cache_ttl_seconds))
        self._tenant_claim = tenant_claim
        self._roles_claim = roles_claim
        self._scopes_claim = scopes_claim
        self._default_tenant = default_tenant
        self._clock = clock
        self._signature_verifier = signature_verifier

        self._lock = threading.Lock()
        self._cached_keys: list[Mapping[str, Any]] = []
        self._cache_loaded_at: float = -1.0
        if jwks is not None:
            self._cached_keys = list(jwks.get("keys", []))
            self._cache_loaded_at = self._clock()

    def __repr__(self) -> str:
        return f"OIDCJWKSAuthProvider(issuer={self._issuer!r}, audience={self._audience!r})"

    def _get_keys(self, *, force_refresh: bool = False) -> list[Mapping[str, Any]]:
        with self._lock:
            now = self._clock()
            stale = self._cache_loaded_at < 0 or (now - self._cache_loaded_at) >= self._cache_ttl
            if self._jwks_fetcher is not None and (force_refresh or stale or not self._cached_keys):
                doc = self._jwks_fetcher()
                raw_keys = doc.get("keys", [])
                if not isinstance(raw_keys, list):
                    raise AuthenticationError("JWKS payload missing 'keys' list.")
                self._cached_keys = list(raw_keys)
                self._cache_loaded_at = now
            return list(self._cached_keys)

    def _find_jwk(self, kid: str | None) -> Mapping[str, Any]:
        keys = self._get_keys(force_refresh=False)
        match = self._match_key(keys, kid)
        if match is None and self._jwks_fetcher is not None:
            keys = self._get_keys(force_refresh=True)
            match = self._match_key(keys, kid)
        if match is None:
            raise AuthenticationError("No matching signing key found in JWKS.")
        return match

    @staticmethod
    def _match_key(keys: Sequence[Mapping[str, Any]], kid: str | None) -> Mapping[str, Any] | None:
        if kid is not None:
            for key in keys:
                if key.get("kid") == kid:
                    return key
            return None
        return keys[0] if len(keys) == 1 else None

    def _verify_signature(
        self,
        alg: str,
        jwk: Mapping[str, Any],
        signing_input: bytes,
        signature: bytes,
    ) -> bool:
        if self._signature_verifier is not None:
            return bool(self._signature_verifier(alg, jwk, signing_input, signature))
        if alg == "HS256":
            if jwk.get("kty") != "oct" or not isinstance(jwk.get("k"), str):
                raise AuthenticationError("HS256 requires a symmetric 'oct' JWK with 'k'.")
            secret = _b64url_decode(jwk["k"])
            expected = hmac.new(secret, signing_input, hashlib.sha256).digest()
            return hmac.compare_digest(expected, signature)
        if alg == "RS256":
            if jwk.get("kty") != "RSA":
                raise AuthenticationError("RS256 requires an 'RSA' JWK.")
            return _verify_rs256_jwk(jwk, signing_input, signature)
        raise AuthenticationError(f"Unsupported JWT algorithm: {alg!r}.")

    def authenticate(self, credentials: Mapping[str, str]) -> Principal:
        """Verify a JWT from `Authorization: Bearer <token>` and return a validated `Principal`."""
        lowered = {k.lower(): v for k, v in credentials.items()}
        auth_header = lowered.get("authorization", "").strip()
        if not auth_header.lower().startswith("bearer "):
            raise AuthenticationError("Missing Bearer JWT in Authorization header.")
        token = auth_header[7:].strip()
        parts = token.split(".")
        if len(parts) != 3 or not all(parts):
            raise AuthenticationError("Malformed JWT structure.")

        header_b64, payload_b64, sig_b64 = parts
        try:
            header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
            claims = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        except AuthenticationError:
            raise
        except Exception as exc:
            raise AuthenticationError("Invalid JWT JSON header or payload.") from exc

        if not isinstance(header, dict) or not isinstance(claims, dict):
            raise AuthenticationError("JWT header and payload must be JSON objects.")

        alg = str(header.get("alg", ""))
        if alg not in self._allowed_algorithms:
            raise AuthenticationError("Disallowed or missing JWT signing algorithm.")

        kid_raw = header.get("kid")
        kid = str(kid_raw) if kid_raw is not None else None
        jwk = self._find_jwk(kid)

        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        signature = _b64url_decode(sig_b64)
        if not self._verify_signature(alg, jwk, signing_input, signature):
            raise AuthenticationError("JWT signature verification failed.")

        now = self._clock()
        if claims.get("iss") != self._issuer:
            raise AuthenticationError("JWT issuer mismatch.")

        aud = claims.get("aud")
        aud_valid = aud == self._audience or (isinstance(aud, list) and self._audience in aud)
        if not aud_valid:
            raise AuthenticationError("JWT audience mismatch.")

        exp = claims.get("exp")
        if not isinstance(exp, (int, float)) or float(exp) + self._clock_skew < now:
            raise AuthenticationError("JWT has expired.")

        nbf = claims.get("nbf")
        if nbf is not None and (
            not isinstance(nbf, (int, float)) or float(nbf) - self._clock_skew > now
        ):
            raise AuthenticationError("JWT is not yet valid (nbf).")

        sub = claims.get("sub")
        if not isinstance(sub, str) or not sub.strip():
            raise AuthenticationError("JWT missing non-empty 'sub' claim.")

        raw_tenant = claims.get(self._tenant_claim, self._default_tenant)
        tenant_id = str(raw_tenant).strip() or self._default_tenant

        raw_roles = claims.get(self._roles_claim, ())
        if isinstance(raw_roles, str):
            roles = tuple(r for r in raw_roles.split() if r)
        elif isinstance(raw_roles, Sequence):
            roles = tuple(str(r) for r in raw_roles if str(r).strip())
        else:
            roles = ()

        raw_scopes = claims.get(self._scopes_claim, ())
        if isinstance(raw_scopes, str):
            scopes = tuple(s for s in raw_scopes.split() if s)
        elif isinstance(raw_scopes, Sequence):
            scopes = tuple(str(s) for s in raw_scopes if str(s).strip())
        else:
            scopes = ()

        return Principal(
            subject=sub.strip(),
            tenant_id=tenant_id,
            roles=roles,
            scopes=scopes,
        )


class StructuredJsonAuditSink:
    """SIEM-ready NDJSON security audit sink implementing `AuditSink`."""

    def __init__(
        self,
        *,
        stream: TextIO | None = None,
        file_path: str | Path | None = None,
        emit_fn: Callable[[str], None] | None = None,
        service_name: str = "ewm-engine",
        environment: str = "production",
    ) -> None:
        if stream is None and file_path is None and emit_fn is None:
            raise ValueError(
                "StructuredJsonAuditSink requires at least one of `stream`, `file_path`, or `emit_fn`."
            )
        self._stream = stream
        self._file_path = Path(file_path) if file_path is not None else None
        self._emit_fn = emit_fn
        self._service_name = service_name
        self._environment = environment
        self._lock = threading.Lock()

    def record(self, event: SecurityAuditEvent) -> None:
        """Serialize `event` as a single canonical NDJSON line and emit atomically."""
        envelope: dict[str, Any] = {
            "schema_version": "1.0.0",
            "event_type": "ewm.security.audit",
            "service": self._service_name,
            "environment": self._environment,
            **event.model_dump(mode="json"),
        }
        line = json.dumps(envelope, sort_keys=True, separators=(",", ":"))
        with self._lock:
            if self._stream is not None:
                self._stream.write(line + "\n")
                self._stream.flush()
            if self._file_path is not None:
                self._file_path.parent.mkdir(parents=True, exist_ok=True)
                with self._file_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            if self._emit_fn is not None:
                self._emit_fn(line)


class OriginGuard:
    """Fail-closed HTTP `Origin` allow-list guard for remote REST and MCP HTTP/SSE endpoints."""

    def __init__(
        self,
        allowed_origins: Sequence[str],
        *,
        require_origin_header: bool = True,
        allow_wildcard: bool = False,
    ) -> None:
        normalized: set[str] = set()
        for raw in allowed_origins:
            cleaned = raw.strip().rstrip("/").lower()
            if not cleaned:
                continue
            if cleaned == "*" and not allow_wildcard:
                raise ValueError("Wildcard '*' origin is prohibited unless allow_wildcard=True.")
            normalized.add(cleaned)
        if not normalized:
            raise ValueError("OriginGuard requires at least one allowed origin.")
        self._allowed = frozenset(normalized)
        self._require_origin = require_origin_header
        self._allow_wildcard = allow_wildcard

    def validate(self, headers: Mapping[str, str] | None) -> str | None:
        """Validate `Origin` header against the allow-list; raise `AuthorizationError` on breach."""
        lowered = {k.lower(): v for k, v in (headers or {}).items()}
        raw_origin = lowered.get("origin", "").strip()
        if not raw_origin:
            if self._require_origin:
                raise AuthorizationError("Missing required Origin header.")
            return None
        normalized = raw_origin.rstrip("/").lower()
        if (self._allow_wildcard and "*" in self._allowed) or normalized in self._allowed:
            return normalized
        raise AuthorizationError(f"Origin '{raw_origin}' is not in the allowed origin policy.")


class TokenBucketRateLimiter:
    """Thread-safe, bounded per-key token-bucket rate limiter (mitigates abuse and ASI06)."""

    def __init__(
        self,
        *,
        rate_per_second: float,
        capacity: float,
        max_keys: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if rate_per_second <= 0.0:
            raise ValueError("rate_per_second must be > 0.")
        if capacity <= 0.0:
            raise ValueError("capacity must be > 0.")
        if max_keys < 1:
            raise ValueError("max_keys must be >= 1.")
        self._rate = float(rate_per_second)
        self._capacity = float(capacity)
        self._max_keys = int(max_keys)
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def allow(self, key: str, *, cost: float = 1.0) -> tuple[bool, float]:
        """Attempt to consume `cost` tokens for `key`; return `(allowed, retry_after_seconds)`."""
        if cost <= 0.0:
            return True, 0.0
        with self._lock:
            now = self._clock()
            if key in self._buckets:
                tokens, last_ts = self._buckets[key]
                elapsed = max(0.0, now - last_ts)
                tokens = min(self._capacity, tokens + elapsed * self._rate)
                self._buckets.move_to_end(key)
            else:
                tokens = self._capacity
                while len(self._buckets) >= self._max_keys:
                    self._buckets.popitem(last=False)

            if tokens >= cost:
                self._buckets[key] = (tokens - cost, now)
                return True, 0.0

            self._buckets[key] = (tokens, now)
            deficit = cost - tokens
            return False, deficit / self._rate

    def enforce(self, key: str, *, cost: float = 1.0) -> None:
        """Consume tokens or raise `RateLimitExceededError`."""
        ok, retry_after = self.allow(key, cost=cost)
        if not ok:
            raise RateLimitExceededError(
                f"Rate limit exceeded for '{key}'; retry after {retry_after:.3f}s.",
                retry_after_seconds=retry_after,
            )


__all__ = [
    "OIDCJWKSAuthProvider",
    "OriginGuard",
    "RateLimitExceededError",
    "StructuredJsonAuditSink",
    "TokenBucketRateLimiter",
    "create_hs256_jwt",
]
