"""Unit tests for v1.7 production enterprise adapters (OIDC/JWKS, SIEM JSON audit, OriginGuard, RateLimiter)."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import pytest

from ewm_engine.core.entities import Entity
from ewm_engine.core.resources import Resource
from ewm_engine.core.state import WorldState
from ewm_engine.core.world import World
from ewm_engine.service import (
    AuditSink,
    AuthenticationError,
    AuthorizationError,
    AuthProvider,
    BuiltInSimulationApp,
    LocalJobRunner,
    OIDCJWKSAuthProvider,
    OriginGuard,
    RateLimitExceededError,
    RoleBasedAuthorizer,
    SecurityAuditEvent,
    StructuredJsonAuditSink,
    TokenBucketRateLimiter,
    create_hs256_jwt,
)
from ewm_engine.simulation.scenario import Scenario


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def test_oidc_jwks_auth_provider_validation_rotation_and_alg_none_rejection() -> None:
    """Verify OIDC/JWKS JWT verification, key rotation refresh, and strict fail-closed rejections."""
    now = [1_700_000_000.0]
    key_v1 = b"super-secret-enterprise-signing-key-v1"
    key_v2 = b"rotated-enterprise-signing-key-v2-999"
    jwks_state: dict[str, Any] = {"keys": [{"kty": "oct", "kid": "k1", "k": _b64url(key_v1)}]}
    fetch_calls = [0]

    def _fetch_jwks() -> dict[str, Any]:
        fetch_calls[0] += 1
        return jwks_state

    provider = OIDCJWKSAuthProvider(
        issuer="https://idp.enterprise.example",
        audience="ewm-engine-api",
        jwks_fetcher=_fetch_jwks,
        clock=lambda: now[0],
        clock_skew_seconds=5.0,
    )
    assert isinstance(provider, AuthProvider)
    assert "super-secret" not in repr(provider)

    # 1. Valid HS256 JWT with roles and scopes
    valid_token = create_hs256_jwt(
        {
            "iss": "https://idp.enterprise.example",
            "aud": ["ewm-engine-api", "other-svc"],
            "sub": "svc-treasury-bot",
            "tenant_id": "acme-corp",
            "roles": ["operator"],
            "scope": "simulate read",
            "exp": now[0] + 600,
            "nbf": now[0] - 10,
        },
        key_v1,
        kid="k1",
    )
    principal = provider.authenticate({"Authorization": f"Bearer {valid_token}"})
    assert principal.subject == "svc-treasury-bot"
    assert principal.tenant_id == "acme-corp"
    assert principal.roles == ("operator",)
    assert principal.scopes == ("simulate", "read")
    assert fetch_calls[0] == 1

    # 2. Key rotation: unknown kid triggers a single JWKS refresh and succeeds
    jwks_state["keys"] = [{"kty": "oct", "kid": "k2", "k": _b64url(key_v2)}]
    rotated_token = create_hs256_jwt(
        {
            "iss": "https://idp.enterprise.example",
            "aud": "ewm-engine-api",
            "sub": "alice",
            "exp": now[0] + 600,
        },
        key_v2,
        kid="k2",
    )
    assert provider.authenticate({"Authorization": f"Bearer {rotated_token}"}).subject == "alice"
    assert fetch_calls[0] == 2

    # 3. alg=none attack MUST fail closed
    alg_none_hdr = _b64url(json.dumps({"alg": "none", "typ": "JWT"}).encode())
    alg_none_pay = _b64url(
        json.dumps(
            {
                "iss": "https://idp.enterprise.example",
                "aud": "ewm-engine-api",
                "sub": "attacker",
                "exp": now[0] + 600,
            }
        ).encode()
    )
    with pytest.raises(AuthenticationError, match="algorithm"):
        provider.authenticate({"Authorization": f"Bearer {alg_none_hdr}.{alg_none_pay}.sig"})

    # 4. Expired token, wrong issuer, wrong audience, bad signature all fail closed
    expired_tok = create_hs256_jwt(
        {
            "iss": "https://idp.enterprise.example",
            "aud": "ewm-engine-api",
            "sub": "alice",
            "exp": now[0] - 60,
        },
        key_v2,
        kid="k2",
    )
    with pytest.raises(AuthenticationError, match="expired"):
        provider.authenticate({"Authorization": f"Bearer {expired_tok}"})

    wrong_iss = create_hs256_jwt(
        {"iss": "https://evil.example", "aud": "ewm-engine-api", "sub": "a", "exp": now[0] + 60},
        key_v2,
        kid="k2",
    )
    with pytest.raises(AuthenticationError, match="issuer"):
        provider.authenticate({"Authorization": f"Bearer {wrong_iss}"})

    wrong_aud = create_hs256_jwt(
        {
            "iss": "https://idp.enterprise.example",
            "aud": "wrong-aud",
            "sub": "a",
            "exp": now[0] + 60,
        },
        key_v2,
        kid="k2",
    )
    with pytest.raises(AuthenticationError, match="audience"):
        provider.authenticate({"Authorization": f"Bearer {wrong_aud}"})

    wrong_sig = create_hs256_jwt(
        {
            "iss": "https://idp.enterprise.example",
            "aud": "ewm-engine-api",
            "sub": "a",
            "exp": now[0] + 60,
        },
        b"wrong-key-bytes",
        kid="k2",
    )
    with pytest.raises(AuthenticationError, match="signature"):
        provider.authenticate({"Authorization": f"Bearer {wrong_sig}"})

    with pytest.raises(ValueError, match="none"):
        OIDCJWKSAuthProvider(
            issuer="x",
            audience="y",
            jwks=jwks_state,
            allowed_algorithms=("none",),
        )


def test_structured_json_audit_sink_origin_guard_and_rate_limiter_integration(
    tmp_path: Path,
) -> None:
    """Verify SIEM NDJSON audit emission, OriginGuard, and TokenBucketRateLimiter in REST app."""
    now = [100.0]
    stream = io.StringIO()
    log_file = tmp_path / "audit.ndjson"
    emitted: list[str] = []

    sink = StructuredJsonAuditSink(
        stream=stream,
        file_path=log_file,
        emit_fn=emitted.append,
        service_name="ewm-prod",
        environment="staging",
    )
    assert isinstance(sink, AuditSink)

    guard = OriginGuard(["https://console.enterprise.example"])
    with pytest.raises(ValueError, match="Wildcard"):
        OriginGuard(["*"])

    limiter = TokenBucketRateLimiter(
        rate_per_second=1.0,
        capacity=1.0,
        clock=lambda: now[0],
    )

    secret = b"integration-hmac-key-0123456789"
    auth = OIDCJWKSAuthProvider(
        issuer="https://idp.enterprise.example",
        audience="ewm-api",
        jwks={"keys": [{"kty": "oct", "kid": "k1", "k": _b64url(secret)}]},
        clock=lambda: now[0],
    )
    tok = create_hs256_jwt(
        {
            "iss": "https://idp.enterprise.example",
            "aud": "ewm-api",
            "sub": "alice",
            "tenant_id": "tenant-1",
            "roles": ["operator"],
            "exp": now[0] + 300,
        },
        secret,
        kid="k1",
    )

    world = World(
        initial_state=WorldState(
            step=0,
            entities={"e1": Entity(id="e1", type="service")},
            resources={"cash": Resource(id="cash", current=100.0)},
        )
    )
    runner = LocalJobRunner(max_workers=1)
    app = BuiltInSimulationApp(
        runner=runner,
        world=world,
        auth_provider=auth,
        authorizer=RoleBasedAuthorizer(),
        audit_sink=sink,
        origin_guard=guard,
        rate_limiter=limiter,
    )

    payload = {"scenario": Scenario(scenario_id="s_ent", horizon=1, samples=1).model_dump()}

    # 1. Disallowed origin -> 403
    r_bad_origin = app.post(
        "/simulate",
        json=payload,
        headers={"Origin": "https://evil.example", "Authorization": f"Bearer {tok}"},
    )
    assert r_bad_origin.status_code == 403

    # 2. Allowed origin + valid JWT -> 200 (consumes 1 token)
    valid_headers = {
        "Origin": "https://console.enterprise.example",
        "Authorization": f"Bearer {tok}",
    }
    r_ok = app.post("/simulate", json=payload, headers=valid_headers)
    assert r_ok.status_code == 200

    # 3. Immediate second request -> 429 Rate Limit Exceeded
    r_429 = app.post("/simulate", json=payload, headers=valid_headers)
    assert r_429.status_code == 429
    assert r_429.json()["retry_after_seconds"] > 0.0

    # 4. Advance deterministic clock by 1.5s -> bucket refills -> 200
    now[0] += 1.5
    assert app.post("/simulate", json=payload, headers=valid_headers).status_code == 200

    # Direct enforce check
    with pytest.raises(RateLimitExceededError):
        limiter.enforce("tenant-1:alice")
    with pytest.raises(AuthorizationError):
        guard.validate({})

    # Audit NDJSON records written to stream, file, and callback with zero token leakage
    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == len(emitted) >= 4
    assert lines[0]["event_type"] == "ewm.security.audit"
    assert lines[0]["service"] == "ewm-prod"
    assert any(rec["reason"] == "origin_rejected" for rec in lines)
    assert any(rec["reason"] == "rate_limit_exceeded" for rec in lines)
    assert tok not in stream.getvalue()

    runner.shutdown(wait=True)
    # Direct SecurityAuditEvent sanity
    sink.record(
        SecurityAuditEvent(
            subject="sys", tenant_id="default", action="ping", resource="/ping", decision="allow"
        )
    )
