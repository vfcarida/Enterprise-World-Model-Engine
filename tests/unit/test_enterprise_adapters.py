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


def test_enterprise_adapters_edge_cases_and_validation_paths() -> None:
    """Cover validation, malformed JWT, RS256/custom verifier, OriginGuard, and LRU eviction paths."""
    now = 1_700_000_000.0
    secret = b"edge-case-signing-secret-key"
    single_jwks = {"keys": [{"kty": "oct", "kid": "k1", "k": _b64url(secret)}]}

    # 1. Provider constructor validation
    with pytest.raises(ValueError, match="jwks"):
        OIDCJWKSAuthProvider(issuer="iss", audience="aud")

    # 2. Bad JWKS fetcher payload & missing kid match
    bad_jwks_provider = OIDCJWKSAuthProvider(
        issuer="iss", audience="aud", jwks_fetcher=lambda: {"keys": "not-a-list"}, clock=lambda: now
    )
    tok_no_kid = create_hs256_jwt(
        {"iss": "iss", "aud": "aud", "sub": "u1", "exp": now + 60}, secret
    )
    with pytest.raises(AuthenticationError, match="keys"):
        bad_jwks_provider.authenticate({"Authorization": f"Bearer {tok_no_kid}"})

    provider = OIDCJWKSAuthProvider(
        issuer="iss",
        audience="aud",
        jwks=single_jwks,
        allowed_algorithms=("HS256", "RS256", "ES256"),
        clock=lambda: now,
    )
    # Valid JWT without kid matches single-key JWKS
    p_no_kid = provider.authenticate({"Authorization": f"Bearer {tok_no_kid}"})
    assert p_no_kid.subject == "u1"

    # Unknown kid with no fetcher fails closed
    tok_bad_kid = create_hs256_jwt(
        {"iss": "iss", "aud": "aud", "sub": "u1", "exp": now + 60}, secret, kid="missing"
    )
    with pytest.raises(AuthenticationError, match="No matching signing key"):
        provider.authenticate({"Authorization": f"Bearer {tok_bad_kid}"})

    # Missing bearer / malformed JWT / invalid base64 / invalid JSON / non-dict payload
    with pytest.raises(AuthenticationError, match="Missing Bearer"):
        provider.authenticate({"Authorization": "Basic abc"})
    with pytest.raises(AuthenticationError, match="Malformed JWT structure"):
        provider.authenticate({"Authorization": "Bearer only.two"})
    with pytest.raises(AuthenticationError, match="base64url"):
        provider.authenticate({"Authorization": "Bearer ééé.@@@.###"})
    with pytest.raises(AuthenticationError, match="Invalid JWT JSON"):
        provider.authenticate(
            {"Authorization": f"Bearer {_b64url(b'not-json')}.{_b64url(b'{}')}.sig"}
        )
    with pytest.raises(AuthenticationError, match="JSON objects"):
        provider.authenticate({"Authorization": f"Bearer {_b64url(b'[]')}.{_b64url(b'{}')}.sig"})

    # Future nbf, missing sub, string roles, non-seq roles/scopes, sequence scopes
    tok_nbf = create_hs256_jwt(
        {"iss": "iss", "aud": "aud", "sub": "u1", "exp": now + 600, "nbf": now + 300},
        secret,
        kid="k1",
    )
    with pytest.raises(AuthenticationError, match="nbf"):
        provider.authenticate({"Authorization": f"Bearer {tok_nbf}"})

    tok_no_sub = create_hs256_jwt(
        {"iss": "iss", "aud": "aud", "sub": "   ", "exp": now + 600}, secret, kid="k1"
    )
    with pytest.raises(AuthenticationError, match="sub"):
        provider.authenticate({"Authorization": f"Bearer {tok_no_sub}"})

    tok_str_roles = create_hs256_jwt(
        {
            "iss": "iss",
            "aud": "aud",
            "sub": "u2",
            "roles": "admin viewer",
            "scope": ["read", "write"],
            "exp": now + 600,
        },
        secret,
        kid="k1",
    )
    p2 = provider.authenticate({"Authorization": f"Bearer {tok_str_roles}"})
    assert p2.roles == ("admin", "viewer")
    assert p2.scopes == ("read", "write")

    tok_int_claims = create_hs256_jwt(
        {"iss": "iss", "aud": "aud", "sub": "u3", "roles": 123, "scope": 456, "exp": now + 600},
        secret,
        kid="k1",
    )
    p3 = provider.authenticate({"Authorization": f"Bearer {tok_int_claims}"})
    assert p3.roles == () and p3.scopes == ()

    # Custom signature verifier, wrong kty for HS256/RS256, and unsupported algorithm
    custom_prov = OIDCJWKSAuthProvider(
        issuer="iss",
        audience="aud",
        jwks=single_jwks,
        allowed_algorithms=("ES256",),
        clock=lambda: now,
        signature_verifier=lambda alg, jwk, msg, sig: alg == "ES256",
    )
    es_hdr = _b64url(json.dumps({"alg": "ES256", "kid": "k1"}).encode())
    es_pay = _b64url(
        json.dumps({"iss": "iss", "aud": "aud", "sub": "u4", "exp": now + 60}).encode()
    )
    assert (
        custom_prov.authenticate({"Authorization": f"Bearer {es_hdr}.{es_pay}.sig"}).subject == "u4"
    )

    with pytest.raises(AuthenticationError, match="Unsupported JWT algorithm"):
        provider.authenticate({"Authorization": f"Bearer {es_hdr}.{es_pay}.sig"})

    rs_hdr = _b64url(json.dumps({"alg": "RS256", "kid": "k1"}).encode())
    with pytest.raises(AuthenticationError, match="RSA"):
        provider.authenticate({"Authorization": f"Bearer {rs_hdr}.{es_pay}.sig"})

    bad_hs_prov = OIDCJWKSAuthProvider(
        issuer="iss",
        audience="aud",
        jwks={"keys": [{"kty": "RSA", "kid": "k1"}]},
        clock=lambda: now,
    )
    with pytest.raises(AuthenticationError, match="oct"):
        bad_hs_prov.authenticate(
            {
                "Authorization": f"Bearer {create_hs256_jwt({'iss': 'iss', 'aud': 'aud', 'sub': 'u', 'exp': now + 60}, secret, kid='k1')}"
            }
        )
    # RS256 with RSA JWK missing n/e parameters
    with pytest.raises(AuthenticationError):
        bad_hs_prov.authenticate({"Authorization": f"Bearer {rs_hdr}.{es_pay}.sig"})

    # 3. StructuredJsonAuditSink constructor guard
    with pytest.raises(ValueError, match="at least one"):
        StructuredJsonAuditSink()

    # 4. OriginGuard blank entries, empty list, optional header, wildcard allow
    with pytest.raises(ValueError, match="at least one"):
        OriginGuard(["", "   "])
    opt_guard = OriginGuard(["", "https://ok.example/"], require_origin_header=False)
    assert opt_guard.validate({}) is None
    wild_guard = OriginGuard(["*"], allow_wildcard=True)
    assert wild_guard.validate({"Origin": "https://any.example"}) == "https://any.example"

    # 5. TokenBucketRateLimiter validation, zero-cost allow, and LRU key eviction
    with pytest.raises(ValueError, match="rate_per_second"):
        TokenBucketRateLimiter(rate_per_second=0.0, capacity=1.0)
    with pytest.raises(ValueError, match="capacity"):
        TokenBucketRateLimiter(rate_per_second=1.0, capacity=0.0)
    with pytest.raises(ValueError, match="max_keys"):
        TokenBucketRateLimiter(rate_per_second=1.0, capacity=1.0, max_keys=0)

    lru = TokenBucketRateLimiter(rate_per_second=1.0, capacity=2.0, max_keys=2, clock=lambda: now)
    assert lru.allow("k1", cost=0.0) == (True, 0.0)
    assert lru.allow("k1")[0] is True
    assert lru.allow("k2")[0] is True
    assert lru.allow("k3")[0] is True  # Evicts oldest key k1
    assert len(lru._buckets) == 2
