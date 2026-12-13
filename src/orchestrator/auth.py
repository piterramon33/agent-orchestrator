"""Bearer-token auth for the HTTP API.

Each token belongs to a named principal (ORCH_API_TOKENS="alice:token1,bob:token2"). The
principal's name, not anything in the request body, is what gets recorded as the reviewer of an
approval. The API fails closed: with no tokens configured it rejects every request, unless
ORCH_AUTH_DISABLED=true is set explicitly (local development only).
"""

from __future__ import annotations

import hmac
import logging
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, status

from orchestrator.config import get_settings

log = logging.getLogger(__name__)

DEV_PRINCIPAL = "local-dev"


@dataclass(frozen=True)
class AuthConfig:
    tokens: dict[str, str]  # token -> principal name
    disabled: bool = False


def parse_tokens(raw: str) -> dict[str, str]:
    tokens: dict[str, str] = {}
    for pair in filter(None, (p.strip() for p in raw.split(","))):
        name, sep, token = pair.partition(":")
        name, token = name.strip(), token.strip()
        if not sep or not name or not token:
            raise ValueError("ORCH_API_TOKENS entries must look like name:token")
        if len(token) < 16:
            raise ValueError(f"API token for {name!r} is too short (16 characters minimum)")
        tokens[token] = name
    return tokens


def get_auth_config() -> AuthConfig:
    settings = get_settings()
    config = AuthConfig(tokens=parse_tokens(settings.api_tokens), disabled=settings.auth_disabled)
    if config.disabled:
        log.warning("API auth is DISABLED (ORCH_AUTH_DISABLED=true); do not expose this server")
    return config


def get_principal(
    authorization: str | None = Header(default=None),
    config: AuthConfig = Depends(get_auth_config),
) -> str:
    if config.disabled:
        return DEV_PRINCIPAL
    if not config.tokens:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "API auth is not configured: set ORCH_API_TOKENS",
        )
    scheme, _, presented = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not presented:
        raise _unauthorized("missing bearer token")
    # Compare against every token so timing does not reveal which prefix matched.
    principal = None
    for token, name in config.tokens.items():
        if hmac.compare_digest(token.encode(), presented.strip().encode()):
            principal = name
    if principal is None:
        raise _unauthorized("invalid token")
    return principal


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED, detail, headers={"WWW-Authenticate": "Bearer"}
    )
