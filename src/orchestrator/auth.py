"""Bearer-token auth and roles for the HTTP API.

ORCH_API_TOKENS is a comma-separated list of `name:token` or `name:token:roles` entries:

    ORCH_API_TOKENS=alice:<token>:submit,bob:<token>:approve,carol:<token>

Roles are `submit` (start, replay and cancel runs) and `approve` (decide on pending actions,
cancel runs), joined with `+` for both. An entry without roles gets both. Any valid token can
read runs, steps and approvals.

The principal's name, not anything in the request body, is what gets recorded as the reviewer
of an approval, and whoever started a run may not approve its actions unless
ORCH_ALLOW_SELF_APPROVAL=true. The API fails closed: with no tokens configured it rejects every
request, unless ORCH_AUTH_DISABLED=true is set explicitly (local development only).
"""

from __future__ import annotations

import hmac
import logging
from dataclasses import dataclass, field

from fastapi import Depends, Header, HTTPException, status

from orchestrator.config import get_settings

log = logging.getLogger(__name__)

ROLES = frozenset({"submit", "approve"})
DEV_PRINCIPAL_NAME = "local-dev"


@dataclass(frozen=True)
class Principal:
    name: str
    roles: frozenset[str] = field(default=ROLES)

    def has(self, role: str) -> bool:
        return role in self.roles


DEV_PRINCIPAL = Principal(DEV_PRINCIPAL_NAME)


@dataclass(frozen=True)
class AuthConfig:
    tokens: dict[str, Principal]  # token -> who it belongs to
    disabled: bool = False
    allow_self_approval: bool = False


def parse_tokens(raw: str) -> dict[str, Principal]:
    tokens: dict[str, Principal] = {}
    for entry in filter(None, (p.strip() for p in raw.split(","))):
        parts = [p.strip() for p in entry.split(":")]
        if len(parts) not in (2, 3) or not parts[0] or not parts[1]:
            raise ValueError(
                "ORCH_API_TOKENS entries must look like name:token or name:token:roles"
            )
        name, token = parts[0], parts[1]
        if len(token) < 16:
            raise ValueError(f"API token for {name!r} is too short (16 characters minimum)")
        roles = ROLES
        if len(parts) == 3:
            roles = frozenset(r.strip() for r in parts[2].split("+") if r.strip())
            unknown = roles - ROLES
            if unknown or not roles:
                raise ValueError(
                    f"unknown role(s) {sorted(unknown)} for {name!r}; use submit, approve "
                    "or submit+approve"
                )
        tokens[token] = Principal(name, roles)
    return tokens


def get_auth_config() -> AuthConfig:
    settings = get_settings()
    config = AuthConfig(
        tokens=parse_tokens(settings.api_tokens),
        disabled=settings.auth_disabled,
        allow_self_approval=settings.allow_self_approval or settings.auth_disabled,
    )
    if config.disabled:
        log.warning("API auth is DISABLED (ORCH_AUTH_DISABLED=true); do not expose this server")
    return config


def get_principal(
    authorization: str | None = Header(default=None),
    config: AuthConfig = Depends(get_auth_config),
) -> Principal:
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
    for token, owner in config.tokens.items():
        if hmac.compare_digest(token.encode(), presented.strip().encode()):
            principal = owner
    if principal is None:
        raise _unauthorized("invalid token")
    return principal


def require(*roles: str):
    """Dependency: the caller must hold at least one of `roles`."""

    def check(principal: Principal = Depends(get_principal)) -> Principal:
        if not any(principal.has(r) for r in roles):
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                f"{principal.name} lacks the {' or '.join(roles)} role",
            )
        return principal

    return check


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED, detail, headers={"WWW-Authenticate": "Bearer"}
    )
