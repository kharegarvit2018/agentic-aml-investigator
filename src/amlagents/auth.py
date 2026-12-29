"""Bearer-key authentication for the HTTP surface (REST approvals/investigations and the A2A endpoint).

Keys come from the environment: `AML_API_KEY` (one shared key, principal `api-user`) and/or `AML_REVIEWERS`
(a JSON object mapping key -> reviewer name, so each reviewer has a distinct identity). The reviewer recorded on an
approval is always the authenticated principal, never a value from the request body.

Fail closed: with no key configured every protected endpoint answers 503 unless `AML_INSECURE_DEMO=1` is set
explicitly (principal `demo-analyst`). This is a proportionate reference design: static bearer keys, no expiry,
rotation, rate limiting or TLS termination; put it behind real SSO/OIDC and a gateway for anything real.
"""
import hmac
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Mapping

from .security import MIN_KEY_CHARS, clean_name

log = logging.getLogger("amlagents.auth")


class AuthError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status, self.message = status, message


@dataclass
class AuthConfig:
    keys: dict = field(default_factory=dict)  # key -> principal
    insecure_demo: bool = False

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "AuthConfig":
        env = os.environ if env is None else env
        keys: dict = {}
        if env.get("AML_API_KEY"):
            keys[env["AML_API_KEY"]] = "api-user"
        if env.get("AML_REVIEWERS"):
            try:
                mapping = json.loads(env["AML_REVIEWERS"])
            except json.JSONDecodeError as exc:
                raise ValueError("AML_REVIEWERS must be a JSON object mapping key -> reviewer name") from exc
            if not isinstance(mapping, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()):
                raise ValueError("AML_REVIEWERS must be a JSON object mapping key -> reviewer name")
            keys.update({k: clean_name(v) for k, v in mapping.items()})
        if any(len(k) < MIN_KEY_CHARS for k in keys):
            raise ValueError(f"API keys must be at least {MIN_KEY_CHARS} characters")
        return cls(keys, env.get("AML_INSECURE_DEMO") == "1")

    def authenticate(self, header: str | None) -> str:
        if not self.keys:
            if self.insecure_demo:
                return "demo-analyst"
            raise AuthError(503, "authentication is not configured: set AML_API_KEY or AML_REVIEWERS (AML_INSECURE_DEMO=1 for a local demo only)")
        scheme, _, token = (header or "").partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise AuthError(401, "missing bearer token")
        principal = None
        for key, name in self.keys.items():  # compare against every key: no early exit on the first match
            if hmac.compare_digest(key.encode(), token.strip().encode()):
                principal = name
        if principal is None:
            raise AuthError(401, "invalid bearer token")
        return principal


def bearer_dependency(config: AuthConfig):
    """FastAPI dependency: returns the authenticated principal or raises 401/503."""
    from fastapi import HTTPException, Request

    if not config.keys and config.insecure_demo:
        log.warning("AML_INSECURE_DEMO=1: the HTTP API is UNAUTHENTICATED. Local demos only.")

    def dependency(request: Request) -> str:
        try:
            return config.authenticate(request.headers.get("authorization"))
        except AuthError as exc:
            headers = {"WWW-Authenticate": "Bearer"} if exc.status == 401 else None
            raise HTTPException(exc.status, exc.message, headers=headers) from exc

    return dependency
