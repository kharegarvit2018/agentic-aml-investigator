"""Shared signing primitives (stdlib only).

One HMAC-SHA256 key signs approval records and checkpoint rows. The key comes from `AML_APPROVAL_KEY`.
Without it a random per-process key is used and a warning is logged once: fine for a single-process demo,
but nothing signed by one process can be verified by another. This is a single shared key, not a KMS-backed
or per-reviewer signing scheme; anyone who holds the key can mint approvals.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets

log = logging.getLogger("amlagents.security")
_fallback: bytes | None = None
MIN_KEY_CHARS = 16


def resolve_key(explicit: bytes | str | None = None) -> bytes:
    if explicit:
        return explicit.encode() if isinstance(explicit, str) else explicit
    env = os.environ.get("AML_APPROVAL_KEY")
    if env:
        if len(env) < MIN_KEY_CHARS:
            raise ValueError(f"AML_APPROVAL_KEY must be at least {MIN_KEY_CHARS} characters")
        return env.encode()
    global _fallback
    if _fallback is None:
        _fallback = secrets.token_bytes(32)
        log.warning("AML_APPROVAL_KEY is not set: using a random per-process DEMO key. Approvals and checkpoints "
                    "cannot be verified after a restart. Set AML_APPROVAL_KEY for anything beyond a demo.")
    return _fallback


def sign(key: bytes, *parts: str) -> str:
    """HMAC-SHA256 over an unambiguous (JSON-encoded) list of parts."""
    return hmac.new(key, json.dumps(parts, separators=(",", ":")).encode(), hashlib.sha256).hexdigest()


def same(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode(), b.encode())


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def clean_name(name: object, default: str = "analyst") -> str:
    """Reviewer names go into ids and logs: keep a conservative character set and a bounded length."""
    text = "".join(c if c.isalnum() or c in "_.@-" else "_" for c in str(name or "").strip())[:64]
    return text or default
