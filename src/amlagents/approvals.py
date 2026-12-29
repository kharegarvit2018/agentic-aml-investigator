"""Approval ledger: signed, persisted, single-use authorisation for state-changing tools.

An approval record binds (alert_id, action, hash of the content being approved, reviewer or policy, issued-at,
basis) under an HMAC-SHA256 signature. The id handed to a write tool is `<record id>.<signature>`; the write
tool verifies the signature, the binding and that the record has not been used, then records the write (and its
result) in the same SQLite file so idempotency survives a restart. Human approvals come from `Investigator.decide`;
auto-close approvals are policy decision records issued by the workflow itself, never a caller-supplied string.

Execution is claimed atomically: before a write tool runs, the (alert_id, action) slot is claimed with a row in
`writes` (state `claimed`) inside a `BEGIN IMMEDIATE` transaction, so two processes or connections on the same database
file cannot both execute. The claimant runs the tool and marks the row `done` with the result; a later caller gets that
result. A claim whose owner died stays `claimed`: `audit()` reports it, other callers wait up to `wait_s` and then are
refused, and once it is older than `claim_ttl_s` the next caller takes it over (the side effect may then run again, so
the downstream write must be idempotent by alert id, as the demo tools are).

Limits: one shared key (see `security.py`), SQLite only, no expiry, `issue_policy` is a public method (the policy record
is only as trustworthy as the in-process caller), deleting a `writes` row lets the same signed token run again, and
anyone who can both write the database and read the key can forge records.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .security import clean_name, digest, resolve_key, same, sign


class ApprovalError(ValueError):
    pass


class ApprovalLedger:
    def __init__(self, path: str | Path = ":memory:", key: bytes | str | None = None, claim_ttl_s: float = 60.0, wait_s: float = 5.0) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.key = resolve_key(key)
        self.claim_ttl_s, self.wait_s = claim_ttl_s, wait_s
        self._lock = threading.RLock()
        # autocommit: transactions are explicit (`_tx`) so a write claim is a real BEGIN IMMEDIATE across connections
        self.conn = sqlite3.connect(str(path), check_same_thread=False, timeout=10, isolation_level=None)
        with self._tx():
            self.conn.execute("""CREATE TABLE IF NOT EXISTS approvals (approval_id TEXT PRIMARY KEY, kind TEXT, alert_id TEXT,
                                 action TEXT, content_hash TEXT, reviewer TEXT, basis TEXT, issued_at TEXT, sig TEXT)""")
            self.conn.execute("""CREATE TABLE IF NOT EXISTS writes (approval_id TEXT PRIMARY KEY, alert_id TEXT, action TEXT,
                                 content_hash TEXT, result TEXT, ts TEXT, state TEXT NOT NULL DEFAULT 'done', UNIQUE (alert_id, action))""")
            if "state" not in {r[1] for r in self.conn.execute("PRAGMA table_info(writes)")}:  # pre-claim database
                self.conn.execute("ALTER TABLE writes ADD COLUMN state TEXT NOT NULL DEFAULT 'done'")

    @contextmanager
    def _tx(self):
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            self.conn.execute("COMMIT")

    # ---- issuing -----------------------------------------------------------------------------
    def _issue(self, kind: str, alert_id: str, action: str, content: str, reviewer: str, basis: dict[str, Any]) -> str:
        rid = f"{kind}:{reviewer}:{uuid.uuid4().hex[:12]}"
        row = (rid, kind, alert_id, action, digest(content), reviewer, json.dumps(basis, sort_keys=True), f"{time.time():.3f}")
        sig = sign(self.key, *row)
        with self._tx():
            self.conn.execute("INSERT INTO approvals VALUES (?,?,?,?,?,?,?,?,?)", (*row, sig))
        return f"{rid}.{sig}"

    def issue_human(self, alert_id: str, action: str, content: str, reviewer: str) -> str:
        return self._issue("human", alert_id, action, content, clean_name(reviewer), {})

    def issue_policy(self, alert_id: str, action: str, content: str, policy: str, basis: dict[str, Any]) -> str:
        return self._issue("policy", alert_id, action, content, clean_name(policy), basis)

    # ---- verifying ---------------------------------------------------------------------------
    def _row(self, rid: str) -> tuple[Any, ...] | None:
        with self._lock:
            return self.conn.execute("SELECT approval_id, kind, alert_id, action, content_hash, reviewer, basis, issued_at, sig "
                                     "FROM approvals WHERE approval_id=?", (rid,)).fetchone()

    def _check_signature(self, row: tuple[Any, ...], token_sig: str | None = None) -> None:
        expected = sign(self.key, *row[:8])
        if not same(row[8] or "", expected) or (token_sig is not None and not same(token_sig, expected)):
            raise ApprovalError("approval signature invalid")

    def verify(self, token: Any, alert_id: str, action: str, content: str) -> str:
        """Return the approval record id if `token` authorises exactly this write; raise ApprovalError otherwise."""
        if not isinstance(token, str) or "." not in token:
            raise ApprovalError("approval id is not a signed approval record")
        rid, token_sig = token.rsplit(".", 1)
        row = self._row(rid)
        if row is None:
            raise ApprovalError("unknown approval id")
        self._check_signature(row, token_sig)
        if row[2] != alert_id:
            raise ApprovalError("approval is bound to a different alert")
        if row[3] != action:
            raise ApprovalError("approval is bound to a different action")
        if row[4] != digest(content):
            raise ApprovalError("approval does not cover this content (narrative or reason changed after approval)")
        return rid

    # ---- consuming / idempotency ---------------------------------------------------------------
    def claim(self, rid: str, alert_id: str, action: str, content: str) -> tuple[str, Any]:
        """Atomically claim the (alert_id, action) write slot for approval `rid`.

        Returns ("claimed", None) if the caller must now execute and call `complete`/`release`, or ("done", result) if this
        approval, or another one for identical content, already executed. Raises ApprovalError for different content or
        when another executor holds a live claim for longer than `wait_s`."""
        deadline = time.monotonic() + self.wait_s
        while True:
            outcome = self._claim_once(rid, alert_id, action, digest(content))
            if outcome[0] != "busy":
                return outcome
            if time.monotonic() >= deadline:
                raise ApprovalError(f"'{action}' for {alert_id} is in progress elsewhere (claim not released); retry later")
            time.sleep(0.05)

    def _claim_once(self, rid: str, alert_id: str, action: str, content_hash: str) -> tuple[str, Any]:
        now = time.time()
        with self._tx():
            row = self.conn.execute("SELECT approval_id, content_hash, result, state, ts FROM writes WHERE approval_id=? OR (alert_id=? AND action=?)",
                                    (rid, alert_id, action)).fetchone()
            if row is None:
                self.conn.execute("INSERT INTO writes (approval_id, alert_id, action, content_hash, result, ts, state) VALUES (?,?,?,?,NULL,?,'claimed')",
                                  (rid, alert_id, action, content_hash, f"{now:.3f}"))
                return "claimed", None
            if row[0] != rid and row[1] != content_hash:
                raise ApprovalError(f"'{action}' was already executed for {alert_id} with different content")
            if row[3] == "done":
                return "done", json.loads(row[2])
            if now - float(row[4]) > self.claim_ttl_s:  # stale claim: its owner is presumed dead; take it over
                self.conn.execute("UPDATE writes SET approval_id=?, ts=? WHERE approval_id=? AND state='claimed'", (rid, f"{now:.3f}", row[0]))
                return "claimed", None
            return "busy", None

    def complete(self, rid: str, result: Any) -> None:
        with self._tx():
            self.conn.execute("UPDATE writes SET state='done', result=?, ts=? WHERE approval_id=? AND state='claimed'",
                              (json.dumps(result, default=str), f"{time.time():.3f}", rid))

    def release(self, rid: str) -> None:
        """The tool failed before changing anything we can see: free the slot so a retry can run."""
        with self._tx():
            self.conn.execute("DELETE FROM writes WHERE approval_id=? AND state='claimed'", (rid,))

    # ---- audit -----------------------------------------------------------------------------------
    def audit(self) -> list[str]:
        """Every recorded write must trace back to a validly signed approval for the same alert, action and content."""
        problems = []
        with self._lock:
            writes = self.conn.execute("SELECT approval_id, alert_id, action, content_hash, state FROM writes").fetchall()
        for rid, alert_id, action, content_hash, state in writes:
            if state != "done":
                problems.append(f"{action} on {alert_id}: claimed by {rid} but never completed (in flight, or the executor crashed)")
                continue
            row = self._row(rid)
            if row is None:
                problems.append(f"{action} on {alert_id}: no approval record {rid}")
                continue
            try:
                self._check_signature(row)
            except ApprovalError:
                problems.append(f"{action} on {alert_id}: approval {rid} has an invalid signature")
                continue
            if (row[2], row[3], row[4]) != (alert_id, action, content_hash):
                problems.append(f"{action} on {alert_id}: approval {rid} is bound to something else")
        return problems
