"""FastAPI app: analyst UI, REST API for investigations and approvals, and the A2A endpoint.

Everything except `/`, `/api/health` and the A2A agent card needs a bearer key (see `auth.py`); with no key
configured the protected endpoints refuse (503) unless AML_INSECURE_DEMO=1. The reviewer on an approval is the
authenticated principal, not a request field."""
from __future__ import annotations

import os
import threading
from importlib import resources
from typing import Any

from ..a2a import build_a2a_router
from ..auth import AuthConfig, bearer_dependency
from ..graph import CheckpointIntegrityError
from ..workflow import MAX_NARRATIVE, Investigator


def _summary(inv: Investigator, state: dict[str, Any], span_from: int) -> dict[str, Any]:
    # Spans close child-first and specialists run in parallel, so buffer children per agent and emit
    # them under their agent header when that agent finishes.
    trace, pending = [], {}
    for s in inv.tracer.spans[span_from:]:
        a = s["attrs"]
        if s["name"] == "tool.call":
            pending.setdefault(a.get("agent"), []).append(
                {"label": f"tool {a.get('tool')}" + (" [quarantined]" if a.get("quarantined") else ""),
                 "ms": s["ms"], "status": s["status"], "tokens": 0, "depth": 1})
        elif s["name"] == "llm.call":
            pending.setdefault(a.get("gen_ai.agent.name"), []).append(
                {"label": f"model {a.get('gen_ai.request.model')}" + (" (cache hit)" if a.get("cache_hit") else ""),
                 "ms": s["ms"], "status": s["status"], "depth": 1,
                 "tokens": a.get("gen_ai.usage.input_tokens", 0) + a.get("gen_ai.usage.output_tokens", 0)})
        elif s["name"] == "agent.run":
            name = a.get("gen_ai.agent.name")
            children = pending.pop(name, [])
            trace.append({"label": f"agent {name}", "ms": s["ms"], "status": s["status"], "depth": 0,
                          "tokens": sum(c["tokens"] for c in children)})
            trace.extend(children)
    return {"thread_id": state["thread_id"], "alert_id": state["alert_id"], "status": state["_status"], "report": state.get("report", {}),
            "risk_score": state.get("triage", {}).get("risk_score"), "plan": state.get("plan", []), "revisions": state.get("revisions", 0),
            "usage": state.get("usage", {"tokens": 0, "usd": 0}), "action": state.get("action"),
            "quarantined": state.get("findings", {}).get("media", {}).get("quarantined", []), "trace": trace}


def create_app(investigator: Investigator | None = None):
    from fastapi import Depends, FastAPI, HTTPException
    from fastapi.responses import HTMLResponse

    inv = investigator or Investigator(data_dir=os.environ.get("AML_DATA_DIR", "data"))
    lock = threading.Lock()
    config = AuthConfig.from_env()
    auth = bearer_dependency(config)
    # the generated API docs describe every route; only serve them for an explicit local demo
    docs = {} if config.insecure_demo else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(title="Agentic AML Investigator", **docs)
    app.include_router(build_a2a_router(inv, os.environ.get("AML_BASE_URL", "http://localhost:8000"), auth))
    page = resources.files("amlagents.web").joinpath("index.html").read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return page

    @app.get("/api/alerts", dependencies=[Depends(auth)])
    def alerts() -> list[dict[str, Any]]:
        return [{"alert_id": a["alert_id"], "rule": a["rule"], "created": a["created"]} for a in inv.bank.alerts.values()]

    @app.post("/api/investigations", dependencies=[Depends(auth)])
    def investigate(body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body.get("alert_id"), str) or body["alert_id"] not in inv.bank.alerts:
            raise HTTPException(404, "unknown alert")
        with lock:
            start = len(inv.tracer.spans)
            return _summary(inv, inv.investigate(body["alert_id"]), start)

    @app.get("/api/approvals", dependencies=[Depends(auth)])
    def approvals() -> list[dict[str, Any]]:
        return inv.pending()

    @app.post("/api/approvals/{thread_id}")
    def approve(thread_id: str, body: dict[str, Any], reviewer: str = Depends(auth)) -> dict[str, Any]:
        if body.get("decision") not in {"approve", "reject"}:
            raise HTTPException(400, "decision must be approve or reject")
        edited = body.get("edited_narrative")
        if edited is not None and (not isinstance(edited, str) or len(edited) > MAX_NARRATIVE):
            raise HTTPException(400, f"edited_narrative must be a string of at most {MAX_NARRATIVE} characters")
        with lock:
            start = len(inv.tracer.spans)
            try:  # the reviewer is the authenticated principal; any "reviewer" in the body is ignored
                state = inv.decide(thread_id, body["decision"], reviewer, edited)
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            return _summary(inv, state, start)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True}  # liveness only: no counters or internals on an unauthenticated route

    return app
