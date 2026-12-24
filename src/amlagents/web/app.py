"""FastAPI app: analyst UI, REST API for investigations and approvals, and the A2A endpoint."""
from __future__ import annotations

import os
import threading
from importlib import resources
from typing import Any

from ..a2a import build_a2a_router
from ..workflow import Investigator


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
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse

    inv = investigator or Investigator(data_dir=os.environ.get("AML_DATA_DIR", "data"))
    lock = threading.Lock()
    app = FastAPI(title="Agentic AML Investigator")
    app.include_router(build_a2a_router(inv, os.environ.get("AML_BASE_URL", "http://localhost:8000")))
    page = resources.files("amlagents.web").joinpath("index.html").read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return page

    @app.get("/api/alerts")
    def alerts() -> list[dict[str, Any]]:
        return [{"alert_id": a["alert_id"], "rule": a["rule"], "created": a["created"]} for a in inv.bank.alerts.values()]

    @app.post("/api/investigations")
    def investigate(body: dict[str, Any]) -> dict[str, Any]:
        if body.get("alert_id") not in inv.bank.alerts:
            raise HTTPException(404, "unknown alert")
        with lock:
            start = len(inv.tracer.spans)
            return _summary(inv, inv.investigate(body["alert_id"]), start)

    @app.get("/api/approvals")
    def approvals() -> list[dict[str, Any]]:
        return inv.pending()

    @app.post("/api/approvals/{thread_id}")
    def approve(thread_id: str, body: dict[str, Any]) -> dict[str, Any]:
        if body.get("decision") not in {"approve", "reject"}:
            raise HTTPException(400, "decision must be approve or reject")
        with lock:
            start = len(inv.tracer.spans)
            try:
                state = inv.decide(thread_id, body["decision"], body.get("reviewer", "analyst"), body.get("edited_narrative"))
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            return _summary(inv, state, start)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "cache_hits": inv.cache.hits if inv.cache else 0, "spans": len(inv.tracer.spans)}

    return app
