"""Agent-to-Agent (A2A) protocol: serve agents to other agents and call remote ones.

Server: publishes an Agent Card at /.well-known/agent-card.json and accepts JSON-RPC 2.0 `message/send`
(text or data parts) returning a Task with artifacts; `tasks/get` fetches a task.
Client: `RemoteAgent` lets the supervisor delegate a specialist (e.g. adverse media) to another service.
Subset of the A2A spec, enough to interoperate for these skills.
`POST /a2a` requires a bearer key (see `auth.py`); the agent card stays public for discovery. Bad input returns a
4xx JSON-RPC error, never a 500.
"""
from __future__ import annotations

import uuid
from typing import Any

from .agent import AgentResult, RunContext
from .guardrails import check_input

AGENT_CARD = {
    "name": "AML Investigation Agent", "version": "0.1.0", "protocolVersion": "0.3.0",
    "description": "Multi-agent AML alert investigator with human-in-the-loop review.",
    "capabilities": {"streaming": False, "pushNotifications": False},
    "defaultInputModes": ["application/json", "text/plain"], "defaultOutputModes": ["application/json"],
    "skills": [
        {"id": "aml-investigation", "name": "Investigate AML alert", "description": "Run the full investigation for an alert id.",
         "tags": ["aml", "bfsi", "investigation"]},
        {"id": "adverse-media", "name": "Adverse media screening", "description": "Screen a customer for adverse media with injection guarding.",
         "tags": ["kyc", "media"]},
    ],
}


def _parts_to_payload(message: Any) -> dict[str, Any]:
    if not isinstance(message, dict) or not isinstance(message.get("parts", []), list):
        raise ValueError("message must be an object with a list of parts")
    payload: dict[str, Any] = {}
    for part in message.get("parts", []):
        if not isinstance(part, dict):
            raise ValueError("each part must be an object")
        if part.get("kind") == "data":
            if not isinstance(part.get("data", {}), dict):
                raise ValueError("data part must be an object")
            payload.update(part.get("data", {}))
        elif part.get("kind") == "text":
            if not isinstance(part.get("text", ""), str):
                raise ValueError("text part must be a string")
            ok, text = check_input(part.get("text", ""))
            if not ok:
                raise ValueError(text)
            payload.setdefault("text", text)
    return payload


def _error(rid: Any, code: int, message: str, status: int = 400):
    from fastapi.responses import JSONResponse

    return JSONResponse({"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}, status_code=status)


def build_a2a_router(investigator: Any, base_url: str = "http://localhost:8000", auth: Any = None):
    from fastapi import APIRouter, Depends

    from .auth import AuthConfig, bearer_dependency

    auth = auth or bearer_dependency(AuthConfig.from_env())  # fail closed: no configured key means every call is refused
    router, tasks = APIRouter(), {}

    @router.get("/.well-known/agent-card.json")
    @router.get("/.well-known/agent.json")
    def card() -> dict[str, Any]:
        return {**AGENT_CARD, "url": f"{base_url}/a2a"}

    @router.post("/a2a", dependencies=[Depends(auth)])
    def rpc(body: dict[str, Any]):
        rid, method, params = body.get("id"), body.get("method"), body.get("params", {})
        if body.get("jsonrpc") != "2.0":
            return _error(rid, -32600, "Invalid Request")
        if not isinstance(params, dict):
            return _error(rid, -32602, "params must be an object")
        if method == "tasks/get":
            task = tasks.get(params.get("id")) if isinstance(params.get("id"), str) else None
            return {"jsonrpc": "2.0", "id": rid, **({"result": task} if task else {"error": {"code": -32001, "message": "Task not found"}})}
        if method != "message/send":
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "Method not found"}}
        try:
            payload = _parts_to_payload(params.get("message", {}))
        except ValueError as exc:
            return _error(rid, -32602, str(exc))
        task_id = uuid.uuid4().hex
        alert_id, customer_id = payload.get("alert_id"), payload.get("customer_id")
        if payload.get("skill") == "adverse-media":
            if not isinstance(customer_id, str) or customer_id not in investigator.bank.customers:
                return _error(rid, -32602, "unknown or missing customer_id")
            state = {"thread_id": f"a2a-{task_id}"}
            result = investigator.agents["media"].run({"customer_id": customer_id, "triage": {"hypotheses": []}}, investigator.ctx(state))
            data, status = {"agent_result": result.output, "status": result.final_status}, "completed"
        elif "alert_id" in payload:
            if not isinstance(alert_id, str) or alert_id not in investigator.bank.alerts:
                return _error(rid, -32602, "unknown alert_id")
            state = investigator.investigate(alert_id)
            data = {"thread_id": state["thread_id"], "report": state.get("report"), "action": state.get("action")}
            status = "input-required" if state["_status"] == "interrupted" else "completed"
        else:
            return _error(rid, -32602, "Provide alert_id or skill=adverse-media")
        task = {"kind": "task", "id": task_id, "contextId": params.get("message", {}).get("contextId", task_id),
                "status": {"state": status}, "artifacts": [{"artifactId": uuid.uuid4().hex, "parts": [{"kind": "data", "data": data}]}]}
        tasks[task_id] = task
        return {"jsonrpc": "2.0", "id": rid, "result": task}

    return router


class A2AClient:
    def __init__(self, base_url: str, http: Any | None = None, api_key: str | None = None) -> None:
        import os

        import httpx

        key = api_key or os.environ.get("AML_REMOTE_API_KEY")
        self.http = http or httpx.Client(base_url=base_url, timeout=30, headers={"Authorization": f"Bearer {key}"} if key else {})

    def card(self) -> dict[str, Any]:
        return self.http.get("/.well-known/agent-card.json").json()

    def send(self, data: dict[str, Any]) -> dict[str, Any]:
        body = {"jsonrpc": "2.0", "id": uuid.uuid4().hex, "method": "message/send",
                "params": {"message": {"role": "user", "messageId": uuid.uuid4().hex, "parts": [{"kind": "data", "data": data}]}}}
        resp = self.http.post("/a2a", json=body).json()
        if "error" in resp:
            raise RuntimeError(resp["error"]["message"])
        if "result" not in resp:  # e.g. a 401/503 from the auth layer
            raise RuntimeError(str(resp.get("detail", "unexpected response")))
        return resp["result"]


class RemoteAgent:
    """Drop-in replacement for a local specialist, backed by a remote A2A agent."""

    def __init__(self, client: A2AClient, skill: str) -> None:
        self.client, self.skill = client, skill

    def run(self, task: dict[str, Any], ctx: RunContext) -> AgentResult:
        try:
            result = self.client.send({"skill": self.skill, "customer_id": task["customer_id"]})
            data = result["artifacts"][0]["parts"][0]["data"]
            out = data["agent_result"]
        except Exception as exc:  # network error, auth refusal, malformed reply: fail closed (status != ok routes to a human)
            return AgentResult(f"remote:{self.skill}", {"error": f"remote agent failed: {exc}"}, "error", 1)
        eid = ctx.add_evidence(f"remote:{self.skill}", "a2a:message/send", {"customer_id": task["customer_id"]}, out.get("quarantined", []))
        for f in out.get("findings", []):
            f["evidence"] = eid  # re-anchor remote citations to a local evidence record
        return AgentResult(f"remote:{self.skill}", out, data.get("status", "ok"), 1, [eid])
