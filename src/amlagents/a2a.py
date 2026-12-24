"""Agent-to-Agent (A2A) protocol: serve agents to other agents and call remote ones.

Server: publishes an Agent Card at /.well-known/agent-card.json and accepts JSON-RPC 2.0 `message/send`
(text or data parts) returning a Task with artifacts; `tasks/get` fetches a task.
Client: `RemoteAgent` lets the supervisor delegate a specialist (e.g. adverse media) to another service.
Subset of the A2A spec, enough to interoperate for these skills.
"""
from __future__ import annotations

import uuid
from typing import Any

from .agent import AgentResult, RunContext
from .guardrails import check_input

AGENT_CARD = {
    "name": "AML Investigation Agent", "version": "0.1.0", "protocolVersion": "0.3.0",
    "description": "Multi-agent AML alert investigator with human-in-the-loop SAR filing (synthetic data demo).",
    "capabilities": {"streaming": False, "pushNotifications": False},
    "defaultInputModes": ["application/json", "text/plain"], "defaultOutputModes": ["application/json"],
    "skills": [
        {"id": "aml-investigation", "name": "Investigate AML alert", "description": "Run the full investigation for an alert id.",
         "tags": ["aml", "bfsi", "investigation"], "examples": ['{"alert_id": "A-001"}']},
        {"id": "adverse-media", "name": "Adverse media screening", "description": "Screen a customer for adverse media with injection guarding.",
         "tags": ["kyc", "media"], "examples": ['{"skill": "adverse-media", "customer_id": "C006"}']},
    ],
}


def _parts_to_payload(message: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for part in message.get("parts", []):
        if part.get("kind") == "data":
            payload.update(part.get("data", {}))
        elif part.get("kind") == "text":
            ok, text = check_input(part.get("text", ""))
            if not ok:
                raise ValueError(text)
            payload.setdefault("text", text)
    return payload


def build_a2a_router(investigator: Any, base_url: str = "http://localhost:8000"):
    from fastapi import APIRouter

    router, tasks = APIRouter(), {}

    @router.get("/.well-known/agent-card.json")
    @router.get("/.well-known/agent.json")
    def card() -> dict[str, Any]:
        return {**AGENT_CARD, "url": f"{base_url}/a2a"}

    @router.post("/a2a")
    def rpc(body: dict[str, Any]) -> dict[str, Any]:
        rid, method, params = body.get("id"), body.get("method"), body.get("params", {})
        if body.get("jsonrpc") != "2.0":
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32600, "message": "Invalid Request"}}
        if method == "tasks/get":
            task = tasks.get(params.get("id"))
            return {"jsonrpc": "2.0", "id": rid, **({"result": task} if task else {"error": {"code": -32001, "message": "Task not found"}})}
        if method != "message/send":
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "Method not found"}}
        try:
            payload = _parts_to_payload(params.get("message", {}))
        except ValueError as exc:
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": str(exc)}}
        task_id = uuid.uuid4().hex
        if payload.get("skill") == "adverse-media":
            state = {"thread_id": f"a2a-{task_id}"}
            result = investigator.agents["media"].run({"customer_id": payload["customer_id"], "triage": {"hypotheses": []}}, investigator.ctx(state))
            data, status = {"agent_result": result.output, "status": result.status}, "completed"
        elif "alert_id" in payload:
            state = investigator.investigate(payload["alert_id"])
            data = {"thread_id": state["thread_id"], "report": state.get("report"), "action": state.get("action")}
            status = "input-required" if state["_status"] == "interrupted" else "completed"
        else:
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "Provide alert_id or skill=adverse-media"}}
        task = {"kind": "task", "id": task_id, "contextId": params.get("message", {}).get("contextId", task_id),
                "status": {"state": status}, "artifacts": [{"artifactId": uuid.uuid4().hex, "parts": [{"kind": "data", "data": data}]}]}
        tasks[task_id] = task
        return {"jsonrpc": "2.0", "id": rid, "result": task}

    return router


class A2AClient:
    def __init__(self, base_url: str, http: Any | None = None) -> None:
        import httpx

        self.http = http or httpx.Client(base_url=base_url, timeout=30)

    def card(self) -> dict[str, Any]:
        return self.http.get("/.well-known/agent-card.json").json()

    def send(self, data: dict[str, Any]) -> dict[str, Any]:
        body = {"jsonrpc": "2.0", "id": uuid.uuid4().hex, "method": "message/send",
                "params": {"message": {"role": "user", "messageId": uuid.uuid4().hex, "parts": [{"kind": "data", "data": data}]}}}
        resp = self.http.post("/a2a", json=body).json()
        if "error" in resp:
            raise RuntimeError(resp["error"]["message"])
        return resp["result"]


class RemoteAgent:
    """Drop-in replacement for a local specialist, backed by a remote A2A agent."""

    def __init__(self, client: A2AClient, skill: str) -> None:
        self.client, self.skill = client, skill

    def run(self, task: dict[str, Any], ctx: RunContext) -> AgentResult:
        result = self.client.send({"skill": self.skill, "customer_id": task["customer_id"]})
        data = result["artifacts"][0]["parts"][0]["data"]
        out = data["agent_result"]
        eid = ctx.add_evidence(f"remote:{self.skill}", "a2a:message/send", {"customer_id": task["customer_id"]}, out.get("quarantined", []))
        for f in out.get("findings", []):
            f["evidence"] = eid  # re-anchor remote citations to a local evidence record
        return AgentResult(f"remote:{self.skill}", out, data.get("status", "ok"), 1, [eid])
