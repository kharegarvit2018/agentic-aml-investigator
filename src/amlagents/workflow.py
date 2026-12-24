"""The investigation workflow, composed from the patterns above:

triage → plan (supervisor, plan-and-execute) → specialists in parallel (fan-out/fan-in, optional remote A2A agent)
→ critic (reflection) ↺ targeted rework → writer (large model) → route
→ auto-close (policy) | human approval (interrupt, durable) → execute write tool → learn (episodic + semantic memory).
"""
from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .agent import Agent, AgentResult, Evidence, RunConfig, RunContext
from .aml_tools import build_registry
from .data import Bank, build_bank
from .graph import END, Checkpointer, Graph, Runner
from .llm import ModelRouter, ResponseCache, TokenBudget, router_from_env
from .memory import EpisodicMemory, SemanticMemory
from .observability import Tracer
from .specialists import POLICIES, build_agents


class Investigator:
    def __init__(self, data_dir: str | Path | None = None, config: RunConfig | None = None, router: ModelRouter | None = None,
                 bank: Bank | None = None, remote_agents: dict[str, Any] | None = None, budget_tokens: int = 60_000) -> None:
        self.config = config or RunConfig()
        db = lambda name: ":memory:" if data_dir is None else Path(data_dir) / name  # noqa: E731
        self.bank = bank or build_bank()
        self.episodic, self.semantic = EpisodicMemory(db("memory.sqlite")), SemanticMemory(db("memory.sqlite"))
        self.registry = build_registry(self.bank, self.episodic, self.semantic, self.config.max_items)
        self.router = router or router_from_env(POLICIES)
        self.router.routing = self.config.routing
        self.cache = ResponseCache() if self.config.cache else None
        self.agents: dict[str, Agent] = build_agents()
        self.remote_agents = remote_agents or {}
        self.budget_tokens = budget_tokens
        self.tracer = Tracer()
        self.checkpointer = Checkpointer(db("checkpoints.sqlite"))
        self.runner: Runner = self._build_graph().compile(self.checkpointer, interrupt_before={"human_review"})
        self._ctx: dict[str, RunContext] = {}

    # ---- context per thread ---------------------------------------------------------------
    def ctx(self, state: dict[str, Any]) -> RunContext:
        tid = state["thread_id"]
        if tid not in self._ctx:
            c = RunContext(self.registry, self.router, TokenBudget(self.budget_tokens), self.tracer, self.config, self.cache)
            c.evidence = [Evidence(**e) for e in state.get("evidence", [])]
            self._ctx[tid] = c
        return self._ctx[tid]

    def _run_agent(self, name: str, task: dict[str, Any], state: dict[str, Any]) -> AgentResult:
        if name in self.remote_agents:
            return self.remote_agents[name].run(task, self.ctx(state))
        return self.agents[name].run(task, self.ctx(state))

    def _snapshot(self, state: dict[str, Any], **updates: Any) -> dict[str, Any]:
        c = self.ctx(state)
        statuses = {**state.get("agent_status", {}), **updates.pop("_status", {})}
        return {**updates, "agent_status": statuses, "evidence": [asdict(e) for e in c.evidence],
                "usage": {"tokens": c.budget.tokens, "usd": round(c.budget.usd, 6), "by_model": c.budget.by_model}}

    # ---- nodes ----------------------------------------------------------------------------
    def n_triage(self, s):
        r = self._run_agent("triage", {"alert_id": s["alert_id"]}, s)
        return self._snapshot(s, triage=r.output, _status={"triage": r.status})

    def n_plan(self, s):
        if s["agent_status"].get("triage") != "ok":
            return self._snapshot(s, plan=[])
        r = self._run_agent("planner", {"triage": s["triage"], "adaptive": self.config.adaptive_plan}, s)
        return self._snapshot(s, plan=r.output.get("plan", []), plan_rationale=r.output.get("rationale", ""), _status={"planner": r.status})

    def _task(self, s, feedback=None):
        return {"alert_id": s["alert_id"], "customer_id": s["triage"].get("customer_id"), "triage": s["triage"], "feedback": feedback}

    def n_specialists(self, s, names=None, feedback=None):
        names = names or s.get("plan", [])
        with ThreadPoolExecutor(max_workers=max(len(names), 1)) as pool:  # fan-out / fan-in
            results = dict(zip(names, pool.map(lambda n: self._run_agent(n, self._task(s, feedback), s), names)))
        findings = {**s.get("findings", {}), **{n: r.output for n, r in results.items()}}
        return self._snapshot(s, findings=findings, _status={n: r.status for n, r in results.items()})

    def n_critic(self, s):
        task = {"customer_id": s["triage"].get("customer_id"), "findings": s.get("findings", {}),
                "evidence_ids": [e["id"] for e in s.get("evidence", [])]}
        r = self._run_agent("critic", task, s)
        return self._snapshot(s, critic=r.output, revisions=s.get("revisions", 0), _status={"critic": r.status})

    def n_rework(self, s):
        out = self.n_specialists(s, names=s["critic"].get("gaps", []), feedback=s["critic"].get("feedback"))
        return {**out, "revisions": s.get("revisions", 0) + 1}

    def n_write(self, s):
        r = self._run_agent("writer", {"alert_id": s["alert_id"], "customer_id": s["triage"].get("customer_id"),
                                       "findings": s.get("findings", {}), "critic": s.get("critic", {})}, s)
        return self._snapshot(s, report=r.output, _status={"writer": r.status})

    def n_auto_close(self, s):
        res = self.registry.call("close_alert", {"alert_id": s["alert_id"], "reason": "auto-closed: low risk, explained by documents"},
                                 agent="executor", approval_id="policy:auto-close")
        return {"action": "auto_closed", "action_result": res}

    def n_human_review(self, s):
        d = s.get("human_decision") or {}
        if d.get("decision") == "approve":
            return {"approval_id": f"human:{d.get('reviewer', 'analyst')}:{uuid.uuid4().hex[:8]}"}
        return {"action": "returned_to_analyst", "approval_id": None}

    def n_execute(self, s):
        if not s.get("approval_id"):
            return {}
        report = s.get("report", {})
        narrative = (s.get("human_decision") or {}).get("edited_narrative") or report.get("narrative", "")
        if report.get("disposition") == "ESCALATE_SAR":
            res = self.registry.call("file_sar", {"alert_id": s["alert_id"], "narrative": narrative}, agent="executor", approval_id=s["approval_id"])
            return {"action": "sar_filed", "action_result": res}
        if report.get("disposition") == "CLOSE_FALSE_POSITIVE":
            res = self.registry.call("close_alert", {"alert_id": s["alert_id"], "reason": "closed after human review"},
                                     agent="executor", approval_id=s["approval_id"])
            return {"action": "closed", "action_result": res}
        return {"action": "info_requested"}

    def n_learn(self, s):
        report = s.get("report", {})
        if report.get("disposition"):
            alert = self.bank.alerts[s["alert_id"]]
            self.episodic.record(s["alert_id"], f"{alert['rule']} {alert['description']} -> {report['disposition']} {report.get('typologies')}",
                                 report["disposition"], report.get("typologies", []))
            self.semantic.remember(s["triage"].get("customer_id", ""), f"{s['alert_id']}: {report['disposition']} ({', '.join(report.get('typologies', [])) or 'no typology'})")
        self._ctx.pop(s["thread_id"], None)
        return {"learned": True}

    # ---- routing --------------------------------------------------------------------------
    def r_after_critic(self, s):
        if not s["critic"].get("approved", True) and s.get("revisions", 0) < self.config.max_revisions:
            return "rework"
        return "write"

    def r_decide(self, s):
        if any(v == "budget_exhausted" for v in s.get("agent_status", {}).values()) or not s.get("report", {}).get("disposition"):
            return "human_review"  # graceful degradation
        if s["report"]["disposition"] == "CLOSE_FALSE_POSITIVE" and s["triage"].get("risk_score", 100) < self.config.auto_close_below_risk:
            return "auto_close"
        return "human_review"

    def _build_graph(self) -> Graph:
        g = Graph()
        for name, fn in [("triage", self.n_triage), ("plan", self.n_plan), ("specialists", self.n_specialists), ("critic", self.n_critic),
                         ("rework", self.n_rework), ("write", self.n_write), ("auto_close", self.n_auto_close),
                         ("human_review", self.n_human_review), ("execute", self.n_execute), ("learn", self.n_learn)]:
            g.add_node(name, fn)
        g.entry = "triage"
        g.add_edge("triage", "plan").add_edge("plan", "specialists").add_edge("specialists", "critic")
        g.add_router("critic", self.r_after_critic).add_edge("rework", "critic")
        g.add_router("write", self.r_decide)
        g.add_edge("auto_close", "learn").add_edge("human_review", "execute").add_edge("execute", "learn").add_edge("learn", END)
        return g

    # ---- public API ------------------------------------------------------------------------
    def investigate(self, alert_id: str, thread_id: str | None = None) -> dict[str, Any]:
        tid = thread_id or f"{alert_id}-{uuid.uuid4().hex[:6]}"
        with self.tracer.span("investigation", alert_id=alert_id, thread_id=tid):
            return self.runner.invoke({"thread_id": tid, "alert_id": alert_id}, tid)

    def decide(self, thread_id: str, decision: str, reviewer: str = "analyst", edited_narrative: str | None = None) -> dict[str, Any]:
        return self.runner.resume(thread_id, {"human_decision": {"decision": decision, "reviewer": reviewer, "edited_narrative": edited_narrative}})

    def close(self) -> None:
        for conn in (self.checkpointer.conn, self.episodic.conn, self.semantic.conn):
            conn.close()

    def pending(self) -> list[dict[str, Any]]:
        return [{"thread_id": t, "alert_id": s["alert_id"], "disposition": s.get("report", {}).get("disposition"),
                 "risk_score": s.get("triage", {}).get("risk_score"), "narrative": s.get("report", {}).get("narrative", "")}
                for t, _, s in self.checkpointer.interrupted()]
