"""The investigation workflow, composed from the patterns above:

triage → plan (supervisor, plan-and-execute) → specialists in parallel (fan-out/fan-in, optional remote A2A agent)
→ critic (reflection) ↺ targeted rework → writer (large model) → route
→ auto-close (policy decision record) | human approval (interrupt, durable, signed approval record)
→ execute write tool (ledger-verified) → learn (episodic + semantic memory, only for outcomes a human or policy confirmed).

Routing is fail-closed: anything that is not a clean, complete run of every safety-relevant agent goes to a human.
"""
from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .agent import Agent, AgentResult, Evidence, RunConfig, RunContext
from .approvals import ApprovalLedger
from .aml_tools import build_registry
from .data import Bank, build_bank
from .graph import END, Checkpointer, Graph, Runner
from .llm import ModelRouter, ResponseCache, TokenBudget, router_from_env
from .memory import EpisodicMemory, SemanticMemory
from .observability import Tracer
from .security import clean_name, resolve_key
from .specialists import POLICIES, build_agents
from .tools import ToolError

AUTO_CLOSE_REASON = "auto-closed: low risk, explained by documents"
HUMAN_CLOSE_REASON = "closed after human review"
MAX_NARRATIVE = 20_000
# Every one of these must have finished cleanly (status "ok", no failed tool call) before an alert may auto-close.
SAFETY_AGENTS = ("triage", "planner", "kyc", "transactions", "media", "critic", "writer")
LEARNED_ACTIONS = {"auto_closed", "sar_filed", "closed", "info_requested"}


class Investigator:
    def __init__(self, data_dir: str | Path | None = None, config: RunConfig | None = None, router: ModelRouter | None = None,
                 bank: Bank | None = None, remote_agents: dict[str, Any] | None = None, budget_tokens: int = 60_000,
                 approval_key: bytes | str | None = None) -> None:
        self.config = config or RunConfig()
        key = resolve_key(approval_key)
        db = lambda name: ":memory:" if data_dir is None else Path(data_dir) / name  # noqa: E731
        self.bank = bank or build_bank()
        self.episodic, self.semantic = EpisodicMemory(db("memory.sqlite")), SemanticMemory(db("memory.sqlite"))
        self.ledger = ApprovalLedger(db("approvals.sqlite"), key)
        self.registry = build_registry(self.bank, self.episodic, self.semantic, self.config.max_items, self.ledger)
        self.router = router or router_from_env(POLICIES)
        self.router.routing = self.config.routing
        self.cache = ResponseCache() if self.config.cache else None
        self.agents: dict[str, Agent] = build_agents()
        self.remote_agents = remote_agents or {}
        self.budget_tokens = budget_tokens
        self.tracer = Tracer()
        self.checkpointer = Checkpointer(db("checkpoints.sqlite"), key)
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
        return self._snapshot(s, triage=r.output, _status={"triage": r.final_status})

    def n_plan(self, s):
        if s["agent_status"].get("triage") != "ok":
            return self._snapshot(s, plan=[])
        r = self._run_agent("planner", {"triage": s["triage"], "adaptive": self.config.adaptive_plan,
                                        "auto_close_below_risk": self.config.auto_close_below_risk}, s)
        return self._snapshot(s, plan=r.output.get("plan", []), plan_rationale=r.output.get("rationale", ""), _status={"planner": r.final_status})

    def _task(self, s, feedback=None):
        return {"alert_id": s["alert_id"], "customer_id": s["triage"].get("customer_id"), "triage": s["triage"], "feedback": feedback}

    def n_specialists(self, s, names=None, feedback=None):
        names = names or s.get("plan", [])
        with ThreadPoolExecutor(max_workers=max(len(names), 1)) as pool:  # fan-out / fan-in
            results = dict(zip(names, pool.map(lambda n: self._run_agent(n, self._task(s, feedback), s), names)))
        findings = {**s.get("findings", {}), **{n: r.output for n, r in results.items()}}
        return self._snapshot(s, findings=findings, _status={n: r.final_status for n, r in results.items()})

    def n_critic(self, s):
        task = {"customer_id": s["triage"].get("customer_id"), "findings": s.get("findings", {}),
                "evidence_ids": [e["id"] for e in s.get("evidence", [])]}
        r = self._run_agent("critic", task, s)
        return self._snapshot(s, critic=r.output, revisions=s.get("revisions", 0), _status={"critic": r.final_status})

    def n_rework(self, s):
        out = self.n_specialists(s, names=s["critic"].get("gaps", []), feedback=s["critic"].get("feedback"))
        return {**out, "revisions": s.get("revisions", 0) + 1}

    def n_write(self, s):
        r = self._run_agent("writer", {"alert_id": s["alert_id"], "customer_id": s["triage"].get("customer_id"),
                                       "findings": s.get("findings", {}), "critic": s.get("critic", {})}, s)
        return self._snapshot(s, report=r.output, _status={"writer": r.final_status})

    def _write_plan(self, s) -> tuple[str, dict[str, Any], str] | None:
        """(tool, args, approved content) for the disposition, or None when the disposition has no write action."""
        report, d = s.get("report", {}), s.get("human_decision") or {}
        if report.get("disposition") == "ESCALATE_SAR":
            narrative = d.get("edited_narrative") or report.get("narrative", "")
            return "file_sar", {"alert_id": s["alert_id"], "narrative": narrative}, narrative
        if report.get("disposition") == "CLOSE_FALSE_POSITIVE":
            return "close_alert", {"alert_id": s["alert_id"], "reason": HUMAN_CLOSE_REASON}, HUMAN_CLOSE_REASON
        return None

    def _execute_write(self, tool: str, args: dict[str, Any], approval_id: str, ok_action: str) -> dict[str, Any]:
        try:
            return {"action": ok_action, "action_result": self.registry.call(tool, args, agent="executor", approval_id=approval_id)}
        except ToolError as exc:  # refused by the ledger (or the tool failed): record it, never learn from it
            return {"action": "write_refused", "action_error": str(exc)}

    def n_auto_close(self, s):
        if not self._auto_close_ok(s):  # defence in depth: the node re-checks the routing predicate itself
            return {"action": "returned_to_analyst", "approval_id": None}
        basis = {"policy": "auto-close", "risk_score": s["triage"]["risk_score"], "threshold": self.config.auto_close_below_risk,
                 "agents_ok": list(SAFETY_AGENTS), "adverse_media": False, "sanctions": s["findings"]["kyc"].get("sanctions")}
        token = self.ledger.issue_policy(s["alert_id"], "close_alert", AUTO_CLOSE_REASON, "auto-close", basis)
        return self._execute_write("close_alert", {"alert_id": s["alert_id"], "reason": AUTO_CLOSE_REASON}, token, "auto_closed")

    def n_human_review(self, s):
        d = s.get("human_decision") or {}
        if d.get("decision") != "approve":
            return {"action": "returned_to_analyst", "approval_id": None}
        plan = self._write_plan(s)
        if plan is None:
            return {"action": "info_requested", "approval_id": None}
        tool, _, content = plan
        return {"approval_id": self.ledger.issue_human(s["alert_id"], tool, content, d.get("reviewer") or "analyst")}

    def n_execute(self, s):
        plan = self._write_plan(s)
        if not s.get("approval_id") or plan is None:
            return {}
        tool, args, _ = plan
        return self._execute_write(tool, args, s["approval_id"], "sar_filed" if tool == "file_sar" else "closed")

    def n_learn(self, s):
        report = s.get("report", {})
        learn = bool(report.get("disposition")) and s.get("action") in LEARNED_ACTIONS  # not after a rejection or refused write
        if learn:
            alert = self.bank.alerts[s["alert_id"]]
            self.episodic.record(s["alert_id"], f"{alert['rule']} {alert['description']} -> {report['disposition']} {report.get('typologies')}",
                                 report["disposition"], report.get("typologies", []))
            self.semantic.remember(s["triage"].get("customer_id", ""), f"{s['alert_id']}: {report['disposition']} ({', '.join(report.get('typologies', [])) or 'no typology'})")
        self._ctx.pop(s["thread_id"], None)
        return {"learned": learn}

    # ---- routing --------------------------------------------------------------------------
    def r_after_critic(self, s):
        if not s["critic"].get("approved", True) and s.get("revisions", 0) < self.config.max_revisions:
            return "rework"
        return "write"

    def _auto_close_ok(self, s) -> bool:
        """Fail-closed predicate. True only for a complete, clean run that supports closing without a human."""
        status, f, report = s.get("agent_status", {}), s.get("findings", {}), s.get("report", {})
        if any(status.get(a) != "ok" for a in SAFETY_AGENTS):  # missing, invalid_output, error, tool_error, budget...
            return False
        if report.get("disposition") != "CLOSE_FALSE_POSITIVE" or report.get("typologies"):
            return False
        if not s.get("triage", {}).get("risk_score", 100) < self.config.auto_close_below_risk:
            return False
        media, kyc = f.get("media", {}), f.get("kyc", {})
        if media.get("adverse_media") is not False or media.get("quarantined"):  # media must have RUN and found nothing
            return False
        if kyc.get("sanctions") == "true_match" or kyc.get("pep"):
            return False
        return s.get("critic", {}).get("approved") is True

    def r_decide(self, s):
        return "auto_close" if self._auto_close_ok(s) else "human_review"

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
        if alert_id not in self.bank.alerts:
            raise ValueError(f"unknown alert '{alert_id}'")
        tid = thread_id or f"{alert_id}-{uuid.uuid4().hex[:6]}"
        with self.tracer.span("investigation", alert_id=alert_id, thread_id=tid):
            return self.runner.invoke({"thread_id": tid, "alert_id": alert_id}, tid)

    def decide(self, thread_id: str, decision: str, reviewer: str = "analyst", edited_narrative: str | None = None) -> dict[str, Any]:
        """`reviewer` must already be an authenticated identity (the web layer takes it from the API key)."""
        if edited_narrative is not None and (not isinstance(edited_narrative, str) or len(edited_narrative) > MAX_NARRATIVE):
            raise ValueError(f"edited_narrative must be a string of at most {MAX_NARRATIVE} characters")
        return self.runner.resume(thread_id, {"human_decision": {"decision": decision, "reviewer": clean_name(reviewer),
                                                                  "edited_narrative": edited_narrative}})

    def close(self) -> None:
        for conn in (self.checkpointer.conn, self.episodic.conn, self.semantic.conn, self.ledger.conn):
            conn.close()

    def pending(self) -> list[dict[str, Any]]:
        return [{"thread_id": t, "alert_id": s["alert_id"], "disposition": s.get("report", {}).get("disposition"),
                 "risk_score": s.get("triage", {}).get("risk_score"), "narrative": s.get("report", {}).get("narrative", "")}
                for t, _, s in self.checkpointer.interrupted()]
