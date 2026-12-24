"""The same investigation graph on LangGraph: identical node functions, LangGraph's checkpointer and interrupt.
Shows the core engine maps 1:1 onto a mainstream framework."""
from __future__ import annotations

from typing import Any, TypedDict


class InvestigationState(TypedDict, total=False):
    thread_id: str
    alert_id: str
    triage: dict
    plan: list
    plan_rationale: str
    findings: dict
    critic: dict
    revisions: int
    report: dict
    agent_status: dict
    evidence: list
    usage: dict
    action: str
    action_result: dict
    approval_id: Any
    human_decision: dict
    learned: bool


def build_langgraph(inv: Any):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(InvestigationState)
    for name in ["triage", "plan", "specialists", "critic", "rework", "write", "auto_close", "human_review", "execute", "learn"]:
        g.add_node(name, getattr(inv, f"n_{name}") if name != "specialists" else (lambda s: inv.n_specialists(s)))
    g.add_edge(START, "triage")
    g.add_edge("triage", "plan")
    g.add_edge("plan", "specialists")
    g.add_edge("specialists", "critic")
    g.add_conditional_edges("critic", inv.r_after_critic, {"rework": "rework", "write": "write"})
    g.add_edge("rework", "critic")
    g.add_conditional_edges("write", inv.r_decide, {"auto_close": "auto_close", "human_review": "human_review"})
    g.add_edge("auto_close", "learn")
    g.add_edge("human_review", "execute")
    g.add_edge("execute", "learn")
    g.add_edge("learn", END)
    return g.compile(checkpointer=InMemorySaver(), interrupt_before=["human_review"])
