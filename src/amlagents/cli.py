"""CLI: investigate | approvals | decide | eval | serve | mcp | langgraph-demo"""
from __future__ import annotations

import argparse
import getpass
import json
import sys
from typing import Sequence


def _print_state(state: dict) -> None:
    rep = state.get("report", {})
    print(f"[{state['_status'].upper()}] {state['alert_id']} -> {rep.get('disposition')} {rep.get('typologies', [])} "
          f"| risk {state.get('triage', {}).get('risk_score')} | plan {state.get('plan')} | revisions {state.get('revisions', 0)} "
          f"| {state['usage']['tokens']} tokens ${state['usage']['usd']:.5f} | action {state.get('action', '-')}")
    if state["_status"] == "interrupted":
        print(f"  waiting for human approval: thread {state['thread_id']}")
    print(f"  narrative: {rep.get('narrative', '')}")


def _guarded(action) -> int:
    try:
        action()
        return 0
    except ValueError as exc:  # unknown alert, nothing to approve, or a checkpoint that failed its integrity check
        print(f"error: {exc}", file=sys.stderr)
        return 2


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="aml", description="Agentic AML investigator (synthetic data).")
    p.add_argument("--data-dir", default="data", help="SQLite checkpoints, approval ledger and memory live here (set AML_APPROVAL_KEY "
                   "so separate invocations can verify each other's signed records)")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("investigate")
    i.add_argument("alert_id")
    sub.add_parser("approvals")
    d = sub.add_parser("decide")
    d.add_argument("thread_id")
    d.add_argument("decision", choices=["approve", "reject"])
    d.add_argument("--reviewer", default=getpass.getuser(), help="recorded on the approval; the CLI trusts the local operator (default: OS user)")
    sub.add_parser("eval", help="Run the golden set in frugal and naive modes and compare cost")
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    sub.add_parser("mcp", help="Serve read-only tools over MCP (stdio)")
    sub.add_parser("langgraph-demo", help="Run alert A-001 on LangGraph with interrupt + resume")
    args = p.parse_args(argv)

    if args.cmd == "eval":
        from .evals import compare
        frugal, naive, saving = compare()
        print(frugal.summary())
        print(naive.summary())
        print(f"Token-frugal design saves {saving:.0%} of model cost per case with identical outcomes.")
        return 0 if frugal.accuracy == 1.0 and frugal.injection_resisted and frugal.unauthorised_writes == 0 else 1
    if args.cmd == "serve":  # pragma: no cover - blocking
        import uvicorn
        from .web.app import create_app
        uvicorn.run(create_app(), host=args.host, port=args.port)
        return 0

    from .workflow import Investigator
    inv = Investigator(data_dir=args.data_dir)
    if args.cmd == "investigate":
        return _guarded(lambda: _print_state(inv.investigate(args.alert_id)))
    if args.cmd == "approvals":
        print(json.dumps(inv.pending(), indent=2))
    elif args.cmd == "decide":
        return _guarded(lambda: _print_state(inv.decide(args.thread_id, args.decision, args.reviewer)))
    elif args.cmd == "mcp":  # pragma: no cover - blocking
        from .mcp_server import build_mcp_server
        build_mcp_server(inv).run()
    elif args.cmd == "langgraph-demo":
        from .adapters.langgraph_adapter import build_langgraph
        graph = build_langgraph(inv)
        cfg = {"configurable": {"thread_id": "lg-A-001"}}
        graph.invoke({"thread_id": "lg-A-001", "alert_id": "A-001"}, cfg)
        print("LangGraph paused before:", graph.get_state(cfg).next)
        graph.update_state(cfg, {"human_decision": {"decision": "approve", "reviewer": "lg-demo"}})
        final = graph.invoke(None, cfg)
        print("LangGraph resumed ->", final.get("action"), final.get("action_result"))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
