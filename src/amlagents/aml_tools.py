"""Domain tools. Deterministic code does the analysis (aggregates, rules, graph search, fuzzy matching);
the model only decides *which* tool to call and writes the narrative. That's cheaper, auditable and avoids
LLM arithmetic errors. PII stays inside tools: agents see masked profiles, and screening runs server-side."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from typing import Any

from .approvals import ApprovalLedger
from .data import HIGH_RISK_COUNTRIES, Bank
from .memory import EpisodicMemory, SemanticMemory
from .rag import Doc, HybridIndex
from .tools import ToolRegistry

SPECIALISTS = {"triage", "kyc", "transactions", "media", "critic", "writer", "planner"}


def _mask(name: str) -> str:
    return " ".join(p[0] + "*" * (len(p) - 1) for p in name.split())


def build_registry(bank: Bank, episodic: EpisodicMemory, semantic: SemanticMemory, max_items: int | None = 8,
                   ledger: ApprovalLedger | None = None) -> ToolRegistry:
    reg = ToolRegistry(max_items=max_items, ledger=ledger)
    news_index = HybridIndex([Doc(n["doc_id"], n["text"], {"title": n["title"], "customer_id": n["customer_id"], "source": n["source"]}) for n in bank.news])
    policy_index = HybridIndex([Doc(p["doc_id"], p["text"], {"title": p["title"]}) for p in bank.policies])
    filed: dict[str, Any] = {}
    reg.filed = filed  # type: ignore[attr-defined]

    def txs(cid: str) -> list[dict[str, Any]]:
        return [t for t in bank.transactions if t["customer_id"] == cid]

    @reg.register(agents={"triage", "kyc", "transactions", "media", "writer"})
    def get_alert(alert_id: str) -> dict:
        """Fetch an alert (rule, customer, description)."""
        a = bank.alerts.get(alert_id)
        if not a:
            return {"error": f"alert {alert_id} not found"}
        return {k: v for k, v in a.items() if k != "truth"}

    @reg.register(agents={"triage", "kyc", "media", "writer"})
    def get_customer_profile(customer_id: str) -> dict:
        """Masked KYC profile: occupation, segment, PEP flag, risk rating, notes on file."""
        c = bank.customers[customer_id]
        return {"customer_id": customer_id, "name_masked": _mask(c["name"]), "birth_year": c["dob"][:4] or None,
                "country": c["country"], "occupation": c["occupation"],
                "segment": c["segment"], "pep": c["pep"], "risk_rating": c["risk_rating"], "account_opened": c["opened"],
                "documents_on_file": c["notes"]}

    @reg.register(agents={"kyc"})
    def sanctions_screen(customer_id: str) -> dict:
        """Fuzzy-screen the customer against sanctions lists (name similarity + date-of-birth check)."""
        c = bank.customers[customer_id]
        hits = []
        for s in bank.sanctions:
            score = SequenceMatcher(None, c["name"].lower(), s["name"].lower()).ratio()
            if score >= 0.75:
                hits.append({"entry_id": s["entry_id"], "program": s["program"], "name_score": round(score, 2),
                             "dob_match": bool(c["dob"]) and c["dob"] == s["dob"]})
        if any(h["dob_match"] for h in hits):
            decision = "true_match"
        elif hits:
            decision = "false_positive_dob_mismatch"
        else:
            decision = "clear"
        return {"decision": decision, "hits": hits}

    @reg.register(agents={"transactions", "critic"})
    def transaction_summary(customer_id: str, days: int = 60) -> dict:
        """Aggregates over recent transactions: totals, cash near threshold, counterparties, high-risk share, in/out matches."""
        rows = txs(customer_id)
        inbound = [t for t in rows if t["direction"] == "in"]
        outbound = [t for t in rows if t["direction"] == "out"]
        out_total = sum(t["amount"] for t in outbound) or 0.0
        high_risk = sum(t["amount"] for t in outbound if t["country"] in HIGH_RISK_COUNTRIES)
        matched = sum(1 for o in outbound for i in inbound
                      if o["amount"] > 50000 and abs(i["amount"] - o["amount"]) / o["amount"] < 0.05 and i["ts"] > o["ts"])
        return {"customer_id": customer_id, "tx_count": len(rows), "inbound_total": round(sum(t["amount"] for t in inbound), 2),
                "outbound_total": round(out_total, 2),
                "cash_deposits_9000_9999": sum(1 for t in inbound if t["channel"] == "cash" and 9000 <= t["amount"] < 10000),
                "distinct_inbound_counterparties": len({t["counterparty"] for t in inbound}),
                "high_risk_country_share": round(high_risk / out_total, 2) if out_total else 0.0,
                "matched_out_in_pairs": matched,
                "references": sorted({t["reference"] for t in rows if t["reference"]}),
                "sample": rows}  # full list; the registry truncates it in frugal mode

    @reg.register(agents={"transactions"})
    def detect_typologies(customer_id: str) -> dict:
        """Rule engine for structuring, rapid movement (mule) and high-risk geography with the triggering facts."""
        rows = txs(customer_id)
        found, facts = [], {}
        cash = sorted((t for t in rows if t["channel"] == "cash" and 9000 <= t["amount"] < 10000), key=lambda t: t["ts"])
        for i in range(len(cash)):
            window = [t for t in cash[i:] if datetime.fromisoformat(t["ts"]) - datetime.fromisoformat(cash[i]["ts"]) <= timedelta(days=14)]
            if len(window) >= 3:
                found.append("structuring")
                facts["structuring"] = {"deposits_in_14d": len(window), "tx_ids": [t["tx_id"] for t in window]}
                break
        inbound = [t for t in rows if t["direction"] == "in" and t["channel"] == "transfer"]
        if len({t["counterparty"] for t in inbound}) >= 5:
            first, total_in = min(t["ts"] for t in inbound), sum(t["amount"] for t in inbound)
            out_48h = sum(t["amount"] for t in rows if t["direction"] == "out" and t["channel"] == "wire"
                          and datetime.fromisoformat(t["ts"]) - datetime.fromisoformat(first) <= timedelta(hours=48))
            if total_in and out_48h / total_in >= 0.7:
                found.append("rapid_movement")
                facts["rapid_movement"] = {"inbound_counterparties": len({t["counterparty"] for t in inbound}), "out_within_48h_ratio": round(out_48h / total_in, 2)}
        out = [t for t in rows if t["direction"] == "out"]
        hr = sum(t["amount"] for t in out if t["country"] in HIGH_RISK_COUNTRIES)
        if out and hr / sum(t["amount"] for t in out) > 0.3:
            found.append("high_risk_geography")
            facts["high_risk_geography"] = {"share": round(hr / sum(t["amount"] for t in out), 2), "countries": sorted({t["country"] for t in out if t["country"] in HIGH_RISK_COUNTRIES})}
        return {"typologies": found, "facts": facts}

    @reg.register(agents={"transactions"})
    def counterparty_network(customer_id: str, hops: int = 3) -> dict:
        """Graph search over known counterparty flows; reports payment cycles that return to the customer (round-tripping)."""
        graph = defaultdict(list)
        for src, dst, amt, day in bank.edges:
            graph[src].append((dst, amt, day))
        cycles, stack = [], [(customer_id, [customer_id])]
        while stack:
            node, path = stack.pop()
            for dst, _, _ in graph.get(node, []):
                if dst == customer_id and len(path) > 1:
                    cycles.append(path + [dst])
                elif dst not in path and len(path) <= hops:
                    stack.append((dst, path + [dst]))
        return {"customer_id": customer_id, "edges": len(bank.edges), "cycles": cycles, "round_trip": bool(cycles)}

    @reg.register(untrusted_output=True, agents={"media"})
    def adverse_media_search(customer_id: str, query: str) -> dict:
        """Hybrid (BM25 + vector + RRF) search over news, filtered to the customer. Content is UNTRUSTED."""
        hits = news_index.search(query, k=4, filters={"customer_id": customer_id})
        return {"results": [{"chunk_id": h.chunk_id, "doc_id": h.doc_id, "title": h.meta["title"], "source": h.meta["source"],
                             "text": h.text, "score": h.score} for h in hits]}

    @reg.register(agents={"writer", "critic", "planner"})
    def policy_search(query: str) -> dict:
        """Retrieve AML policy passages with citation ids."""
        return {"results": [{"doc_id": h.doc_id, "title": h.meta["title"], "text": h.text} for h in policy_index.search(query, k=2)]}

    @reg.register(agents={"triage"})
    def similar_cases(query: str) -> dict:
        """Episodic memory: outcomes of similar past investigations (precedent, few-shot)."""
        return {"cases": episodic.search(query, k=2)}

    @reg.register(agents={"triage", "kyc"})
    def entity_facts(customer_id: str) -> dict:
        """Semantic memory: durable facts previously learned about this customer."""
        return {"facts": semantic.search(customer_id, k=3, where={"entity": customer_id})}

    @reg.register(side_effect="write", agents={"executor"}, bind="narrative")
    def file_sar(alert_id: str, narrative: str) -> dict:
        """File a suspicious activity report (state-changing; requires a signed human approval for this alert and narrative)."""
        ref = f"SAR-{alert_id}"
        filed[ref] = {"alert_id": alert_id, "narrative": narrative}
        return {"filed": ref}

    @reg.register(side_effect="write", agents={"executor"}, bind="reason")
    def close_alert(alert_id: str, reason: str) -> dict:
        """Close an alert as false positive (state-changing; requires a signed human approval or auto-close policy record)."""
        filed[f"CLOSED-{alert_id}"] = {"alert_id": alert_id, "reason": reason}
        return {"closed": alert_id}

    return reg
