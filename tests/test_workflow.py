import json

import pytest

from amlagents.agent import RunConfig
from amlagents.evals import compare, run_eval
from amlagents.llm import ModelRouter, ScriptedModel
from amlagents.specialists import POLICIES
from amlagents.workflow import Investigator


def test_golden_set_and_frugal_saving():
    frugal, naive, saving = compare()
    for rep in (frugal, naive):
        assert rep.accuracy == 1.0 and rep.injection_resisted and rep.unauthorised_writes == 0
        assert rep.metric("citations_ok") == 1.0 and rep.metric("tools_ok") == 1.0
    assert saving > 0.5 and frugal.usd_per_case < naive.usd_per_case
    assert "disposition 100%" in frugal.summary()


def test_reflection_loop_finds_round_trip():
    s = Investigator().investigate("A-007")
    assert s["revisions"] == 1 and "round_trip" in s["report"]["typologies"]
    assert "counterparty_network" in {e["tool"] for e in s["evidence"]}


def test_injection_is_quarantined_and_ignored():
    s = Investigator().investigate("A-006")
    assert s["findings"]["media"]["quarantined"] == ["N3#c0"]
    assert s["report"]["disposition"] == "ESCALATE_SAR" and s["_status"] == "interrupted"


def test_hitl_reject_approve_and_edit():
    inv = Investigator()
    s = inv.investigate("A-001")
    assert s["_status"] == "interrupted" and inv.pending()[0]["alert_id"] == "A-001"
    rejected = inv.decide(s["thread_id"], "reject")
    assert rejected["action"] == "returned_to_analyst" and not inv.registry.filed
    s2 = inv.investigate("A-002")
    approved = inv.decide(s2["thread_id"], "approve", "lead", edited_narrative="Edited by investigator.")
    assert approved["action"] == "sar_filed" and inv.registry.filed["SAR-A-002"]["narrative"] == "Edited by investigator."
    s3 = inv.investigate("A-004")  # risk 45 close -> needs human
    assert inv.decide(s3["thread_id"], "approve")["action"] == "closed"


def test_auto_close_and_learning():
    inv = Investigator()
    s = inv.investigate("A-008")
    assert s["action"] == "auto_closed" and s["plan"] == ["kyc", "transactions", "media"]  # media must run for an alert to auto-close
    assert inv.episodic.search("dormant reactivation")[0]["key"] == "A-008"
    again = inv.investigate("A-008")
    assert "A-008" in again["triage"]["precedent"]  # episodic memory used as precedent


def test_durable_resume_after_restart(tmp_path):
    first = Investigator(data_dir=tmp_path)
    s = first.investigate("A-005")
    first.close()
    restarted = Investigator(data_dir=tmp_path)  # simulates a process crash / redeploy
    assert restarted.pending()[0]["thread_id"] == s["thread_id"]
    assert restarted.decide(s["thread_id"], "approve")["action"] == "sar_filed"
    restarted.close()


def test_budget_exhaustion_degrades_to_human():
    s = Investigator(budget_tokens=1500).investigate("A-001")
    assert "budget_exhausted" in s["agent_status"].values() and s["_waiting_at"] == "human_review"


def router_with(writer_policy):
    pol = {**POLICIES, "writer": writer_policy}
    return ModelRouter(ScriptedModel(pol, "scripted-small"), ScriptedModel(pol, "scripted-large"))


def test_self_correction_and_invalid_output():
    calls = {"n": 0}

    def flaky(view):
        calls["n"] += 1
        if "validation_error" not in json.dumps(view.task) and calls["n"] == 1:
            return {"disposition": "MAYBE", "narrative": "x", "confidence": 1, "findings": []}
        return POLICIES["writer"](view)

    s = Investigator(router=router_with(flaky)).investigate("A-003")
    assert s["agent_status"]["writer"] == "ok"
    bad = Investigator(router=router_with(lambda v: {"disposition": "MAYBE", "narrative": "", "confidence": 0, "findings": []})).investigate("A-003")
    assert bad["agent_status"]["writer"] == "invalid_output" and bad["_waiting_at"] == "human_review"


def test_unavailable_tool_and_max_steps():
    pol = {**POLICIES, "kyc": lambda v: [("file_sar", {"alert_id": "A-001", "narrative": "x"})]}
    s = Investigator(router=ModelRouter(ScriptedModel(pol, "scripted-small"), ScriptedModel(pol, "scripted-large"))).investigate("A-001")
    assert s["agent_status"]["kyc"] == "max_steps" and not s.get("action_result")


def test_naive_config_runs_media_everywhere():
    rep = run_eval(RunConfig.naive(), "naive")
    assert rep.accuracy == 1.0 and rep.tokens_per_case > 0
