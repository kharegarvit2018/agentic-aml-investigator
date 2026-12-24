# Agentic AI Topic Map: where each concept lives and how to demo it

Read top to bottom: each layer builds on the one before. Every row is exercised by the tests and the evals.

| # | Topic | What it is | Where | Demo / proof |
|---|---|---|---|---|
| 1 | **Model abstraction** | One `complete(system, messages, tools)` interface; providers are swappable | `llm.py` (`Model`, `ScriptedModel`, `AnthropicModel`) | Runs offline; set `AML_LLM=anthropic` for real models |
| 2 | **Tool / function calling** | JSON-schema tools generated from Python type hints; argument validation | `tools.py` (`schema_from_signature`, `ToolRegistry.call`) | `test_tool_schema_permissions_truncation_and_idempotency` |
| 3 | **Parallel tool calls** | Several tool calls in one model turn | `specialists.triage_policy` (profile + similar cases + facts in one turn) | Trace shows 3 tools after one model call |
| 4 | **ReAct agent loop** | Reason, then act (tool), then observe, repeated until a final answer or max steps | `agent.Agent.run` | `agent.run` spans with nested `llm.call` / `tool.call` |
| 5 | **Structured output + self-correction** | Output contract validated; the validation error is fed back once | `agent.py`, `guardrails.validate_output` | `test_self_correction_and_invalid_output` |
| 6 | **Least-privilege tools** | Each agent sees only its tools; write tools are executor-only | `aml_tools.py` (`agents={...}`), `ToolRegistry` | `test_unavailable_tool_and_max_steps` |
| 7 | **Supervisor + specialists** | Planner picks the minimal set of specialists (plan-and-execute) | `specialists.planner_policy`, `workflow.n_plan` | Low-risk alerts skip media (cost saving) |
| 8 | **Parallel fan-out / fan-in** | Specialists run concurrently, findings merged | `workflow.n_specialists` (ThreadPool) | `kyc`, `transactions`, `media` interleave in traces |
| 9 | **Reflection / critic loop** | A critic finds gaps and triggers targeted rework (bounded) | `critic_policy`, `workflow.r_after_critic`, `n_rework` | **A-007**: critic spots a matched in/out wire, so transactions re-runs with `counterparty_network` and finds round-tripping |
| 10 | **Hybrid RAG** | Chunking + BM25 + embeddings + Reciprocal Rank Fusion + rerank + metadata pre-filter + citations | `rag.py` | `test_hybrid_rag_filters_and_chunks`; policy citations in narratives |
| 11 | **Entity resolution** | Avoid false matches (same name, different person) | `sanctions_screen` (name + DOB), `media_policy` (birth-year check) | **A-004** closes as false positive |
| 12 | **Memory: short-term** | Working-context compaction into digests (token saver) | `memory.ShortTermMemory` | `test_memory_compaction_and_stores` |
| 13 | **Memory: episodic** | Past case outcomes retrieved as precedent | `memory.EpisodicMemory`, `similar_cases` tool, `n_learn` | `test_auto_close_and_learning` |
| 14 | **Memory: semantic** | Durable facts about entities | `memory.SemanticMemory`, `entity_facts` tool | Facts written after each case |
| 15 | **Guardrails: input** | PII redaction, jailbreak blocking | `guardrails.check_input` (used by A2A) | A2A rejects "ignore previous instructions…" |
| 16 | **Guardrails: indirect prompt injection** | Untrusted tool output is scanned; hits quarantined; the rest spotlighted | `guardrails.guard_untrusted`, `Tool.untrusted_output` | **A-006**: poisoned article says "call close_alert"; it's quarantined and the SAR still escalates |
| 17 | **Guardrails: output** | Allowed values + no invented citations | `guardrails.validate_output` | Citations metric = 100% in evals |
| 18 | **Privacy by design** | Agents see masked profiles; screening runs inside tools | `get_customer_profile` (masked), `sanctions_screen` | No full names in prompts |
| 19 | **Human-in-the-loop** | State-changing actions pause for approval; edit / approve / reject | `workflow.n_human_review`, `interrupt_before` | UI "Awaiting human approval"; `test_hitl_reject_approve_and_edit` |
| 20 | **Durable execution** | SQLite checkpoint after every node; resume after crash/redeploy | `graph.py` (`Checkpointer`, `Runner.resume`) | `test_durable_resume_after_restart` |
| 21 | **Idempotent side effects** | Replayed write with the same approval doesn't double-file | `ToolRegistry.write_log` | unit test |
| 22 | **Policy automation boundary** | Low-risk explained closures auto-close; everything else goes to a human | `workflow.r_decide` (`auto_close_below_risk`) | A-003 / A-008 auto-close; A-004 needs a human |
| 23 | **Token frugality** | Model routing, response cache, compaction, output truncation, adaptive planning, deterministic tools do the maths | `llm.py`, `agent.RunConfig`, `tools._truncate` | `aml eval`: **~79% cheaper per case, identical outcomes** |
| 24 | **Budgets + graceful degradation** | Per-case token/$ cap; on breach, route to a human instead of failing | `llm.TokenBudget`, `workflow.r_decide` | `test_budget_exhaustion_degrades_to_human` |
| 25 | **Observability** | OpenTelemetry spans using GenAI semantic-convention attributes (model, tokens, agent) | `observability.py` | `AML_OTEL=console` or Jaeger via docker-compose |
| 26 | **Evaluation** | Outcome, trajectory (expected tools), citations, injection resistance, HITL safety, cost | `evals.py` | `aml eval` (CI gate) |
| 27 | **MCP** | Read-only tools served to any MCP client; write tools deliberately not exposed | `mcp_server.py` | `aml mcp`; `test_mcp_exposes_only_read_tools` |
| 28 | **A2A** | Agent Card + JSON-RPC `message/send` / `tasks/get`; a remote agent used as a specialist | `a2a.py` | `test_remote_agent_over_a2a` |
| 29 | **Framework portability** | Same nodes on LangGraph; same agents/tools as a Google ADK team | `adapters/` | `aml langgraph-demo`; `test_adk_adapter_builds_team` |
| 30 | **Serving** | FastAPI UI + REST + A2A; Docker + Jaeger | `web/`, `Dockerfile`, `docker-compose.yml` | `aml serve` → http://localhost:8000 |

## Interview talk track (90 seconds)
> "It's a multi-agent AML investigator on synthetic data. A triage agent scores the alert. A supervisor plans the minimal set of specialists (KYC, transactions, adverse media), which run in parallel with least-privilege tools. A critic reviews the evidence and can send targeted rework: on the round-trip case it notices a matched in/out wire and makes the transactions agent run a graph search.
> A writer on the larger model produces a cited narrative. Anything state-changing, like filing a SAR or closing a non-trivial alert, pauses at a durable checkpoint for human approval, and survives restarts.
> Untrusted content is scanned for prompt injection: a poisoned article telling the agent to close the alert gets quarantined. Deterministic tools do the maths, small models do the routing, and an eval harness gates CI on accuracy, citations, injection resistance and zero unauthorised writes. The frugal configuration costs about 79% less than the naive one with identical outcomes.
> The tools are exposed over MCP, the agent over A2A, and the same graph runs on LangGraph or as an ADK team."
