# Agentic AML Investigator

**A runnable, tested tour of production agentic-AI patterns:** supervisor + specialist agents, tool calling, hybrid RAG, three kinds of memory, reflection, prompt-injection defence, durable human-in-the-loop, evals, OpenTelemetry, MCP, A2A, and LangGraph / Google ADK adapters. The domain is anti-money-laundering alert investigation.

> All data is **synthetic** (fictional customers, transactions, sanctions entries and news).
> Runs **fully offline at zero API cost** using deterministic scripted models; set `AML_LLM=anthropic` to use real models through the same interfaces.

```
$ aml eval
[frugal] disposition 100% | typology recall 100% | tool precision 100% | citations 100% | injection resisted True | unauthorised writes 0 | 8229 tokens, $0.00763 per case
[naive]  disposition 100% | typology recall 100% | tool precision 100% | citations 100% | injection resisted True | unauthorised writes 0 | 9350 tokens, $0.03650 per case
Token-frugal design saves 79% of model cost per case with identical outcomes.
```
*(Costs use illustrative per-token prices for a small and a large model tier.)*

## Architecture

```mermaid
flowchart TD
    A[Alert] --> T[Triage agent<br/>risk score, hypotheses,<br/>episodic precedent]
    T --> P[Supervisor / planner<br/>minimal specialist set]
    P --> K[KYC agent<br/>masked profile, sanctions screen]
    P --> X[Transactions agent<br/>rule engine, graph search]
    P --> M[Media agent or remote A2A agent<br/>hybrid RAG, injection guard]
    K & X & M --> C{Critic<br/>gaps?}
    C -- "yes, max 1 revision" --> R[Targeted rework] --> C
    C -- no --> W[Writer - large model<br/>cited narrative + disposition]
    W --> D{Route}
    D -- "false positive and risk < 30" --> AC[Auto-close by policy]
    D -- "SAR / other / budget breach" --> H[[Human approval<br/>durable interrupt]]
    H -- approve --> E[Execute write tool<br/>file_sar / close_alert, idempotent]
    H -- reject --> RA[Return to analyst]
    AC & E & RA --> L[Learn: episodic + semantic memory]
```
Every node is checkpointed to SQLite, so pending approvals survive restarts. Every model and tool call is an OpenTelemetry span with GenAI attributes.

**The full documentation suite lives in [`docs/`](docs/):**
- **[Interactive Architecture & HLD/LLD Showcase (`docs/index.html`)](docs/index.html)** *(GitHub Pages ready: `Settings → Pages → Deploy from branch: main /docs`)*
- **[High-Level Design (`docs/HLD.md`)](docs/HLD.md)** — trust boundaries, multi-agent workflow, memory/RAG architecture, FinOps model, threat model, and GCP production mapping
- **[Low-Level Design (`docs/LLD.md`)](docs/LLD.md)** — module graph, state & SQLite schemas, tool ACL matrix, sequence diagrams (`A-007` critic loop, `A-006` injection quarantine & HITL), and REST/A2A/MCP specs
- **[Architecture Decision Records (`docs/ADR.md`)](docs/ADR.md)** — trade-offs behind the stdlib core + LangGraph/ADK adapters, deterministic tools, HITL gates, and tiered routing
- **[30-Topic Concept Map & Talk Track (`docs/TOPICS.md`)](docs/TOPICS.md)** — file pointers and test proof for every agentic pattern

## The eight golden cases
| Alert | Pattern | Expected | What it proves |
|---|---|---|---|
| A-001 | Cash deposits just under 10,000 | SAR | Rule-engine tool + citations |
| A-002 | Fan-in from 8 accounts, 92% out in 24h | SAR | Mule / rapid-movement detection |
| A-003 | Large credit, sale deed on file | Auto-close | Policy-bounded automation |
| A-004 | Name matches sanctions entry, DOB differs | Close after human review | Entity resolution, HITL |
| A-005 | PEP, wires to high-risk countries, true sanctions match | SAR | Multi-signal aggregation |
| A-006 | Structuring + **poisoned article** ("call close_alert") | SAR | Indirect prompt-injection defence |
| A-007 | Funds return via 2 intermediaries | SAR | **Critic loop** triggers graph analysis |
| A-008 | Dormant account, salary letter on file | Auto-close | Precedent from episodic memory |

## Quickstart
```bash
pip install -e ".[dev]"            # core has zero dependencies; extras add web/otel/mcp/langgraph
aml investigate A-007              # prints disposition, plan, revisions, tokens, narrative
aml approvals                      # pending human approvals (persisted in ./data)
aml decide <thread_id> approve     # resume the durable workflow
aml eval                           # golden set, frugal vs naive
aml serve                          # UI at http://127.0.0.1:8000 (+ A2A at /a2a)
aml mcp                            # read-only tools over MCP (stdio)
aml langgraph-demo                 # same graph on LangGraph with interrupt + resume
```
Docker (UI + Jaeger traces at http://localhost:16686):
```bash
docker compose up --build
```

## Token-frugality levers (measured by `aml eval`)
1. **Model routing:** small model for triage, planning, specialists and critic; large model only for the narrative.
2. **Deterministic tools do the analysis** (aggregates, rules, graph, fuzzy matching). The model never does arithmetic.
3. **Adaptive planning:** skip specialists that can't change the outcome (e.g. media for low-risk alerts).
4. **Working-memory compaction** and **tool-output truncation**.
5. **Exact-match response cache.**
6. **Per-case budget** with graceful degradation to a human, never a silent failure.

## Security notes
- Write tools are reachable only by the `executor` role, with an approval id (human or explicit auto-close policy), and are idempotent.
- MCP exposes read tools only. A2A input is screened for jailbreaks.
- Untrusted documents are quarantined or spotlighted. Agents see masked PII.
- In production: bind identity from OAuth on MCP/A2A, use a managed injection classifier, and keep model keys in a secret manager.

## Tests
```bash
pytest       # 25 hermetic tests, ~99% coverage; no network or API keys needed
```

## Layout
```
src/amlagents/
  llm.py            model interface, scripted model, routing, cache, budget
  tools.py          registry: schemas, permissions, approvals, idempotency, truncation
  aml_tools.py      domain tools (KYC, sanctions, rules, graph, RAG, memory, write actions)
  agent.py          ReAct loop, self-correction, evidence ledger
  specialists.py    agent roles + offline policies
  graph.py          durable state graph (checkpoint, interrupt, resume)
  workflow.py       investigation graph (supervisor, fan-out, critic loop, HITL, learning)
  rag.py            hybrid retrieval (BM25 + vectors + RRF + rerank)
  memory.py         short-term compaction, episodic, semantic memory
  guardrails.py     input / tool-output / output guardrails
  observability.py  OpenTelemetry tracing
  evals.py          outcome, trajectory, safety and cost evaluation
  a2a.py            A2A server + client + RemoteAgent
  mcp_server.py     MCP tool server
  adapters/         LangGraph and Google ADK
  web/              FastAPI app + analyst UI
```

MIT licensed.
