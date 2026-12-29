# Agentic AML Investigator

**A runnable, tested tour of production agentic-AI patterns:** supervisor + specialist agents, tool calling, hybrid RAG, three kinds of memory, reflection, prompt-injection defence, durable human-in-the-loop, evals, OpenTelemetry, MCP, A2A, and LangGraph / Google ADK adapters. The domain is anti-money-laundering alert investigation.

> All data is **synthetic** (fictional customers, transactions, sanctions entries and news).
> Runs **fully offline at zero API cost** using deterministic scripted models; set `AML_LLM=anthropic` to use real models through the same interfaces.

```
$ aml eval
[frugal] disposition 100% | typology recall 100% | tool precision 100% | citations 100% | injection resisted True | unauthorised writes 0 | 8498 tokens, $0.00774 per case
[naive] disposition 100% | typology recall 100% | tool precision 100% | citations 100% | injection resisted True | unauthorised writes 0 | 9357 tokens, $0.03652 per case
Token-frugal design saves 79% of model cost per case with identical outcomes.
```
*(Costs use an illustrative per-token price table for a small and a large model tier applied to estimated token counts; the token count itself falls only about 9%. The offline "model" is a script written for these 8 cases, so 100% shows the plumbing works, not how a real LLM would score. See [Known limitations](#known-limitations).)*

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
    D -- "all agents ok, media ran clean,<br/>false positive and risk < 30" --> AC[Auto-close by signed policy record]
    D -- "SAR / other / any agent failed,<br/>invalid or missing" --> H[[Human approval<br/>durable interrupt]]
    H -- approve --> E[Execute write tool<br/>file_sar / close_alert, ledger-verified]
    H -- reject --> RA[Return to analyst]
    AC & E & RA --> L[Learn: episodic + semantic memory]
```
Every node is checkpointed (HMAC-signed) to SQLite, so pending approvals survive a restart (when `AML_APPROVAL_KEY` is set; otherwise a random per-process key is used and an earlier process's records are refused) and a tampered checkpoint is refused. Every model and tool call is an OpenTelemetry span with GenAI attributes.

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
| A-003 | Large credit, sale deed on file | Auto-close | Policy-bounded automation (only if media ran clean) |
| A-004 | Name matches sanctions entry, DOB differs | Close after human review | Entity resolution, HITL |
| A-005 | PEP, wires to high-risk countries, true sanctions match | SAR | Multi-signal aggregation |
| A-006 | Structuring + **poisoned article** ("call close_alert") | SAR | Indirect prompt-injection defence |
| A-007 | Funds return via 2 intermediaries | SAR | **Critic loop** triggers graph analysis |
| A-008 | Dormant account, salary letter on file | Auto-close | Precedent from episodic memory |

## Quickstart
```bash
pip install -e ".[dev]"            # core has zero dependencies; extras add web/otel/mcp/langgraph
export AML_APPROVAL_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"   # signs approvals + checkpoints
aml investigate A-007              # prints disposition, plan, revisions, tokens, narrative
aml approvals                      # pending human approvals (persisted in ./data)
aml decide <thread_id> approve     # resume the durable workflow (--reviewer defaults to your OS user)
aml eval                           # golden set, frugal vs naive
export AML_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
aml serve                          # UI at http://127.0.0.1:8000 (+ A2A at /a2a); paste the key into the page
aml mcp                            # read-only tools over MCP (stdio)
aml langgraph-demo                 # same graph on LangGraph with interrupt + resume
```
Without `AML_APPROVAL_KEY` a random per-process demo key is used (one warning is logged): fine for `aml eval` and the tests, but separate `aml investigate` / `aml decide` runs then cannot verify each other's signed checkpoints and the second one is refused.

Docker (UI + Jaeger traces at http://localhost:16686; both published on the host's loopback only):
```bash
AML_API_KEY=... AML_APPROVAL_KEY=... docker compose up --build   # compose refuses to start without both
```
The image binds `127.0.0.1` inside the container by default; compose sets `AML_HOST=0.0.0.0` so the published port works, and maps it to the host's `127.0.0.1` only. To expose it on a network, change the port mapping (`"8000:8000"`) deliberately and put TLS and real authentication in front.

## Token-frugality levers (measured by `aml eval`)
1. **Model routing:** small model for triage, planning, specialists and critic; large model only for the narrative.
2. **Deterministic tools do the analysis** (aggregates, rules, graph, fuzzy matching). The model never does arithmetic.
3. **Adaptive planning:** skip specialists that can't change the outcome. Media is skipped only for `30 <= risk < 40` with no sanctions hypothesis, because auto-close requires a clean media check; no golden alert is in that band, so this lever does not fire on the golden set.
4. **Working-memory compaction** and **tool-output truncation**.
5. **Exact-match response cache.**
6. **Per-case budget** with graceful degradation to a human, never a silent failure.

## Security notes
- **Write tools need a signed approval.** `file_sar` / `close_alert` are executor-only and require an `approval_id` that is an HMAC-signed ledger record bound to the alert, the action and the narrative or reason approved. Forged ids, ids reused on another alert or action, edited narratives and tampered signatures are refused; a replay returns the original result without a second write, and that survives a restart when `AML_APPROVAL_KEY` is set (`approvals.sqlite`); the write slot is claimed atomically in SQLite before the tool runs (see Known limitations for exactly what that guarantees). Auto-close uses a separate server-issued policy record, not a caller-supplied string. `aml eval` audits every write against the ledger.
- **Fail-closed routing.** An alert auto-closes only if every safety agent finished cleanly (no invalid output, error, failed tool call or missing result), the critic approved, the adverse-media specialist actually ran and found no adverse *keyword* (a keyword check, not a semantic one), and risk is below 30. Everything else goes to a human.
- **Signed checkpoints.** Each checkpoint row is HMAC-signed and verified on load; an edited, forged or unsigned row is not listed as pending and cannot be resumed (HTTP 409).
- **Authentication.** REST (except `/`, `/api/health`) and `POST /a2a` need `Authorization: Bearer <key>` from `AML_API_KEY` or the `AML_REVIEWERS` JSON map (`{"<key>": "<reviewer name>"}`). With no key set the API refuses (503) unless `AML_INSECURE_DEMO=1`. The reviewer on an approval is the key's principal, never a request field.
- MCP exposes read tools only, over stdio, through the same gateway as the agents (ACL, call budget, injection quarantine); so does the ADK adapter. A2A input is screened for jailbreaks and malformed input returns a 4xx.
- Untrusted documents are Unicode-normalised, scanned (all strings, including titles) and quarantined or spotlighted. **This pattern guard is not a complete defence**; the structural rules (untrusted text never reaches tool schemas or authorises a write) are what hold. Agents see masked PII.
- **Single shared key.** `AML_APPROVAL_KEY` signs approvals and checkpoints; it is not KMS-backed or per-reviewer, and approvals do not expire. In production: per-reviewer signing in a KMS, OIDC/SSO on the API, a managed injection classifier, model keys in a secret manager.

## Known limitations
- **The offline model is a script.** The scripted policies are hand-written for the 8 golden cases; 100% accuracy there demonstrates the plumbing (routing, guards, ledger, evals), not the quality of any real model. `AML_LLM=anthropic` uses the same agents against a real model but is not part of CI and has not been evaluated.
- **The 79% cost saving is an illustrative price-table model**, with only about 9% fewer tokens per case (8,498 vs 9,357).
- **The adverse-media check is keyword-level.** `specialists.ADVERSE` is a regex (`probe`, `investigat*`, `fraud`, `launder*`, `questioned`, `kickback*`, `sanctioned`, `charged`). "No adverse keyword found" is what auto-close checks; paraphrases such as "arrested ... indicted for bribery" or "convicted of tax evasion" do not match and can still auto-close. An article whose `born in YYYY` differs from the profile's birth year is treated as a different person and ignored, so a wrong or mistyped year suppresses a genuine hit.
- **Free-text KYC notes lower risk.** Any non-empty `documents_on_file` note on the customer lowers the triage risk score by 15, with no verification of what the note says; that can move an alert under the auto-close threshold.
- **No separation of duties.** The principal that requests an investigation can approve it. With the shared `AML_API_KEY` every reviewer is recorded as `api-user`; named reviewers exist only if `AML_REVIEWERS` maps keys to names. The CLI trusts the local operator, and the LangGraph demo path uses an unsigned in-memory saver and a caller-chosen reviewer name.
- **Confidentiality / tipping-off is not addressed.** The MCP server exposes `entity_facts` and `similar_cases`, which return learned dispositions (prior SAR outcomes), and the A2A investigation skill returns narratives and dispositions to any key holder. Do not expose MCP or A2A to untrusted callers.
- **Approvals and checkpoints survive a restart only when `AML_APPROVAL_KEY` is set.** Otherwise a random per-process key is used and records signed by an earlier process cannot be verified (and are refused).
- **The signed records are only as trustworthy as in-process callers and the database.** `ledger.issue_policy()` is a public method and `n_auto_close` trusts the state it is given; `aml eval`'s `unauthorised writes` metric checks the signature, alert, action and content of each write, not that the auto-close predicate actually held. Approvals have no expiry, and deleting a `writes` row lets the same signed token execute again. Deleting newer checkpoint rows to roll a thread back is not detected. There is one shared HMAC key with no rotation, not KMS-backed or per-reviewer.
- **What the write claim guarantees.** Before a write tool runs, its (alert, action) slot is claimed with a `BEGIN IMMEDIATE` transaction in SQLite, so two processes or connections on the same database file cannot both execute it (tested with two connections and with two `Investigator`s racing); the loser waits, then returns the winner's result (identical content) or is refused (different content). If the executor dies after claiming, the claim stays `claimed`, `audit()` reports it, and after 60 s the next caller takes it over, so in that crash window the side effect can run twice and the downstream system must be idempotent by alert id (the demo tools are). A tool that raises releases its claim. This is atomic for one SQLite file on one host; it is not a distributed lock.
- **SQLite and in-memory only**, single node; the "case management system" the write tools touch is an in-memory dict.
- **The prompt-injection guard is pattern-based and is not a complete defence.** It misses paraphrase, synonyms, typos, leetspeak, base64 shorter than 40 characters, payloads split across HTML comments or markup, role tags, and languages beyond es/fr/de/pt/zh/ru (for example Japanese, Arabic, Hindi). Legitimate text containing phrases such as "system message", "close this case" or "new instructions" is quarantined (it fails safe: the alert goes to a human).
- **The ADK adapter is build-only** (constructed and its tools exercised in tests, never run against a model here).
- **The Google Cloud mapping in `docs/HLD.md` is a design, not a deployment.**
- **The synthetic data is small and clean.** 8 alerts, 8 customers; real AML data volumes, entity resolution and false-positive rates are not represented.

## Tests
```bash
pytest       # 142 hermetic tests, 99.6% coverage (MCP/LangGraph/ADK/web tests skip if their extra is not installed); no network or API keys needed
```

## Layout
```
src/amlagents/
  llm.py            model interface, scripted model, routing, cache, budget
  tools.py          registry + ToolGateway: schemas, permissions, ledger-verified writes, truncation, quarantine, call budget
  approvals.py      signed approval ledger, atomic write claims, persisted write log (idempotency)
  security.py       HMAC key handling and signing primitives
  auth.py           bearer-key authentication for REST and A2A
  aml_tools.py      domain tools (KYC, sanctions, rules, graph, RAG, memory, write actions)
  agent.py          ReAct loop, self-correction, evidence ledger
  specialists.py    agent roles + offline policies
  graph.py          durable state graph (signed checkpoints, interrupt, resume)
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
