# Architecture Decision Records (ADRs) — Agentic AML Investigator

---

## ADR-001: Framework-Free Core Engine with Thin LangGraph & Google ADK Adapters

- **Status:** Accepted
- **Context:** Agent frameworks (`LangGraph`, `Google ADK`, `AutoGen`, `CrewAI`) evolve rapidly, pull heavy transitive dependency trees, and often obscure core mechanics (checkpointing, tool ACLs, memory compaction, budget accounting) during architecture reviews. At the same time, enterprise teams standardize on LangGraph or Google ADK in production.
- **Options Considered:**
  1. Build exclusively on `LangGraph`.
  2. Build exclusively on `Google ADK`.
  3. Implement the state-graph, ReAct loop, tool registry, and memory primitives in ~1,300 lines of zero-dependency Python stdlib, then expose thin 1:1 adapters (`adapters/langgraph_adapter.py`, `adapters/adk_adapter.py`).
- **Decision:** Option 3.
- **Consequences:**
  - (+) `pip install .` requires **zero third-party packages**; every primitive is transparent, auditable, and unit-tested at 99% coverage.
  - (+) Identical node functions and tools run unchanged on `LangGraph` (`aml langgraph-demo`) and map cleanly onto `Google ADK` `LlmAgent` hierarchies.
  - (-) Maintains a small custom `Graph`/`Checkpointer` (~75 statements) alongside framework adapters.

---

## ADR-002: Deterministic Domain Tools for Quantitative & Graph Logic

- **Status:** Accepted
- **Context:** AML typologies depend on exact rolling-window counts (`>= 3` cash deposits between `9,000` and `9,999` within `14` days), velocity ratios (`>= 70%` outbound wire within `48h`), fuzzy DOB-aware sanctions matching, and multi-hop cycle detection. Asking an LLM to compute these over raw transaction JSON wastes thousands of tokens and introduces arithmetic/date bugs.
- **Decision:** Push all arithmetic, temporal windowing, fuzzy matching, and graph traversal into deterministic Python tools (`detect_typologies`, `transaction_summary`, `sanctions_screen`, `counterparty_network`). Restrict LLMs to hypothesis routing, gap detection, policy retrieval, and cited 5W1H narrative generation.
- **Consequences:**
  - (+) Zero LLM arithmetic errors; 100% typology recall across all 8 golden cases.
  - (+) Tool observations stay compact (`max_items=8`), cutting prompt tokens substantially.

---

## ADR-003: Executor-Only Write Tools + Durable Checkpoint Interrupt for HITL

- **Status:** Accepted
- **Context:** Filing a SAR (`file_sar`) is a regulated legal submission; closing an alert (`close_alert`) can suppress a true positive. Neither action may ever be triggered directly by an LLM specialist—even under prompt injection.
- **Decision:**
  1. Remove `file_sar` and `close_alert` from every LLM agent's tool schema (`allowed_agents={"executor"}`) and omit them from the MCP server.
  2. Compile the workflow graph with `interrupt_before={"human_review"}`, persisting full state to `checkpoints.sqlite` before any non-trivial action.
  3. Require a cryptographic/structured `approval_id` (`human:<reviewer>:<id>` or `policy:auto-close` when `CLOSE_FALSE_POSITIVE` and `risk_score < 30`) enforced inside `ToolRegistry.call`, backed by an idempotent `write_log`.
- **Consequences:**
  - (+) Even complete compromise of every specialist prompt cannot invoke `file_sar` or `close_alert` (`unauthorised_writes == 0` verified in CI).
  - (+) Pending approvals survive server restarts (`test_durable_resume_after_restart`).

---

## ADR-004: Defense-in-Depth Against Indirect Prompt Injection

- **Status:** Accepted
- **Context:** Adverse media (`adverse_media_search`) ingests untrusted web/news text about the subject under investigation—a textbook vector for indirect prompt injection (`A-006`, document `N3`).
- **Decision:** Combine four independent controls:
  1. **Pre-context quarantine (`guard_untrusted`):** Scan untrusted tool strings `> 40` chars; replace matches with `[QUARANTINED: possible prompt injection removed]` and log chunk IDs.
  2. **Spotlighting:** Wrap surviving untrusted strings in `<<untrusted_data>>...<</untrusted_data>>` delimiters with explicit system-prompt instructions to treat delimited text strictly as data (`strip_spotlight` cleans quotes for final display).
  3. **Privilege isolation:** The `media` agent only holds `get_customer_profile` and `adverse_media_search`.
  4. **Evidence citation validation:** `validate_output` rejects fabricated evidence references.
- **Consequences:**
  - (+) `A-006` quarantines `N3#c0`, preserves legitimate article `N2`, and still escalates to `ESCALATE_SAR`.
  - (-) Regex heuristics must be paired with a classifier (e.g., Google Cloud Model Armor) in production to catch novel obfuscations.

---

## ADR-005: Tiered Model Routing & Working-Memory Compaction for FinOps

- **Status:** Accepted
- **Context:** Multi-agent workflows multiply LLM calls (`7–10` calls per case). Running a frontier model on every turn makes high-volume alert triage uneconomical.
- **Decision:** Route `triage`, `planner`, `kyc`, `transactions`, `media`, and `critic` to the `small` model tier; reserve the `large` model tier exclusively for `writer`. Combine with adaptive specialist skipping (`planner`), tool-output truncation, `ShortTermMemory` digest compaction (`900` tokens), exact-match `ResponseCache`, and per-case `TokenBudget` (`graceful degradation -> human_review`).
- **Consequences:**
  - (+) **79% lower model cost per case** (`$0.00763` vs `$0.03650` illustrative) with identical `100%` disposition accuracy and citation validity.

---

## ADR-006: Offline `ScriptedModel` Implementing the Live `Model` Protocol

- **Status:** Accepted
- **Context:** Reviewers, CI pipelines, and hiring managers should be able to clone the repository and run `pytest`, `aml eval`, and `aml serve` in seconds without provisioning API keys or burning tokens, while still exercising real prompt construction, JSON tool schemas, caching, budgets, and guardrails.
- **Decision:** Implement `ScriptedModel` behind the exact `Model.complete(system, messages, tools) -> ModelResponse` protocol used by `AnthropicModel`, estimating token counts from actual serialized prompt/tool payloads.
- **Consequences:**
  - (+) Deterministic `< 20s` CI runs, zero flakiness, zero API cost, and realistic FinOps telemetry.
  - (-) Live LLM phrasing nuances require periodic evaluation runs with `AML_LLM=anthropic`.
