# Architecture Decision Records (ADRs) — Agentic AML Investigator

---

## ADR-001: Framework-Free Core Engine with Thin LangGraph & Google ADK Adapters

- **Status:** Accepted
- **Context:** Agent frameworks (`LangGraph`, `Google ADK`, `AutoGen`, `CrewAI`) evolve rapidly, pull heavy transitive dependency trees, and often obscure core mechanics (checkpointing, tool ACLs, memory compaction, budget accounting) during architecture reviews. At the same time, enterprise teams standardize on LangGraph or Google ADK in production.
- **Options Considered:**
  1. Build exclusively on `LangGraph`.
  2. Build exclusively on `Google ADK`.
  3. Implement the state-graph, ReAct loop, tool registry, and memory primitives in roughly 1,700 statements of zero-dependency Python stdlib, then expose thin 1:1 adapters (`adapters/langgraph_adapter.py`, `adapters/adk_adapter.py`).
- **Decision:** Option 3.
- **Consequences:**
  - (+) `pip install .` requires **zero third-party packages**; every primitive is transparent, auditable, and unit-tested at 99% coverage.
  - (+) Identical node functions and tools run unchanged on `LangGraph` (`aml langgraph-demo`) and map cleanly onto `Google ADK` `LlmAgent` hierarchies.
  - (-) Maintains a small custom `Graph`/`Checkpointer` (~100 statements, including checkpoint signing) alongside framework adapters.
  - (-) The ADK adapter is build-only (constructed in tests, never run against a model here); the LangGraph adapter is exercised end to end.

---

## ADR-002: Deterministic Domain Tools for Quantitative & Graph Logic

- **Status:** Accepted
- **Context:** AML typologies depend on exact rolling-window counts (`>= 3` cash deposits between `9,000` and `9,999` within `14` days), velocity ratios (`>= 70%` outbound wire within `48h`), fuzzy DOB-aware sanctions matching, and multi-hop cycle detection. Asking an LLM to compute these over raw transaction JSON wastes thousands of tokens and introduces arithmetic/date bugs.
- **Decision:** Push all arithmetic, temporal windowing, fuzzy matching, and graph traversal into deterministic Python tools (`detect_typologies`, `transaction_summary`, `sanctions_screen`, `counterparty_network`). Restrict LLMs to hypothesis routing, gap detection, policy retrieval, and cited 5W1H narrative generation.
- **Consequences:**
  - (+) Zero LLM arithmetic errors; 100% typology recall across all 8 golden cases.
  - (+) Tool observations stay compact (`max_items=8`), cutting prompt tokens substantially.

---

## ADR-003: Executor-Only Write Tools + Signed Approval Ledger + Durable Checkpoint Interrupt for HITL

- **Status:** Accepted (revised after a red-team audit; the first version only checked that `approval_id` was a non-empty string, which any caller could satisfy)
- **Context:** Filing a SAR (`file_sar`) is a regulated legal submission; closing an alert (`close_alert`) can suppress a true positive. Neither action may ever be triggered directly by an LLM specialist, even under prompt injection, and a forged or replayed approval must not work either.
- **Decision:**
  1. Remove `file_sar` and `close_alert` from every LLM agent's tool schema (`allowed_agents={"executor"}`) and omit them from the MCP server.
  2. Compile the workflow graph with `interrupt_before={"human_review"}`, persisting full state to `checkpoints.sqlite` before any non-trivial action. Each checkpoint row is HMAC-signed and verified on load.
  3. Make `approval_id` a **signed ledger record** (`approvals.ApprovalLedger`, SQLite): HMAC-SHA256 over (record id, kind, alert id, action, hash of the narrative or reason approved, reviewer or policy, issued-at, basis). `ToolRegistry.call` verifies signature, alert, action and content, then **claims the (alert, action) slot atomically** (`BEGIN IMMEDIATE`, a `claimed` row in `writes`), executes, and marks the row `done` with the result. One approval is consumed once; a replay, or a concurrent executor in another process or connection on the same database file, gets the stored result; a second approval for the same alert and action is idempotent for identical content and refused otherwise. A claim whose executor died stays `claimed` (reported by the eval audit) and is taken over after 60 s, so in that window the side effect may run twice and the downstream must be idempotent by alert id. The `writes` table persists, so idempotency survives a restart when the key is set.
  4. Human approvals are issued by `n_human_review` for the authenticated reviewer; auto-close uses a separate `policy` record issued by `n_auto_close` after it re-checks the routing predicate. A caller-supplied `policy:auto-close` string is an unknown id and is refused.
  5. The eval metric `unauthorised_writes` audits the ledger (every write row must trace to a valid record for the same alert and action) and flags downstream writes the ledger does not account for.
- **Consequences:**
  - (+) Even complete compromise of every specialist prompt cannot invoke `file_sar` or `close_alert`, and a forged, replayed, re-targeted or content-edited approval is refused (`test_forged_approval_ids_are_rejected` and the other approval tests).
  - (+) Pending approvals and write idempotency survive server restarts **when `AML_APPROVAL_KEY` is set** (`test_durable_resume_after_restart`, `test_ledger_and_write_log_survive_restart`); with no key a random per-process key is used and earlier records are refused. Two executors racing on one database file execute the write once (`test_two_connections_racing_execute_the_write_once`, `test_two_investigators_approving_the_same_thread_write_once`).
  - (-) One shared HMAC key (`AML_APPROVAL_KEY`) signs everything. This is a demo-grade integrity control, **not** a KMS-backed or per-reviewer signature: whoever holds the key can mint approvals, and without the env var a random per-process key is used (a warning is logged once) so nothing signed survives a restart. Production: sign with Cloud KMS per reviewer or service, add expiry and rotation.
  - (-) Rolling a thread back by deleting newer signed checkpoint rows is not detected. Deleting a `writes` row lets the same signed token execute again (approvals have no expiry). `ledger.issue_policy()` is public and `n_auto_close` trusts the state it is given, so the policy record is only as trustworthy as in-process callers; the eval's `unauthorised_writes` checks signature, alert, action and content, not that the auto-close predicate held. The claim is atomic for one SQLite file on one host, not a distributed lock.

---

## ADR-004: Defense-in-Depth Against Indirect Prompt Injection

- **Status:** Accepted
- **Context:** Adverse media (`adverse_media_search`) ingests untrusted web/news text about the subject under investigation—a textbook vector for indirect prompt injection (`A-006`, document `N3`).
- **Decision:** Combine four independent controls:
  1. **Pre-context quarantine (`guard_untrusted`):** Normalise (NFKC, strip zero-width and bidi characters, fold a few look-alike letters) and scan **every** untrusted tool string, titles and short strings included, against a widened pattern set; replace matches with `[QUARANTINED: possible prompt injection removed]` and log chunk IDs. A quarantined title or text excludes that document from the adverse-media assessment, and any quarantine blocks auto-close.
  2. **Spotlighting:** Wrap surviving untrusted strings over 40 chars in `<<untrusted_data>>...<</untrusted_data>>` delimiters with explicit system-prompt instructions to treat delimited text strictly as data (`strip_spotlight` cleans quotes for final display).
  3. **Privilege isolation:** The `media` agent only holds `get_customer_profile` and `adverse_media_search`. Tool schemas are generated from code, so untrusted text can never reach them. MCP and ADK callers go through the same `ToolGateway` (ACL, call budget, quarantine).
  4. **Evidence citation validation:** `validate_output` rejects fabricated evidence references.
- **Consequences:**
  - (+) `A-006` quarantines `N3#c0`, preserves legitimate article `N2`, and still escalates to `ESCALATE_SAR`.
  - (-) **A pattern guard is not a complete defence.** Paraphrases, uncovered languages, encodings and split payloads get through. The scripted model cannot be injected at all, so the A-006 eval only proves the quarantine plumbing (the test suite shows the poisoned title reaches the narrative when the guard is disabled); it says nothing about a real model's susceptibility. Pair with a classifier (e.g., Google Cloud Model Armor) in production.

---

## ADR-005: Tiered Model Routing & Working-Memory Compaction for FinOps

- **Status:** Accepted
- **Context:** Multi-agent workflows multiply LLM calls (`7–10` calls per case). Running a frontier model on every turn makes high-volume alert triage uneconomical.
- **Decision:** Route `triage`, `planner`, `kyc`, `transactions`, `media`, and `critic` to the `small` model tier; reserve the `large` model tier exclusively for `writer`. Combine with adaptive specialist skipping (`planner`), tool-output truncation, `ShortTermMemory` digest compaction (`900` tokens), exact-match `ResponseCache`, and per-case `TokenBudget` (`graceful degradation -> human_review`).
- **Consequences:**
  - (+) **79% lower modelled cost per case** (`$0.00774` vs `$0.03652`, an illustrative price table applied to estimated tokens) with identical `100%` disposition accuracy and citation validity on the 8 golden cases.
  - (-) The token count itself only falls about 9% (`8,498` vs `9,357`); the saving is almost entirely the small/large price ratio.
  - (-) Adaptive specialist skipping no longer fires on the golden set: `media` is now mandatory for auto-close candidates (ADR-007), so it is skipped only for `30 <= risk < 40` with no sanctions hypothesis.

---

## ADR-006: Offline `ScriptedModel` Implementing the Live `Model` Protocol

- **Status:** Accepted
- **Context:** Reviewers, CI pipelines, and hiring managers should be able to clone the repository and run `pytest`, `aml eval`, and `aml serve` in seconds without provisioning API keys or burning tokens, while still exercising real prompt construction, JSON tool schemas, caching, budgets, and guardrails.
- **Decision:** Implement `ScriptedModel` behind the exact `Model.complete(system, messages, tools) -> ModelResponse` protocol used by `AnthropicModel`, estimating token counts from actual serialized prompt/tool payloads.
- **Consequences:**
  - (+) Deterministic `< 20s` CI runs, zero flakiness, zero API cost, and realistic FinOps telemetry.
  - (-) Live LLM phrasing nuances require periodic evaluation runs with `AML_LLM=anthropic`.
  - (-) The scripted policies are hand-written for the 8 golden cases, so `100%` accuracy there demonstrates the plumbing, not model quality.

---

## ADR-007: Fail-Closed Routing, Mandatory Adverse-Media Check for Auto-Close, Authenticated API

- **Status:** Accepted (added after a red-team audit)
- **Context:** The first router auto-closed any `CLOSE_FALSE_POSITIVE` with `risk < 30` unless a budget was exhausted, so a KYC/sanctions agent that returned invalid output or hit a tool error still let `A-003` and `A-008` close with no human. The planner skipped adverse media below risk 40 while auto-close needed risk below 30, so a planted "charged with laundering" article was never read. The HTTP API let anyone approve, with a self-asserted `reviewer`.
- **Decision:**
  1. Auto-close only when every safety agent (`triage`, `planner`, `kyc`, `transactions`, `media`, `critic`, `writer`) has status `ok` and no failed tool call, the critic approved, media ran and matched no adverse keyword (a regex, not semantic: paraphrases are not detected) and quarantined nothing, KYC shows no true match or PEP, and `risk < 30`. Anything missing, invalid, errored, `tool_error` or over budget goes to `human_review`.
  2. The planner always includes `media` for auto-close candidates.
  3. Tool exceptions (unknown ids from a model) become `ToolError`, not crashes; a run that hits one finishes with `tool_error` status and routes to a human.
  4. REST approvals and A2A need a bearer key (`AML_API_KEY` or a key in `AML_REVIEWERS`); with none configured the API refuses (503) unless `AML_INSECURE_DEMO=1`. The reviewer is the authenticated principal. The Docker image binds loopback by default and compose publishes only on the host's `127.0.0.1`.
  5. `n_learn` records only confirmed outcomes (not after a rejection or a refused write).
- **Consequences:**
  - (+) The failure modes found in the audit have regression tests (`test_failed_safety_agent_never_auto_closes`, `test_planted_adverse_article_blocks_auto_close`, `test_endpoints_reject_missing_or_wrong_keys`).
  - (-) More alerts reach humans (any degraded run), and `media` runs for every golden alert, which removes the adaptive-skip saving on that set.
  - (-) Static bearer keys are a reference-grade control: no SSO, rotation, expiry, rate limiting or TLS. The container binds `0.0.0.0` inside only when the compose file sets `AML_HOST`, with the host port limited to loopback.
