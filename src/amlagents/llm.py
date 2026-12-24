"""Model layer: one interface, an offline scripted model, real providers, routing, caching and token budgets.

Token-frugality levers live here:
- tiered routing (small model for triage/tools, large only for the narrative);
- an exact-match response cache;
- a per-case token/cost budget that degrades gracefully to human review.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

# Illustrative USD prices per 1M tokens (input, output). Real deployments read these from config.
PRICES = {"scripted-small": (0.25, 1.25), "scripted-large": (3.0, 15.0)}


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class ModelResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    cached: bool = False


class Model(Protocol):
    name: str

    def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelResponse: ...


@dataclass
class View:
    """What a scripted policy sees: the task, tool observations so far and any critic feedback."""
    agent: str
    task: dict[str, Any]
    observations: dict[str, Any]
    tool_names: list[str]


Policy = Callable[[View], "list[tuple[str, dict]] | dict"]


class ScriptedModel:
    """Deterministic stand-in for an LLM so the whole system runs offline and tests are hermetic.

    A policy returns either a list of (tool, args) calls or a final JSON dict. Token usage is estimated
    from the real prompt size, so cost and budget mechanics behave like a hosted model.
    """

    def __init__(self, policies: dict[str, Policy], name: str = "scripted-small") -> None:
        self.policies, self.name = policies, name
        self._n = 0

    def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelResponse:
        agent = system.split("\n", 1)[0].removeprefix("AGENT:").strip()
        task = json.loads(messages[0]["content"])
        observations: dict[str, Any] = {}
        for m in messages:
            if m["role"] == "tool":
                try:
                    observations[m["name"]] = json.loads(m["content"])
                except json.JSONDecodeError:
                    observations[m["name"]] = {"summary": m["content"]}
        decision = self.policies[agent](View(agent, task, observations, [t["name"] for t in tools]))
        prompt_tokens = estimate_tokens(system + json.dumps(messages) + json.dumps(tools))
        if isinstance(decision, dict):
            text = json.dumps(decision)
            return ModelResponse(text=text, usage=Usage(prompt_tokens, estimate_tokens(text)), model=self.name)
        calls = []
        for name, args in decision:
            self._n += 1
            calls.append(ToolCall(f"call_{self._n}", name, args))
        out = json.dumps([c.__dict__ for c in calls])
        return ModelResponse(tool_calls=calls, usage=Usage(prompt_tokens, estimate_tokens(out)), model=self.name)


class AnthropicModel:  # pragma: no cover - network
    def __init__(self, model: str) -> None:
        import anthropic

        self.client, self.name = anthropic.Anthropic(), model

    def complete(self, system, messages, tools):
        converted = []
        for m in messages:
            if m["role"] == "tool":
                converted.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}]})
            elif m.get("tool_calls"):
                converted.append({"role": "assistant", "content": [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["args"]} for c in m["tool_calls"]]})
            else:
                converted.append({"role": m["role"], "content": m["content"]})
        resp = self.client.messages.create(model=self.name, system=system, max_tokens=1200, temperature=0, messages=converted,
                                           tools=[{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools])
        calls = [ToolCall(b.id, b.name, b.input) for b in resp.content if b.type == "tool_use"]
        text = "".join(b.text for b in resp.content if b.type == "text")
        return ModelResponse(text, calls, Usage(resp.usage.input_tokens, resp.usage.output_tokens), self.name)


class ResponseCache:
    """Exact-match cache: identical (model, prompt, tools) never pays twice. Thread-safe."""

    def __init__(self) -> None:
        self._data: dict[str, ModelResponse] = {}
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    @staticmethod
    def key(model: str, system: str, messages: list, tools: list) -> str:
        blob = json.dumps([model, system, messages, [t["name"] for t in tools]], sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, key: str) -> ModelResponse | None:
        with self._lock:
            hit = self._data.get(key)
            if hit:
                self.hits += 1
                return ModelResponse(hit.text, hit.tool_calls, Usage(), hit.model, cached=True)
            self.misses += 1
            return None

    def put(self, key: str, value: ModelResponse) -> None:
        with self._lock:
            self._data[key] = value


class BudgetExceeded(RuntimeError):
    pass


class TokenBudget:
    def __init__(self, max_tokens: int = 60_000, max_usd: float = 0.50) -> None:
        self.max_tokens, self.max_usd = max_tokens, max_usd
        self.tokens = 0
        self.usd = 0.0
        self.by_model: dict[str, dict[str, float]] = {}
        self._lock = threading.Lock()

    def charge(self, model: str, usage: Usage) -> None:
        pin, pout = PRICES.get(model, (3.0, 15.0))
        cost = usage.input_tokens / 1e6 * pin + usage.output_tokens / 1e6 * pout
        with self._lock:
            self.tokens += usage.input_tokens + usage.output_tokens
            self.usd += cost
            agg = self.by_model.setdefault(model, {"input": 0, "output": 0, "usd": 0.0})
            agg["input"] += usage.input_tokens
            agg["output"] += usage.output_tokens
            agg["usd"] += cost
            if self.tokens > self.max_tokens or self.usd > self.max_usd:
                raise BudgetExceeded(f"budget exceeded: {self.tokens} tokens, ${self.usd:.4f}")


class ModelRouter:
    """Route by tier. In frugal mode most agents run on the small model; only report writing uses the large one."""

    def __init__(self, small: Model, large: Model, routing: bool = True) -> None:
        self.small, self.large, self.routing = small, large, routing

    def pick(self, tier: str) -> Model:
        return self.small if (self.routing and tier == "small") else self.large


def router_from_env(policies: dict[str, Policy]) -> ModelRouter:
    """AML_LLM=anthropic uses real models (set ANTHROPIC_API_KEY); default is the offline scripted pair."""
    if os.environ.get("AML_LLM") == "anthropic":  # pragma: no cover
        return ModelRouter(AnthropicModel(os.environ.get("AML_SMALL_MODEL", "claude-haiku-4-5")),
                           AnthropicModel(os.environ.get("AML_LARGE_MODEL", "claude-sonnet-4-5")))
    return ModelRouter(ScriptedModel(policies, "scripted-small"), ScriptedModel(policies, "scripted-large"))
