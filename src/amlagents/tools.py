"""Tool registry: JSON schemas from type hints, least-privilege permissions, ledger-verified writes,
idempotency and output truncation (fewer tokens per observation).

Every caller goes through the same choke points: `ToolRegistry.call` (ACL, argument check, approval check) and
`call_guarded` / `ToolGateway` (adds the injection guard for untrusted output, plus a call budget for adapters).
"""
from __future__ import annotations

import inspect
import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, get_type_hints

from .approvals import ApprovalError, ApprovalLedger
from .guardrails import guard_untrusted

TYPE_MAP = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


class ToolError(RuntimeError):
    pass


class PermissionDenied(ToolError):
    pass


@dataclass
class Tool:
    name: str
    fn: Callable[..., Any]
    description: str
    parameters: dict[str, Any]
    side_effect: str = "read"          # "read" | "write"
    untrusted_output: bool = False     # external content -> injection scanning
    allowed_agents: set[str] = field(default_factory=set)  # empty = any agent
    bind: str | None = None            # write tools: the argument whose content an approval is bound to

    def schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def schema_from_signature(fn: Callable[..., Any]) -> dict[str, Any]:
    hints = get_type_hints(fn)
    props, required = {}, []
    for name, param in inspect.signature(fn).parameters.items():
        props[name] = {"type": TYPE_MAP.get(hints.get(name, str), "string")}
        if param.default is inspect.Parameter.empty:
            required.append(name)
    return {"type": "object", "properties": props, "required": required}


def _truncate(value: Any, max_items: int, max_chars: int) -> Any:
    if isinstance(value, list):
        out = [_truncate(v, max_items, max_chars) for v in value[:max_items]]
        if len(value) > max_items:
            out.append(f"... {len(value) - max_items} more truncated")
        return out
    if isinstance(value, dict):
        return {k: _truncate(v, max_items, max_chars) for k, v in value.items()}
    if isinstance(value, str) and len(value) > max_chars:
        return value[:max_chars] + "..."
    return value


class ToolRegistry:
    def __init__(self, max_items: int | None = 8, max_chars: int = 600, ledger: ApprovalLedger | None = None) -> None:
        self.tools: dict[str, Tool] = {}
        self.max_items, self.max_chars = max_items, max_chars
        self.ledger = ledger or ApprovalLedger()
        self._write_lock = threading.Lock()

    def register(self, side_effect: str = "read", untrusted_output: bool = False, agents: set[str] | None = None, bind: str | None = None):
        def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            doc = inspect.getdoc(fn) or fn.__name__
            schema = schema_from_signature(fn)
            if side_effect == "write" and not ({"alert_id", bind} <= set(schema["properties"])):
                raise ValueError(f"write tool '{fn.__name__}' must take 'alert_id' and the bound argument '{bind}'")
            self.tools[fn.__name__] = Tool(fn.__name__, fn, doc.split("\n")[0], schema, side_effect, untrusted_output, set(agents or ()), bind)
            return fn
        return deco

    def schemas(self, names: list[str]) -> list[dict[str, Any]]:
        return [self.tools[n].schema() for n in names]

    def grant_read(self, agent: str) -> None:
        """Let an external principal (e.g. 'mcp') call every read-only tool that has an ACL. Never write tools."""
        for tool in self.tools.values():
            if tool.side_effect == "read" and tool.allowed_agents:
                tool.allowed_agents.add(agent)

    def _run(self, tool: Tool, args: dict[str, Any]) -> Any:
        try:
            return tool.fn(**args)
        except ToolError:
            raise
        except Exception as exc:  # unknown ids, bad types from a model: a tool error, never a crash of the run
            raise ToolError(f"tool '{tool.name}' failed: {type(exc).__name__}: {exc}") from exc

    def _shape(self, result: Any) -> Any:
        return result if self.max_items is None else _truncate(result, self.max_items, self.max_chars)

    def call(self, name: str, args: dict[str, Any], agent: str, approval_id: str | None = None) -> Any:
        tool = self.tools.get(name) if isinstance(name, str) else None
        if tool is None:
            raise ToolError(f"unknown tool '{name}'")
        if tool.allowed_agents and agent not in tool.allowed_agents:
            raise PermissionDenied(f"agent '{agent}' may not call '{name}'")
        if not isinstance(args, dict):  # a model can emit null or a string for the arguments
            raise ToolError(f"invalid arguments for '{name}': expected an object, got {type(args).__name__}")
        params = tool.parameters
        missing = [p for p in params.get("required", []) if p not in args]
        unknown = [a for a in args if a not in params["properties"]]
        if missing or unknown:
            raise ToolError(f"invalid arguments for '{name}': missing={missing} unknown={unknown}")
        if tool.side_effect == "write":
            return self._shape(self._call_write(tool, args, approval_id))
        return self._shape(self._run(tool, args))

    def _call_write(self, tool: Tool, args: dict[str, Any], approval_id: str | None) -> Any:
        alert_id, content = args["alert_id"], args[tool.bind or ""]
        if not isinstance(alert_id, str) or not isinstance(content, str):
            raise ToolError(f"invalid arguments for '{tool.name}': alert_id and {tool.bind} must be strings")
        with self._write_lock:  # in-process serialisation; the ledger claim is what is atomic across processes
            try:
                rid = self.ledger.verify(approval_id, alert_id, tool.name, content)
                state, prior = self.ledger.claim(rid, alert_id, tool.name, content)
                if state == "done":  # replay after a crash/resume/restart, or a concurrent executor won: original result
                    return prior
                try:
                    result = self._run(tool, args)
                except BaseException:
                    self.ledger.release(rid)
                    raise
                self.ledger.complete(rid, result)
                return result
            except ApprovalError as exc:
                raise PermissionDenied(f"'{tool.name}' refused: {exc}") from exc
            except sqlite3.IntegrityError as exc:  # should be unreachable (claims are atomic); never surface as a crash
                raise PermissionDenied(f"'{tool.name}' refused: conflicting write for this alert and action ({exc})") from exc
            except sqlite3.Error as exc:
                raise ToolError(f"'{tool.name}' failed: ledger unavailable ({exc})") from exc

    def call_guarded(self, name: str, args: dict[str, Any], agent: str) -> tuple[Any, list[str]]:
        """Read-tool call plus the injection guard for untrusted output. Returns (result, quarantined chunk ids)."""
        result = self.call(name, args, agent=agent)
        if self.tools[name].untrusted_output:
            return guard_untrusted(result)
        return result, []


class ToolGateway:
    """The one way for code outside the agent loop (MCP server, ADK adapter) to call tools: same ACL, same
    injection guard, same error handling as an agent, plus a sliding-window call budget."""

    def __init__(self, registry: ToolRegistry, agent: str, max_calls: int = 120, window_s: float = 60.0) -> None:
        self.registry, self.agent, self.max_calls, self.window_s = registry, agent, max_calls, window_s
        self._stamps: deque[float] = deque()
        self._lock = threading.Lock()

    def _charge(self) -> None:
        now = time.monotonic()
        with self._lock:
            while self._stamps and now - self._stamps[0] > self.window_s:
                self._stamps.popleft()
            if len(self._stamps) >= self.max_calls:
                raise ToolError(f"tool-call budget exceeded for '{self.agent}' ({self.max_calls} per {self.window_s:g}s)")
            self._stamps.append(now)

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self._charge()
        result, quarantined = self.registry.call_guarded(name, args, self.agent)
        payload = dict(result) if isinstance(result, dict) else {"result": result}
        if quarantined:
            payload["quarantined"] = quarantined
        return payload

    def function(self, name: str) -> Callable[..., Any]:
        """A callable with the tool's name, docstring and (resolved) signature that routes through `call`."""
        fn = self.registry.tools[name].fn
        hints = get_type_hints(fn)
        sig = inspect.signature(fn)
        sig = sig.replace(parameters=[p.replace(annotation=hints.get(p.name, p.annotation)) for p in sig.parameters.values()],
                          return_annotation=hints.get("return", sig.return_annotation))

        def wrapper(*a: Any, **kw: Any) -> dict[str, Any]:
            return self.call(name, dict(sig.bind(*a, **kw).arguments))

        wrapper.__name__, wrapper.__doc__, wrapper.__signature__ = name, fn.__doc__, sig  # type: ignore[attr-defined]
        wrapper.__annotations__ = {**{p: hints[p] for p in sig.parameters if p in hints}, "return": hints.get("return", dict)}
        return wrapper
