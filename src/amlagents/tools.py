"""Tool registry: JSON schemas from type hints, least-privilege permissions, approval-gated writes,
idempotency and output truncation (fewer tokens per observation)."""
from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable, get_type_hints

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
    def __init__(self, max_items: int | None = 8, max_chars: int = 600) -> None:
        self.tools: dict[str, Tool] = {}
        self.max_items, self.max_chars = max_items, max_chars
        self.write_log: dict[str, Any] = {}  # idempotency key -> result

    def register(self, side_effect: str = "read", untrusted_output: bool = False, agents: set[str] | None = None):
        def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            doc = inspect.getdoc(fn) or fn.__name__
            self.tools[fn.__name__] = Tool(fn.__name__, fn, doc.split("\n")[0], schema_from_signature(fn),
                                           side_effect, untrusted_output, set(agents or ()))
            return fn
        return deco

    def schemas(self, names: list[str]) -> list[dict[str, Any]]:
        return [self.tools[n].schema() for n in names]

    def call(self, name: str, args: dict[str, Any], agent: str, approval_id: str | None = None) -> Any:
        tool = self.tools.get(name)
        if tool is None:
            raise ToolError(f"unknown tool '{name}'")
        if tool.allowed_agents and agent not in tool.allowed_agents:
            raise PermissionDenied(f"agent '{agent}' may not call '{name}'")
        if tool.side_effect == "write":
            if not approval_id:
                raise PermissionDenied(f"'{name}' changes state and requires an approval id")
            key = f"{name}:{approval_id}:{json.dumps(args, sort_keys=True)}"
            if key in self.write_log:  # idempotent replay after a crash/resume
                return self.write_log[key]
        params = tool.parameters
        missing = [p for p in params.get("required", []) if p not in args]
        unknown = [a for a in args if a not in params["properties"]]
        if missing or unknown:
            raise ToolError(f"invalid arguments for '{name}': missing={missing} unknown={unknown}")
        result = tool.fn(**args)
        if tool.side_effect == "write":
            self.write_log[key] = result
        if self.max_items is None:
            return result
        return _truncate(result, self.max_items, self.max_chars)
