"""Expose the read-only domain tools over MCP so any MCP client (Claude Desktop, IDEs, other agents) can use them.
Write tools (file_sar, close_alert) are deliberately NOT exposed: state changes stay behind the HITL workflow.
Every call goes through a `ToolGateway` (tool ACL for the 'mcp' principal, call budget, injection guard), the same
choke point the agents use. The transport is stdio: the client is whoever launched the process, there is no network listener."""
from __future__ import annotations

from typing import Any

from .tools import ToolGateway


def _server_class() -> Any:
    try:
        from mcp.server.mcpserver import MCPServer  # SDK 2.x
        return MCPServer
    except ImportError:  # pragma: no cover - SDK 1.x
        from mcp.server.fastmcp import FastMCP
        return FastMCP


def build_mcp_server(investigator: Any) -> Any:
    server = _server_class()("aml-investigation-tools", instructions="Read-only AML investigation tools over synthetic data.")
    investigator.registry.grant_read("mcp")
    gateway = ToolGateway(investigator.registry, "mcp")
    for tool in investigator.registry.tools.values():
        if tool.side_effect == "write":
            continue
        server.add_tool(gateway.function(tool.name), name=tool.name, description=tool.description)
    return server
