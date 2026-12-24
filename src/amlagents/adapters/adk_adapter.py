"""The same specialists as Google ADK agents: registry tools become FunctionTools, the supervisor delegates
to sub-agents (ADK transfer). Running it needs a Gemini key (GOOGLE_API_KEY) or Vertex AI credentials.
Write tools are excluded: approvals stay in the durable HITL workflow."""
from __future__ import annotations

from typing import Any


def build_adk_team(inv: Any, model: str = "gemini-2.5-flash"):
    from google.adk.agents import LlmAgent
    from google.adk.tools import FunctionTool

    specialists = []
    for name in ["kyc", "transactions", "media", "critic", "writer"]:
        agent = inv.agents[name]
        tools = [FunctionTool(inv.registry.tools[t].fn) for t in agent.tools if inv.registry.tools[t].side_effect == "read"]
        specialists.append(LlmAgent(name=name, model=model, instruction=agent.system_prompt(), tools=tools,
                                    output_key=f"{name}_findings", description=agent.instructions))
    triage = inv.agents["triage"]
    return LlmAgent(
        name="supervisor", model=model, description="AML investigation supervisor",
        instruction=(triage.system_prompt() + "\nAfter triage, delegate to kyc, transactions and (if risk >= 40) media, "
                     "then critic, then writer. Never file or close anything yourself."),
        tools=[FunctionTool(inv.registry.tools[t].fn) for t in triage.tools],
        sub_agents=specialists,
    )


async def run_adk(inv: Any, alert_id: str, model: str = "gemini-2.5-flash") -> str:  # pragma: no cover - needs API key
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    runner = InMemoryRunner(agent=build_adk_team(inv, model), app_name="aml")
    session = await runner.session_service.create_session(app_name="aml", user_id="analyst")
    final = ""
    async for event in runner.run_async(user_id="analyst", session_id=session.id,
                                        new_message=types.Content(role="user", parts=[types.Part(text=f"Investigate alert {alert_id}")])):
        if event.is_final_response() and event.content and event.content.parts:
            final = event.content.parts[0].text or final
    return final
