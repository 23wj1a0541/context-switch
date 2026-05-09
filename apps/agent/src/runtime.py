"""Switchable runtime factory for ContextShift.

Optimized for Gemini 3.1 Flash-Lite. Claude runtimes have been removed
to support the free Google AI Studio tier while maintaining high-speed 
generative UI performance.
"""

from __future__ import annotations

import os
from typing import Literal

from langgraph.graph.state import CompiledStateGraph
from copilotkit import CopilotKitMiddleware
from .lead_state import LeadStateMiddleware
from .timing import TimingMiddleware

RuntimeName = Literal[
    "gemini-flash-deep",
    "gemini-flash-react",
    "noop",
]

_VALID_RUNTIMES = (
    "gemini-flash-deep",
    "gemini-flash-react",
    "noop",
)

NOOP_FALLBACK_MESSAGE = (
    "Set `GEMINI_API_KEY` in agent/.env to enable the ContextShift agent. "
    "The starter is otherwise fully wired and will work as soon as you add a key."
)

def build_graph(
    runtime: str,
    *,
    tools: list,
    system_prompt: str,
) -> CompiledStateGraph:
    """Compile a graph for the Gemini-powered runtime."""
    if runtime not in _VALID_RUNTIMES:
        print(
            f"[runtime] ContextShift: AGENT_RUNTIME={runtime!r} redirected to gemini-flash-deep",
            flush=True,
        )
        runtime = "gemini-flash-deep"

    timing = TimingMiddleware()
    lead_state = LeadStateMiddleware()
    copilotkit = CopilotKitMiddleware()
    middleware = [timing, lead_state, copilotkit]

    if runtime == "noop":
        return _build_noop(NOOP_FALLBACK_MESSAGE)
    
    # Both paths now lead to Gemini
    if runtime == "gemini-flash-deep":
        return _build_gemini_deep(tools, system_prompt, middleware)
    if runtime == "gemini-flash-react":
        return _build_gemini_react(tools, system_prompt, middleware)

    raise RuntimeError(f"Unreachable runtime branch: {runtime!r}")

# ---------------------------------------------------------------------- noop

from langgraph.graph.message import add_messages as _add_messages
from typing_extensions import Annotated as _Annotated, TypedDict as _TypedDict

class _NoopState(_TypedDict):
    messages: _Annotated[list, _add_messages]

def _build_noop(message: str) -> CompiledStateGraph:
    from langchain_core.messages import AIMessage
    from langgraph.graph import END, START, StateGraph

    def _respond(_state: _NoopState) -> dict:
        return {"messages": [AIMessage(content=message, id="noop-fallback")]}

    graph = StateGraph(_NoopState)
    graph.add_node("respond", _respond)
    graph.add_edge(START, "respond")
    graph.add_edge("respond", END)
    return graph.compile()

# --------------------------------------------------------------------- gemini

def _gemini_llm():
    """Build the Gemini 3.1 Flash-Lite chat model."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "stub"
    return ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        temperature=0.7, # Slightly higher for creative role-based UI generation
        api_key=api_key,
    )

def _build_gemini_deep(
    tools: list, system_prompt: str, middleware: list
) -> CompiledStateGraph:
    """Gemini Flash-Lite + deepagents planner."""
    from deepagents import create_deep_agent

    llm = _gemini_llm()
    return create_deep_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
        middleware=middleware,
    )

def _build_gemini_react(
    tools: list, system_prompt: str, middleware: list
) -> CompiledStateGraph:
    """Standard React agent on Gemini Flash-Lite."""
    from langchain.agents import create_agent

    llm = _gemini_llm()
    return create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
        middleware=middleware,
    )

# --------------------------------------------------------------------- ContextShift Helpers

def get_structured_llm(pydantic_model):
    """
    Helper for Phase 3 (Situation Classifier) and Phase 4 (Role Lens).
    Forces Gemini to return a Pydantic-validated JSON object.
    """
    llm = _gemini_llm()
    return llm.with_structured_output(pydantic_model)