"""LangGraph StateGraph definition — wires together all agent nodes."""

from __future__ import annotations

import logging
from datetime import datetime

from langgraph.graph import END, StateGraph

from agent.router import router_node
from agent.state import AgentState, ToolResultEntry
from agent.synthesizer import synthesizer_node
from tools.rag_tool import RAGTool
from tools.web_search_tool import WebSearchTool

logger = logging.getLogger(__name__)

# Module-level tool instances; circuit breaker state is serialized into
# AgentState so persistence is explicit and inspectable.
_rag_tool = RAGTool()
_web_tool = WebSearchTool()


def _rag_node(state: AgentState) -> dict:
    """LangGraph node: execute RAG search with circuit breaker."""
    cb_snapshot = state["circuit_breaker_state"].get("rag_search")
    if cb_snapshot:
        _rag_tool.circuit_breaker.from_dict(cb_snapshot)

    logger.info("RAG node | query='%s'", state["current_query"])
    result = _rag_tool.run(state["current_query"])

    entry: ToolResultEntry = {
        "tool_name": "rag_search",
        "query": state["current_query"],
        "success": result.success,
        "data": result.data,
        "error": result.error,
        "timestamp": datetime.now().isoformat(),
    }

    return {
        "tool_results": state["tool_results"] + [entry],
        "circuit_breaker_state": {
            **state["circuit_breaker_state"],
            "rag_search": _rag_tool.circuit_breaker.to_dict(),
        },
    }


def _web_node(state: AgentState) -> dict:
    """LangGraph node: execute web search with circuit breaker."""
    cb_snapshot = state["circuit_breaker_state"].get("web_search")
    if cb_snapshot:
        _web_tool.circuit_breaker.from_dict(cb_snapshot)

    logger.info("Web search node | query='%s'", state["current_query"])
    result = _web_tool.run(state["current_query"])

    entry: ToolResultEntry = {
        "tool_name": "web_search",
        "query": state["current_query"],
        "success": result.success,
        "data": result.data,
        "error": result.error,
        "timestamp": datetime.now().isoformat(),
    }

    return {
        "tool_results": state["tool_results"] + [entry],
        "circuit_breaker_state": {
            **state["circuit_breaker_state"],
            "web_search": _web_tool.circuit_breaker.to_dict(),
        },
    }


# ---------------------------------------------------------------------------
# Conditional routing functions (used as LangGraph edge conditions)
# ---------------------------------------------------------------------------


def _after_router(state: AgentState) -> str:
    """After routing: go to rag_search, web_search, or synthesize directly."""
    tools = state["router_decision"]["tools_needed"]
    if "rag_search" in tools:
        return "rag_search"
    if "web_search" in tools:
        return "web_search"
    return "synthesize"


def _after_rag(state: AgentState) -> str:
    """After RAG: chain to web_search if both tools are needed."""
    if "web_search" in state["router_decision"]["tools_needed"]:
        return "web_search"
    return "synthesize"


# ---------------------------------------------------------------------------
# Graph factory
# ---------------------------------------------------------------------------


def build_graph() -> StateGraph:
    """
    Build and compile the agent StateGraph.

    Flow:
        START → router → [rag_search →] [web_search →] synthesize → END

    The router's conditional edge makes rag_search and web_search optional.
    When both are selected they run sequentially (rag first, then web).
    """
    graph: StateGraph = StateGraph(AgentState)

    graph.add_node("router", router_node)
    graph.add_node("rag_search", _rag_node)
    graph.add_node("web_search", _web_node)
    graph.add_node("synthesize", synthesizer_node)

    graph.set_entry_point("router")

    graph.add_conditional_edges(
        "router",
        _after_router,
        {
            "rag_search": "rag_search",
            "web_search": "web_search",
            "synthesize": "synthesize",
        },
    )
    graph.add_conditional_edges(
        "rag_search",
        _after_rag,
        {
            "web_search": "web_search",
            "synthesize": "synthesize",
        },
    )
    graph.add_edge("web_search", "synthesize")
    graph.add_edge("synthesize", END)

    return graph.compile()
