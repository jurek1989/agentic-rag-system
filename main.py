"""Entry point — runs a 3-turn demo conversation through the agentic RAG system."""

from __future__ import annotations

import logging
import sys

from agent.graph import build_graph
from agent.state import AgentState

# Internal agent reasoning goes to stderr so demo output stays clean on stdout
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)-30s] %(levelname)s: %(message)s",
    stream=sys.stderr,
)

_DEMO_QUERIES = [
    # Turn 1 — internal knowledge base query
    "How does LangGraph's StateGraph work, and what role does typed state play in multi-agent orchestration?",
    # Turn 2 — current external information
    "What are the latest developments in LLM agent frameworks in 2025, and which tools are leading for production use?",
    # Turn 3 — follow-up using conversation history + both sources
    "Based on what we discussed, how would you combine the RAG architecture with the circuit breaker pattern for a production-grade agentic system?",
]


def _print_separator(char: str = "─", width: int = 72) -> None:
    print(char * width)


def _print_tool_results(state: AgentState) -> None:
    results = state["tool_results"]
    if not results:
        print("  (no tools invoked)")
        return
    for r in results:
        status = "✓" if r["success"] else "✗"
        print(f"  [{status}] {r['tool_name'].upper()} @ {r['timestamp']}")
        if r["success"] and r["data"]:
            for item in r["data"][:2]:  # show first 2 hits
                src = item.get("source") or item.get("url", "")
                score = f" score={item['score']:.3f}" if "score" in item else ""
                print(f"       → {src}{score}")
        elif r["error"]:
            print(f"       ERROR: {r['error']}")


def _print_circuit_breakers(state: AgentState) -> None:
    cb = state["circuit_breaker_state"]
    if not cb:
        print("  (no circuit breaker data yet)")
        return
    for tool_name, s in cb.items():
        print(f"  {tool_name:20s} state={s['state']:10s} failures={s['failure_count']}")


def run_demo() -> None:
    """Execute a 3-turn demonstration of the agentic RAG system."""
    print()
    _print_separator("═")
    print("  AGENTIC RAG SYSTEM  —  Demo Conversation")
    print("  LangGraph + Anthropic Claude + Circuit Breakers")
    _print_separator("═")

    graph = build_graph()

    # Initial empty state — all fields must be present (TypedDict)
    state: AgentState = {
        "messages": [],
        "tool_results": [],
        "conversation_history": [],
        "circuit_breaker_state": {},
        "turn_count": 0,
        "current_query": "",
        "router_decision": {"tools_needed": [], "reasoning": ""},
        "final_answer": "",
    }

    for query in _DEMO_QUERIES:
        turn_num = state["turn_count"] + 1
        print(f"\n{'─' * 72}")
        print(f"  TURN {turn_num}")
        print(f"  Query: {query}")
        _print_separator()

        # Reset per-turn fields before invoking the graph
        state = graph.invoke(
            {
                **state,
                "current_query": query,
                "tool_results": [],
                "router_decision": {"tools_needed": [], "reasoning": ""},
                "final_answer": "",
            }
        )

        # ── Routing decision ────────────────────────────────────────────────
        rd = state["router_decision"]
        print(f"\n  [ROUTER]")
        print(f"  Tools selected : {rd['tools_needed'] or ['none']}")
        print(f"  Reasoning      : {rd['reasoning']}")

        # ── Tool results ────────────────────────────────────────────────────
        print(f"\n  [TOOL RESULTS]")
        _print_tool_results(state)

        # ── Circuit breaker status ──────────────────────────────────────────
        print(f"\n  [CIRCUIT BREAKERS]")
        _print_circuit_breakers(state)

        # ── Final answer ────────────────────────────────────────────────────
        print(f"\n  [ANSWER]")
        for line in state["final_answer"].splitlines():
            print(f"  {line}")

    print(f"\n{'═' * 72}")
    print(f"  Demo complete — {state['turn_count']} turns processed.")
    print(f"{'═' * 72}\n")


if __name__ == "__main__":
    run_demo()
