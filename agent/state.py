"""Typed state schema for the LangGraph agent."""

from __future__ import annotations

from typing import Any, TypedDict


class ToolResultEntry(TypedDict):
    """Serialized record of a single tool invocation stored in agent state."""

    tool_name: str
    query: str
    success: bool
    data: Any
    error: str | None
    timestamp: str


class RouterDecision(TypedDict):
    """Structured output from the router node."""

    tools_needed: list[str]  # subset of ["rag_search", "web_search"]
    reasoning: str


class ConversationTurn(TypedDict):
    """Summary of one completed agent turn, stored in history."""

    query: str
    answer: str
    tools_used: list[str]
    timestamp: str


class AgentState(TypedDict):
    """
    Full state of the agent, threaded through every LangGraph node.

    Fields:
        messages: Raw message list in Anthropic API format (tracks the
            conversation as seen by the LLM — grows across turns).
        tool_results: Results from the current turn's tool calls.
            Cleared at the start of each new turn.
        conversation_history: High-level summary of all previous turns.
            Used by the router for context-aware routing decisions.
        circuit_breaker_state: Serialized circuit breaker state per tool,
            keyed by tool name.  Persisted here so failure counts survive
            across graph.invoke() calls.
        turn_count: Number of completed turns.
        current_query: The query being processed in the current turn.
        router_decision: The routing decision for the current turn.
        final_answer: The synthesized answer for the current turn.
    """

    messages: list[dict[str, Any]]
    tool_results: list[ToolResultEntry]
    conversation_history: list[ConversationTurn]
    circuit_breaker_state: dict[str, dict[str, Any]]
    turn_count: int
    current_query: str
    router_decision: RouterDecision
    final_answer: str
