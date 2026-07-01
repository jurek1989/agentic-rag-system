"""Router node: LLM-driven query analysis and tool selection."""

from __future__ import annotations

import logging

import anthropic

from agent.state import AgentState, RouterDecision

logger = logging.getLogger(__name__)

_ROUTER_TOOLS = [
    {
        "name": "select_tools",
        "description": "Select which retrieval tools are needed to answer the user query.",
        "input_schema": {
            "type": "object",
            "properties": {
                "tools_needed": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["rag_search", "web_search"],
                    },
                    "description": (
                        "Tools to invoke. "
                        "'rag_search': internal knowledge base — use for architecture, "
                        "engineering patterns, company docs, ML concepts. "
                        "'web_search': external/current information — use for recent news, "
                        "public APIs, anything not in internal docs. "
                        "Return empty list if the query can be answered from conversation history."
                    ),
                },
                "reasoning": {
                    "type": "string",
                    "description": "One sentence explaining the tool selection.",
                },
            },
            "required": ["tools_needed", "reasoning"],
        },
    }
]

_SYSTEM_PROMPT = """\
You are a query router for an agentic RAG system.

Your job is to decide which retrieval tools to invoke for the current query:

- rag_search  → internal knowledge base: system architecture, engineering patterns,
                 LangGraph, circuit breakers, RAG design, Anthropic API usage.
- web_search  → current external information: recent releases, benchmarks, news,
                 anything that changes frequently or lives outside internal docs.
- both        → when the query needs internal context AND external validation.
- neither     → when conversation history already contains the answer, or the query
                 is a simple conversational follow-up.

Always call the select_tools function to return your decision.\
"""


def router_node(state: AgentState) -> dict:
    """
    LangGraph node: analyze the current query and decide which tools to invoke.

    Uses Claude tool_use with forced selection to get structured output.
    """
    client = anthropic.Anthropic()

    # Build context-aware message for the router
    history_lines: list[str] = []
    for i, turn in enumerate(state["conversation_history"][-3:], 1):
        history_lines.append(
            f"Turn {i} | User: {turn['query']}\n"
            f"Turn {i} | Tools used: {turn['tools_used']}\n"
            f"Turn {i} | Answer (first 150 chars): {turn['answer'][:150]}..."
        )

    user_content = state["current_query"]
    if history_lines:
        user_content = (
            "=== Recent conversation history ===\n"
            + "\n".join(history_lines)
            + f"\n\n=== Current query ===\n{state['current_query']}"
        )

    logger.info("Router analyzing: '%s'", state["current_query"])

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=256,
        system=_SYSTEM_PROMPT,
        tools=_ROUTER_TOOLS,
        tool_choice={"type": "any"},
        messages=[{"role": "user", "content": user_content}],
    )

    decision: RouterDecision = {"tools_needed": [], "reasoning": "No tool selected"}
    for block in response.content:
        if block.type == "tool_use" and block.name == "select_tools":
            decision = {
                "tools_needed": block.input["tools_needed"],
                "reasoning": block.input["reasoning"],
            }
            break

    logger.info(
        "Router decision: tools=%s | reason=%s",
        decision["tools_needed"],
        decision["reasoning"],
    )

    return {
        "router_decision": decision,
        "messages": state["messages"]
        + [{"role": "user", "content": state["current_query"]}],
    }
