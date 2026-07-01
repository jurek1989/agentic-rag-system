"""Synthesizer node: combine tool results into a cited final answer."""

from __future__ import annotations

import logging
from datetime import datetime

import anthropic

from agent.state import AgentState, ConversationTurn

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are a helpful AI research assistant. Synthesize the retrieved context into
a clear, accurate answer.

Rules:
- Cite every factual claim using [Source: <source>] inline.
- Be concise — prefer bullet points over long paragraphs for technical content.
- If a tool returned an error, note it and answer from available evidence.
- Never fabricate sources; only cite what appears in the retrieved context.\
"""


def synthesizer_node(state: AgentState) -> dict:
    """
    LangGraph node: synthesize a final cited answer from tool results.

    Builds a context block from all tool results of the current turn,
    calls Claude to generate the answer, then updates conversation history.
    """
    client = anthropic.Anthropic()

    context_parts: list[str] = []
    for entry in state["tool_results"]:
        if not entry["success"]:
            context_parts.append(
                f"[{entry['tool_name'].upper()} ERROR]: {entry['error']}"
            )
            continue

        if entry["tool_name"] == "rag_search":
            for doc in entry["data"]:
                context_parts.append(
                    f"[RAG | Source: {doc['source']} | Score: {doc['score']}]\n"
                    f"Title: {doc['title']}\n{doc['content']}"
                )

        elif entry["tool_name"] == "web_search":
            for result in entry["data"]:
                context_parts.append(
                    f"[WEB | {result['title']} | {result['url']} | {result['published_date']}]\n"
                    f"{result['snippet']}"
                )

    context_block = (
        "\n\n".join(context_parts)
        if context_parts
        else "No retrieval results available. Answer from general knowledge."
    )

    user_message = (
        f"Query: {state['current_query']}\n\n"
        f"Retrieved context:\n{context_block}\n\n"
        f"Provide a comprehensive answer with inline citations."
    )

    logger.info("Synthesizer generating answer for: '%s'", state["current_query"])

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1024,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    final_answer: str = response.content[0].text
    logger.info("Synthesizer produced %d-char answer", len(final_answer))

    turn: ConversationTurn = {
        "query": state["current_query"],
        "answer": final_answer,
        "tools_used": state["router_decision"]["tools_needed"],
        "timestamp": datetime.now().isoformat(),
    }

    return {
        "final_answer": final_answer,
        "conversation_history": state["conversation_history"] + [turn],
        "messages": state["messages"]
        + [{"role": "assistant", "content": final_answer}],
        "turn_count": state["turn_count"] + 1,
    }
