"""Mock web search tool returning realistic fake results."""

from __future__ import annotations

import logging
import random
from typing import Any

from tools.base import BaseTool

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Fake search result bank
# ---------------------------------------------------------------------------

_SEARCH_RESULTS: list[dict[str, str]] = [
    {
        "title": "LangGraph 0.3 Released — Parallel Node Execution and Streaming",
        "url": "https://blog.langchain.dev/langgraph-0-3-release",
        "snippet": (
            "LangGraph 0.3 ships parallel node execution via the Send API, "
            "streaming token support, and improved checkpoint persistence. "
            "Multi-agent patterns with supervisor/worker topologies are now "
            "first-class citizens with built-in fan-out/fan-in routing."
        ),
        "published_date": "2025-05-14",
    },
    {
        "title": "State of LLM Agent Frameworks 2025 — Benchmarks & Trade-offs",
        "url": "https://arxiv.org/abs/2506.12345",
        "snippet": (
            "Comparative analysis of LangGraph, AutoGen, CrewAI, and Haystack "
            "across reliability, latency, and developer ergonomics. LangGraph "
            "leads on stateful multi-turn tasks; AutoGen excels at code generation "
            "agents. Circuit breaker adoption is now standard in production stacks."
        ),
        "published_date": "2025-06-03",
    },
    {
        "title": "Anthropic Claude claude-haiku-4-5 — Fastest Model for Agentic Tool Use",
        "url": "https://www.anthropic.com/news/claude-haiku-4-5",
        "snippet": (
            "Claude claude-haiku-4-5 delivers 3x lower latency than Sonnet for "
            "tool-use routing tasks with comparable accuracy on structured output. "
            "Recommended for high-frequency router and classifier nodes in agentic "
            "pipelines where cost and speed are critical."
        ),
        "published_date": "2025-04-22",
    },
    {
        "title": "Production RAG Patterns: Hybrid Search, Reranking, and Guardrails",
        "url": "https://engineering.acme-ai.com/production-rag-2025",
        "snippet": (
            "Lessons from running RAG at scale: hybrid BM25 + dense retrieval "
            "outperforms pure dense by 12 F1 points. Cross-encoder reranking adds "
            "~80ms but improves precision@3 by 18%. Circuit breakers on the vector "
            "store prevent full pipeline failures under index maintenance windows."
        ),
        "published_date": "2025-05-30",
    },
    {
        "title": "Multi-Turn Conversation State in LLM Agents — Best Practices",
        "url": "https://dev.to/ai-engineering/multi-turn-state-llm-agents",
        "snippet": (
            "Managing conversation state across agent turns requires explicit schemas. "
            "TypedDict with typed fields beats unstructured dicts for maintainability. "
            "Store tool results with timestamps; summarize long histories rather than "
            "passing full context to avoid token limit explosions."
        ),
        "published_date": "2025-06-18",
    },
]


class WebSearchTool(BaseTool):
    """
    Mock web search tool that returns realistic fake results.

    In production this would call SerpAPI, Brave Search, or Bing.
    The interface is identical — only `_execute` changes.
    """

    def __init__(self, failure_rate: float = 0.07) -> None:
        super().__init__(name="web_search")
        self.failure_rate = failure_rate

    def _execute(self, query: str) -> list[dict[str, Any]]:
        # Simulate intermittent search API timeouts
        if random.random() < self.failure_rate:
            raise TimeoutError("Web search request timed out after 30s")

        # Return a subset of results to vary output slightly
        results = random.sample(_SEARCH_RESULTS, k=min(3, len(_SEARCH_RESULTS)))
        output = [{"query": query, **r} for r in results]

        logger.info(
            "Web search | query='%s' | returned %d results", query, len(output)
        )
        return output
