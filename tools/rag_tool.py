"""Mock RAG tool: keyword-overlap similarity over an in-memory document store."""

from __future__ import annotations

import logging
import random
from typing import Any

from tools.base import BaseTool

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Fake internal document store
# ---------------------------------------------------------------------------

_DOCUMENTS: list[dict[str, str]] = [
    {
        "id": "doc_001",
        "title": "LangGraph: Building Stateful Agentic Systems",
        "content": (
            "LangGraph is a library for building stateful, multi-actor applications "
            "with LLMs. It extends LangChain by enabling cyclic computation graphs "
            "via the StateGraph class. Nodes represent computation steps; edges define "
            "control flow, including conditional branching based on agent decisions. "
            "State is a TypedDict that flows through every node and accumulates updates."
        ),
        "source": "internal/docs/langgraph-overview.md",
        "category": "engineering",
    },
    {
        "id": "doc_002",
        "title": "Circuit Breaker Pattern for Resilient Microservices",
        "content": (
            "The circuit breaker pattern prevents cascade failures by wrapping external "
            "calls. States: CLOSED (normal), OPEN (failing — reject immediately), "
            "HALF_OPEN (testing recovery). Thresholds: failure_threshold=3-5 failures "
            "to open, recovery_timeout=30-120s before probing. Implement per-dependency "
            "so a failing vector store does not degrade LLM calls."
        ),
        "source": "internal/docs/circuit-breaker-pattern.md",
        "category": "architecture",
    },
    {
        "id": "doc_003",
        "title": "RAG Architecture: Retrieval-Augmented Generation",
        "content": (
            "RAG combines a retrieval step with a generative model. The retrieval step "
            "uses embedding similarity search (FAISS, Pinecone, Weaviate) to fetch the "
            "top-k relevant document chunks. The generative step conditions on retrieved "
            "context to produce grounded, cited answers. Key hyperparameters: chunk_size "
            "(256-512 tokens), top_k (3-5), similarity threshold (>0.75 cosine)."
        ),
        "source": "internal/docs/rag-architecture.md",
        "category": "ml",
    },
    {
        "id": "doc_004",
        "title": "Anthropic Claude API — Tool Use Guide",
        "content": (
            "Claude supports tool use via the `tools` parameter in the Messages API. "
            "Define tools with `name`, `description`, and `input_schema` (JSON Schema). "
            "Claude returns `tool_use` content blocks when it decides to call a tool. "
            "Execute the tool and return a `tool_result` message to continue the turn. "
            "Use `tool_choice={type: any}` to force tool selection for structured output."
        ),
        "source": "internal/docs/anthropic-tool-use.md",
        "category": "engineering",
    },
    {
        "id": "doc_005",
        "title": "Multi-Agent Orchestration Patterns",
        "content": (
            "Common multi-agent topologies: supervisor/worker, hierarchical agents, "
            "peer-to-peer. State management is critical — use TypedDict with explicit "
            "fields for messages, tool results, and circuit breaker state. "
            "LangGraph StateGraph enables reliable state transitions with typed edges "
            "and conditional routing. Persist circuit breaker state in agent state so "
            "failures accumulate correctly across turns."
        ),
        "source": "internal/docs/multi-agent-patterns.md",
        "category": "architecture",
    },
    {
        "id": "doc_006",
        "title": "Vector Embeddings and Semantic Search",
        "content": (
            "Sentence-transformers (all-MiniLM-L6-v2) and OpenAI text-embedding-3-small "
            "are standard embedding models. FAISS provides efficient approximate nearest "
            "neighbour search. Cosine similarity is the standard metric. Chunk size "
            "256-512 tokens balances context richness and precision. Reranking with a "
            "cross-encoder improves precision at the cost of latency."
        ),
        "source": "internal/docs/vector-search.md",
        "category": "ml",
    },
]


def _keyword_score(query: str, doc: dict[str, str]) -> float:
    """
    Compute a deterministic relevance score via keyword overlap.

    This simulates cosine similarity over TF-IDF vectors without
    requiring actual embeddings — sufficient for architectural demo.
    """
    query_tokens = set(query.lower().split())
    doc_text = f"{doc['title']} {doc['content']}".lower()
    doc_tokens = set(doc_text.split())
    if not query_tokens:
        return 0.0
    return len(query_tokens & doc_tokens) / len(query_tokens)


class RAGTool(BaseTool):
    """
    Mock RAG tool that performs keyword-overlap search over a fake doc store.

    In production this would call a real vector index (Pinecone / Weaviate /
    FAISS). The interface is identical — only `_execute` changes.
    """

    def __init__(self, top_k: int = 3, failure_rate: float = 0.05) -> None:
        super().__init__(name="rag_search")
        self.top_k = top_k
        self.failure_rate = failure_rate

    def _execute(self, query: str) -> list[dict[str, Any]]:
        # Simulate intermittent vector store connectivity issues
        if random.random() < self.failure_rate:
            raise ConnectionError(
                "RAG index unavailable — vector store connection timed out"
            )

        scored = [
            {
                "content": doc["content"],
                "source": doc["source"],
                "title": doc["title"],
                "score": round(_keyword_score(query, doc), 4),
                "doc_id": doc["id"],
            }
            for doc in _DOCUMENTS
        ]
        scored.sort(key=lambda x: x["score"], reverse=True)
        results = [r for r in scored[: self.top_k] if r["score"] > 0.0]

        logger.info(
            "RAG search | query='%s' | returned %d/%d results",
            query,
            len(results),
            self.top_k,
        )
        return results
