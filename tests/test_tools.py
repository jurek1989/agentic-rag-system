"""Unit tests for RAG and web search tools."""

from __future__ import annotations

import unittest

from tools.base import BaseTool, ToolResult
from tools.rag_tool import RAGTool, _keyword_score, _DOCUMENTS
from tools.web_search_tool import WebSearchTool
from utils.circuit_breaker import CircuitState


# ── Helpers ──────────────────────────────────────────────────────────────────


class _AlwaysFailTool(BaseTool):
    def _execute(self, query: str) -> list:
        raise ConnectionError("simulated failure")


class _AlwaysSucceedTool(BaseTool):
    def _execute(self, query: str) -> str:
        return f"result for: {query}"


# ── BaseTool tests ────────────────────────────────────────────────────────────


class TestBaseTool(unittest.TestCase):

    def test_run_returns_tool_result_on_success(self):
        tool = _AlwaysSucceedTool("ok_tool")
        result = tool.run("hello")
        self.assertIsInstance(result, ToolResult)
        self.assertTrue(result.success)
        self.assertEqual(result.data, "result for: hello")
        self.assertIsNone(result.error)
        self.assertEqual(result.tool_name, "ok_tool")

    def test_run_returns_failed_tool_result_on_exception(self):
        tool = _AlwaysFailTool("fail_tool")
        result = tool.run("hello")
        self.assertIsInstance(result, ToolResult)
        self.assertFalse(result.success)
        self.assertIsNone(result.data)
        self.assertIn("simulated failure", result.error)

    def test_run_never_raises(self):
        tool = _AlwaysFailTool("fail_tool")
        # Should not raise even after circuit opens
        for _ in range(10):
            result = tool.run("q")
            self.assertIsInstance(result, ToolResult)

    def test_circuit_opens_after_threshold_failures(self):
        tool = _AlwaysFailTool("fail_tool", failure_threshold=3)
        for _ in range(3):
            tool.run("q")
        self.assertEqual(tool.circuit_breaker.state, CircuitState.OPEN)

    def test_circuit_breaker_error_captured_in_result(self):
        tool = _AlwaysFailTool("fail_tool", failure_threshold=1)
        tool.run("q")  # opens the circuit
        result = tool.run("q")  # rejected by CB
        self.assertFalse(result.success)
        self.assertIn("OPEN", result.error)


# ── keyword_score tests ───────────────────────────────────────────────────────


class TestKeywordScore(unittest.TestCase):

    def test_perfect_match(self):
        doc = {"title": "foo bar", "content": "baz qux"}
        score = _keyword_score("foo bar baz qux", doc)
        self.assertAlmostEqual(score, 1.0)

    def test_no_match(self):
        doc = {"title": "python django", "content": "web framework"}
        score = _keyword_score("orbital mechanics satellite", doc)
        self.assertEqual(score, 0.0)

    def test_partial_match(self):
        doc = {"title": "LangGraph overview", "content": "stateful agents"}
        score = _keyword_score("LangGraph stateful something_else", doc)
        # 2 out of 3 query words match
        self.assertAlmostEqual(score, 2 / 3)

    def test_empty_query(self):
        doc = _DOCUMENTS[0]
        score = _keyword_score("", doc)
        self.assertEqual(score, 0.0)

    def test_case_insensitive(self):
        doc = {"title": "LangGraph", "content": "StateGraph"}
        score_lower = _keyword_score("langgraph stategraph", doc)
        score_upper = _keyword_score("LANGGRAPH STATEGRAPH", doc)
        self.assertEqual(score_lower, score_upper)


# ── RAGTool tests ─────────────────────────────────────────────────────────────


class TestRAGTool(unittest.TestCase):

    def setUp(self):
        self.tool = RAGTool(top_k=3, failure_rate=0.0)

    def test_returns_list_of_dicts(self):
        results = self.tool._execute("LangGraph agent")
        self.assertIsInstance(results, list)
        for r in results:
            self.assertIn("content", r)
            self.assertIn("source", r)
            self.assertIn("score", r)
            self.assertIn("title", r)
            self.assertIn("doc_id", r)

    def test_results_sorted_by_score_descending(self):
        results = self.tool._execute("RAG retrieval embeddings")
        for i in range(len(results) - 1):
            self.assertGreaterEqual(results[i]["score"], results[i + 1]["score"])

    def test_top_k_respected(self):
        for k in (1, 2, 3):
            tool = RAGTool(top_k=k, failure_rate=0.0)
            results = tool._execute("LangGraph circuit breaker RAG pattern")
            self.assertLessEqual(len(results), k)

    def test_scores_positive(self):
        results = self.tool._execute("LangGraph state agent")
        self.assertTrue(all(r["score"] > 0 for r in results))

    def test_zero_score_results_excluded(self):
        results = self.tool._execute("xyzzy frobnicator quux")
        self.assertEqual(results, [])

    def test_forced_failure_rate(self):
        tool = RAGTool(failure_rate=1.0)
        with self.assertRaises(ConnectionError):
            tool._execute("anything")

    def test_run_wraps_failure_in_tool_result(self):
        tool = RAGTool(failure_rate=1.0)
        result = tool.run("anything")
        self.assertFalse(result.success)
        self.assertIsNotNone(result.error)

    def test_circuit_breaker_wired_to_tool(self):
        tool = RAGTool(failure_rate=1.0)
        tool.circuit_breaker.failure_threshold = 3
        for _ in range(3):
            tool.run("q")
        self.assertEqual(tool.circuit_breaker.state, CircuitState.OPEN)


# ── WebSearchTool tests ───────────────────────────────────────────────────────


class TestWebSearchTool(unittest.TestCase):

    def setUp(self):
        self.tool = WebSearchTool(failure_rate=0.0)

    def test_returns_list_of_results(self):
        results = self.tool._execute("LLM agents 2025")
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)

    def test_result_has_required_fields(self):
        results = self.tool._execute("anything")
        for r in results:
            self.assertIn("title", r)
            self.assertIn("url", r)
            self.assertIn("snippet", r)
            self.assertIn("published_date", r)
            self.assertIn("query", r)

    def test_query_propagated_to_results(self):
        results = self.tool._execute("my specific query")
        for r in results:
            self.assertEqual(r["query"], "my specific query")

    def test_forced_failure(self):
        tool = WebSearchTool(failure_rate=1.0)
        with self.assertRaises(TimeoutError):
            tool._execute("anything")

    def test_run_captures_failure(self):
        tool = WebSearchTool(failure_rate=1.0)
        result = tool.run("q")
        self.assertFalse(result.success)


if __name__ == "__main__":
    unittest.main()
