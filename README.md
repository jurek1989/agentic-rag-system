# Agentic RAG System

A production-pattern agentic system built with **LangGraph** and the **Anthropic Claude API** that demonstrates:

- LLM-driven query routing (tool selection via Claude tool_use)
- RAG retrieval with mock vector search
- External web search with mock results
- Multi-turn conversation state management
- Circuit breaker pattern on every tool call

> **Portfolio / interview showcase.** Tool implementations are realistic mocks — the architecture patterns are production-grade.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                      AgentState (TypedDict)                      │
│  messages │ tool_results │ conversation_history │ cb_state │ ...  │
└──────────────────────────────────────────────────────────────────┘
                              │
                         graph.invoke()
                              │
                    ┌─────────▼─────────┐
                    │      ROUTER       │  ← Claude claude-haiku-4-5 (tool_use)
                    │  (router.py)      │    Decides: rag / web / both / none
                    └────────┬──────────┘
                             │
              ┌──────────────▼──────────────────┐
              │       Conditional Edge           │
              │  tools_needed = ["rag_search"?  │
              │                   "web_search"?] │
              └──────┬──────────────┬────────────┘
                     │              │
          ┌──────────▼──┐   ┌───────▼──────────┐
          │  RAG SEARCH │   │   WEB SEARCH     │
          │ (rag_tool)  │   │(web_search_tool) │
          │  CircuitBreaker  CircuitBreaker    │
          └──────────┬──┘   └───────┬──────────┘
                     │              │
                     └──────┬───────┘
                            │
                  ┌─────────▼──────────┐
                  │    SYNTHESIZER     │  ← Claude claude-haiku-4-5
                  │  (synthesizer.py)  │    Cites sources, updates history
                  └─────────┬──────────┘
                            │
                          END
```

### Node descriptions

| Node | File | Responsibility |
|---|---|---|
| `router` | `agent/router.py` | LLM call with forced tool_use → structured routing decision |
| `rag_search` | `agent/graph.py` + `tools/rag_tool.py` | Keyword-overlap search over mock doc store |
| `web_search` | `agent/graph.py` + `tools/web_search_tool.py` | Returns mock search results with realistic metadata |
| `synthesize` | `agent/synthesizer.py` | LLM call → cited answer, updates conversation history |

### Circuit breaker state machine

```
        failure >= threshold
CLOSED ─────────────────────► OPEN
  ▲                             │
  │  success                    │  recovery_timeout elapsed
  │                             ▼
  └──────────────────────── HALF_OPEN
         (first call decides)
```

Failures accumulate **across turns** — circuit breaker state is serialized into `AgentState.circuit_breaker_state` and restored at the start of each tool node.

---

## Setup

```bash
git clone https://github.com/jurek1989/agentic-rag-system.git
cd agentic-rag-system
pip install -r requirements.txt
export ANTHROPIC_API_KEY="your-key-here"
python main.py
```

---

## Example output

```
════════════════════════════════════════════════════════════════════════
  AGENTIC RAG SYSTEM  —  Demo Conversation
  LangGraph + Anthropic Claude + Circuit Breakers
════════════════════════════════════════════════════════════════════════

────────────────────────────────────────────────────────────────────────
  TURN 1
  Query: How does LangGraph's StateGraph work...
────────────────────────────────────────────────────────────────────────

  [ROUTER]
  Tools selected : ['rag_search']
  Reasoning      : Query is about internal LangGraph architecture documentation.

  [TOOL RESULTS]
  [✓] RAG_SEARCH @ 2025-06-01T12:00:01
       → internal/docs/langgraph-overview.md score=0.375
       → internal/docs/multi-agent-patterns.md score=0.250

  [CIRCUIT BREAKERS]
  rag_search           state=closed     failures=0

  [ANSWER]
  LangGraph's StateGraph enables stateful multi-actor LLM applications...
  [Source: internal/docs/langgraph-overview.md]
```

---

## Project structure

```
agentic-rag-system/
├── main.py                   # Entry point + 3-turn demo
├── requirements.txt
├── agent/
│   ├── state.py              # TypedDict state schema
│   ├── router.py             # LLM routing node
│   ├── synthesizer.py        # LLM answer synthesis node
│   └── graph.py              # LangGraph StateGraph wiring
├── tools/
│   ├── base.py               # BaseTool + circuit breaker integration
│   ├── rag_tool.py           # Mock RAG (keyword overlap scoring)
│   └── web_search_tool.py    # Mock web search
└── utils/
    └── circuit_breaker.py    # CircuitBreaker (CLOSED/OPEN/HALF_OPEN)
```

---

## Key design decisions

**Why LangGraph?** StateGraph gives us typed state transitions, conditional routing, and checkpointing — all needed for reliable multi-turn agents. The graph makes control flow explicit and testable.

**Why Anthropic tool_use for the router?** Forced tool selection (`tool_choice: any`) guarantees structured JSON output from the router — no prompt-engineering fragility, no regex parsing.

**Why circuit breakers per tool?** In production, the vector store and search API have independent SLAs. A failing search API should not degrade RAG — per-tool breakers isolate failures.

**Why serialize CB state into AgentState?** The circuit breaker must accumulate failures *across graph.invoke() calls*. Embedding CB state in AgentState makes persistence explicit and allows inspection/replay.
