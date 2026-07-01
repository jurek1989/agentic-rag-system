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
                    ┌─────────▼──────────┐
                    │      ROUTER        │  ← Claude claude-haiku-4-5 (tool_use)
                    │   (router.py)      │    forced tool_choice → structured JSON
                    └─────────┬──────────┘
                              │ conditional edge on tools_needed
              ┌───────────────┼──────────────────┐
              │               │                  │
       rag only           rag + web           web only
              │               │                  │
    ┌─────────▼──────┐        │        ┌─────────▼──────┐
    │   RAG SEARCH   │        │        │   WEB SEARCH   │
    │  [CircuitBreaker]       │        │  [CircuitBreaker]
    └─────────┬──────┘        │        └─────────┬──────┘
              │          ┌────▼────┐              │
              │          │  RAG →  │              │
              │          │  WEB    │              │
              │          │(seq.)   │              │
              │          └────┬────┘              │
              └───────────────┴───────────────────┘
                              │
                   ┌──────────▼──────────┐
                   │     SYNTHESIZER     │  ← Claude claude-haiku-4-5
                   │  (synthesizer.py)   │    cites sources, updates history
                   └──────────┬──────────┘
                              │
                            END
```

> When both tools are needed they run **sequentially** (RAG first, then web).
> Each tool node serializes its circuit breaker state back into `AgentState`
> so failure counts persist across `graph.invoke()` calls.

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

pip install -r requirements.txt        # runtime deps
pip install -r requirements-dev.txt   # adds pytest

cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY=sk-ant-...
export ANTHROPIC_API_KEY="your-key-here"

python main.py     # run the 3-turn demo
```

## Tests

No real API calls — circuit breaker and tool layers are tested in isolation.

```bash
python -m pytest tests/ -v
# 37 passed in < 1s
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
  Query: How does LangGraph's StateGraph work, and what role does typed
         state play in multi-agent orchestration?
────────────────────────────────────────────────────────────────────────

  [ROUTER]
  Tools selected : ['rag_search']
  Reasoning      : This query asks about LangGraph's StateGraph architecture
                   and typed state — internal engineering docs territory.

  [TOOL RESULTS]
  [✓] RAG_SEARCH @ 2026-07-01T14:58:40.799078
       → internal/docs/multi-agent-patterns.md score=0.429
       → internal/docs/langgraph-overview.md score=0.214

  [CIRCUIT BREAKERS]
  rag_search           state=closed     failures=0

  [ANSWER]
  LangGraph's StateGraph enables stateful multi-actor LLM applications
  by extending LangChain with cyclic computation graphs...
  [Source: internal/docs/langgraph-overview.md]

────────────────────────────────────────────────────────────────────────
  TURN 2
  Query: What are the latest developments in LLM agent frameworks in
         2025, and which tools are leading for production use?
────────────────────────────────────────────────────────────────────────

  [ROUTER]
  Tools selected : ['rag_search', 'web_search']
  Reasoning      : Needs current external info (web) + internal framework
                   context (rag) for a complete answer.

  [TOOL RESULTS]
  [✓] RAG_SEARCH @ 2026-07-01T14:58:46.420088
       → internal/docs/anthropic-tool-use.md score=0.294
       → internal/docs/langgraph-overview.md score=0.235
  [✓] WEB_SEARCH @ 2026-07-01T14:58:46.420479
       → https://arxiv.org/abs/2506.12345
       → https://www.anthropic.com/news/claude-haiku-4-5

  [CIRCUIT BREAKERS]
  rag_search           state=closed     failures=0
  web_search           state=closed     failures=0

  [ANSWER]
  LangGraph leads on stateful multi-turn tasks; AutoGen excels at code
  generation agents. Circuit breaker adoption is now standard in
  production stacks. [Source: State of LLM Agent Frameworks 2025]
  Claude Haiku 4.5 delivers 3x lower latency for routing nodes.
  [Source: Anthropic Claude claude-haiku-4-5]
```

---

## Project structure

```
agentic-rag-system/
├── main.py                   # Entry point + 3-turn demo
├── requirements.txt          # Runtime deps (anthropic, langgraph)
├── requirements-dev.txt      # + pytest
├── .env.example
├── agent/
│   ├── state.py              # TypedDict state schema
│   ├── router.py             # LLM routing node
│   ├── synthesizer.py        # LLM answer synthesis node
│   └── graph.py              # LangGraph StateGraph wiring
├── tools/
│   ├── base.py               # BaseTool abstract class + CB integration
│   ├── rag_tool.py           # Mock RAG (keyword overlap scoring)
│   └── web_search_tool.py    # Mock web search
├── utils/
│   └── circuit_breaker.py    # CircuitBreaker (CLOSED/OPEN/HALF_OPEN)
└── tests/
    ├── test_circuit_breaker.py  # 14 tests — all state transitions + serialisation
    └── test_tools.py            # 23 tests — BaseTool, RAGTool, WebSearchTool
```

---

## Key design decisions

**Why LangGraph?** StateGraph gives us typed state transitions, conditional routing, and checkpointing — all needed for reliable multi-turn agents. The graph makes control flow explicit and testable.

**Why Anthropic tool_use for the router?** Forced tool selection (`tool_choice: any`) guarantees structured JSON output from the router — no prompt-engineering fragility, no regex parsing.

**Why circuit breakers per tool?** In production, the vector store and search API have independent SLAs. A failing search API should not degrade RAG — per-tool breakers isolate failures.

**Why serialize CB state into AgentState?** The circuit breaker must accumulate failures *across graph.invoke() calls*. Embedding CB state in AgentState makes persistence explicit and allows inspection/replay.
