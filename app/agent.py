"""LangGraph ReAct sales agent.
Memory: Postgres-persisted (survives restarts) when DATABASE_URL is set,
otherwise in-memory (MemorySaver) so the demo runs with zero infra.
Streaming is driven from main.py via `graph.astream(..., stream_mode="messages")`."""
from contextlib import asynccontextmanager
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from .config import get_settings
from .prompts import SYSTEM_PROMPT
from .tools import TOOLS

s = get_settings()

# A dummy key keeps ChatOpenAI construction from raising when running the
# no-key MOCK demo; the real key is required for actual completions.
_llm = ChatOpenAI(
    model=s.agent_model,
    api_key=s.openai_api_key or "sk-demo-not-set",
    temperature=0.3,
    streaming=True,
    # 90% cache discount kicks in automatically on the repeated system prompt
)

_graph = None  # compiled lazily with a live checkpointer


def _build(checkpointer):
    return create_react_agent(
        model=_llm, tools=TOOLS, prompt=SYSTEM_PROMPT, checkpointer=checkpointer,
    )


@asynccontextmanager
async def lifespan_agent():
    """Open the memory backend for the app lifetime, then compile the graph."""
    global _graph
    if s.database_url:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        async with AsyncPostgresSaver.from_conn_string(s.database_url) as saver:
            await saver.setup()
            _graph = _build(saver)
            yield
            _graph = None
    else:
        from langgraph.checkpoint.memory import MemorySaver
        _graph = _build(MemorySaver())
        yield
        _graph = None


def get_graph():
    if _graph is None:
        raise RuntimeError("agent not initialised — call within lifespan")
    return _graph
