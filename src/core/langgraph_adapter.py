"""Small adapter to route LLM calls through a tiny LangGraph subgraph.

This provides a single entrypoint `chat_via_langgraph(...)` so callers
can execute an LLM call under LangGraph execution and gain a graph
trace/backbone for future expansion.

Note: This adapter keeps the actual model call simple (uses OpenAI client)
and is intentionally lightweight — it's a bridge, not a full migration.
"""
import os
import time
from typing import Tuple

from langgraph.graph import StateGraph

from openai import OpenAI
from src.core.config import CONFIG
from src.core.logger import logger


def _build_client():
    key = os.getenv("OPENAI_API_KEY") or CONFIG["llm"].get("openai_api_key")
    if not key:
        logger.warning("OPENAI_API_KEY not set for LangGraph adapter.")
    return OpenAI(api_key=key)


def chat_via_langgraph(system_prompt: str, user_prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.2, max_tokens: int = 512) -> Tuple[str, float]:
    """Execute a single chat completion inside a minimal LangGraph and return (text, latency).

    This compiles a very small StateGraph with a single node that performs
    the OpenAI call. Using LangGraph here allows capturing a graph trace
    and makes it easier to extend the node with tool calls, streaming,
    or retries at the graph level later.
    """

    client = _build_client()

    def _llm_node(state: dict):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        start = time.time()
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency = time.time() - start
        text = resp.choices[0].message.content

        logger.info("LangGraph LLM node finished in %.2fs", latency)
        return {"text": text, "latency": latency}

    g = StateGraph(dict)
    g.add_node("llm", _llm_node)
    g.set_entry_point("llm")

    compiled = g.compile()
    out = compiled.invoke({})

    return out["text"], out.get("latency", 0.0)
