"""LangGraph runner utilities for agent LLM invocations.

Provides `run_via_langgraph(...)` which executes a minimal StateGraph
containing an LLM node. Agents should call this instead of `chat_completion`
when they want the invocation to be executed and traced by LangGraph.
"""
import time
from typing import Tuple

from langgraph.graph import StateGraph

from src.core.logger import logger
from src.core.llm_client import _openai_chat
from src.utils.retry import retry


def run_via_langgraph(system_prompt: str, user_prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.2, max_tokens: int = 512) -> Tuple[str, float]:
    """Run a simple LangGraph with a single LLM node and return (text, latency).

    This mirrors the signature of `chat_completion` so agents can swap
    implementations without changing parsing/postprocessing logic.
    """

    # wrap the low-level chat call with the project's retry/backoff helper
    retrying_chat = retry(exceptions=(Exception,), tries=3, delay=1.0, backoff=2.0)(_openai_chat)

    def _llm_node(state: dict):
        text, latency = retrying_chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        logger.info("LangGraph LLM node finished in %.2fs", latency)
        return {"text": text, "latency": latency}

    g = StateGraph(dict)
    g.add_node("llm", _llm_node)
    g.set_entry_point("llm")

    compiled = g.compile()
    out = compiled.invoke({})

    return out.get("text", ""), out.get("latency", 0.0)
