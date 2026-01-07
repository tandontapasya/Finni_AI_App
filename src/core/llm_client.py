# src/core/llm_client.py
import os
import time
from typing import Tuple, List

import openai
from openai import OpenAI

from src.core.config import CONFIG
from src.core.logger import logger
from src.utils.retry import retry

from openai.types.chat import (
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam
)

OPENAI_KEY = os.getenv("OPENAI_API_KEY") or CONFIG["llm"].get("openai_api_key")
if OPENAI_KEY:
    openai.api_key = OPENAI_KEY
else:
    logger.warning("OPENAI_API_KEY not set. Set it in .env or config.yaml")

client = OpenAI(api_key=OPENAI_KEY)


def _openai_chat(system_prompt: str, user_prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.2, max_tokens: int = 512):
    """Low-level OpenAI chat call used by LangGraph nodes and runners.

    Returns (text, latency_seconds).
    """
    messages: List[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=system_prompt),
        ChatCompletionUserMessageParam(role="user", content=user_prompt),
    ]

    start = time.time()

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    latency = time.time() - start
    text = response.choices[0].message.content
    return text, latency

@retry(exceptions=(Exception,), tries=3, delay=1.0, backoff=2.0)
def chat_completion(system_prompt: str, user_prompt: str, model: str="gpt-4o-mini", temperature: float=0.2, max_tokens: int=512) -> Tuple[str, float]:
    """
    Calls OpenAI ChatCompletion and returns (text, latency_seconds).
    """
    # Direct low-level OpenAI call (no LangGraph delegation).
    text, latency = _openai_chat(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    logger.info(f"LLM call finished in {latency:.2f}s")
    return text, latency
