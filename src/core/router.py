from .prompts import ROUTER_SYSTEM_PROMPT, ROUTER_SYSTEM_PROMPT_HEURISTIC, ROUTER_SYSTEM_PROMPT_MINIMAL
import json
from src.core.config import CONFIG
from src.core.logger import logger
from src.core.prompts import ROUTER_SYSTEM_PROMPT
from src.core.llm_client import chat_completion

def router_node(state):
    query = state["query"]
    ctx = state["context"]

    memory_summary = ctx.summarize_for_router()

    logger.error("ROUTER INPUT QUERY: %s", query)
    logger.error("ROUTER MEMORY SUMMARY:\n%s", memory_summary)

    user_prompt = (
        f"Conversation context:\n{memory_summary}\n\n"
        f"User query:\n{query}"
    )


    # Switch between heuristic and minimal prompt here:
    # prompt_choice = ROUTER_SYSTEM_PROMPT_HEURISTIC  # rule-based
    prompt_choice = ROUTER_SYSTEM_PROMPT_MINIMAL    # LLM-autonomous

    try:
        text, latency = chat_completion(
            system_prompt=prompt_choice,
            user_prompt=user_prompt,
            model=CONFIG["llm"].get("model"),
            temperature=0.0,
            max_tokens=256,
        )
    except Exception as e:
        logger.exception("Router LLM call failed: %s", e)
        text = ""

    logger.error("ROUTER RAW OUTPUT:\n%s", text)

    parsed = {}
    try:
        parsed = json.loads(text)
        route = parsed.get("route", "default")

        logger.error("ROUTER RAW OUTPUT:\n%s", route)

    except Exception:
        # If the router LLM fails to return JSON, fall back to the default route
        parsed = {}
        route = "default"

    logger.error(f"ROUTER DECISION → {route}")  # 🔥 TEMP

    # Accept both singular/plural and the 'fallback' keyword returned by the router LLM.
    if route not in {"financial_qa", "market", "news", "tax", "goal", "portfolio", "fallback", "default"}:
        route = "default"

    # If portfolio route and input after prefix is valid JSON, override clean_query
    if route == "portfolio":
        prefix = "portfolio"
        if query.lower().startswith(prefix):
            possible_json = query[len(prefix):].strip()
            try:
                json.loads(possible_json)
                return {"route": route, "clean_query": possible_json}
            except Exception:
                pass
    return {
        "route": route,
        "clean_query": parsed.get("clean_query", query)
    }

def router_fn(state):
    return state["route"]
