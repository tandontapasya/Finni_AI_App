"""LangGraph subgraph for Financial Q&A.

Nodes: retrieval -> prompt_build -> llm -> postprocess -> fallback

This file exposes `run_financial_qa_graph(...)` which returns the
normalized agent response dict.
"""
import json
import time
from typing import Dict, Any, List

from langgraph.graph import StateGraph

from src.core.logger import logger
from src.core.llm_client import _openai_chat
from src.utils.retry import retry
from src.core.validation import validate_and_normalize


def run_financial_qa_graph(retriever, query: str, ctx, user_profile, system_prompt: str, model: str, temperature: float, max_tokens: int) -> Dict[str, Any]:
    """Execute the financial QA pipeline inside a small LangGraph wrapper.

    Returns normalized response dict.
    """

    def _pipeline(state: dict):
        # retrieval
        try:
            docs = retriever.get_context(query)
        except Exception as e:
            logger.warning("RAG retrieval failed inside graph: %s", e)
            docs = []

        # prompt build
        rag_block = retriever.to_prompt_block(docs) if docs else "No relevant educational documents found."

        # Guard rail: if no relevant docs found in the PDF/FAISS indexes, do NOT call the general LLM
        # to answer from world knowledge — instead return a guarded response indicating no answer
        # can be provided from the supplied documents.
        if not docs:
            logger.info("[FG] No relevant docs found for query '%s' — enforcing RAG-only guard rail.", query)
            return {
                "answer": "I couldn't find information about that in the provided documents.",
                "sources": [],
                "confidence": 0.0,
                "disclaimer": "I can try to answer from general knowledge if you'd like, but I won't do that unless you ask.",
                "guardrail": "no_relevant_docs"
            }

        # Log conversation context and rag block to aid follow-up resolution debugging
        try:
            conv_text = ctx.as_text()
        except Exception:
            conv_text = "<unable to render conversation>"

        logger.info("[FG] Conversation context for query '%s': %s", query, conv_text)
        logger.debug("[FG] RAG block:\n%s", rag_block)

        payload = {
            "query": query,
            "conversation_context": conv_text,
            "user_profile": user_profile.to_dict(),
            "rag_context": rag_block
        }

        logger.info("[FG] LLM payload for query '%s' (truncated): %s", query, str(payload)[:1000])

        # llm node (with retry)
        retrying_chat = retry(exceptions=(Exception,), tries=3, delay=1.0, backoff=2.0)(_openai_chat)
        start = time.time()
        try:
            raw, latency = retrying_chat(
                system_prompt=system_prompt,
                user_prompt=json.dumps(payload),
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            logger.info("[FG] LLM raw response (truncated): %s", (raw or "")[0:1000])
        except Exception as e:
            logger.exception("LLM node failed inside graph: %s", e)
            # fallback
            return {
                "answer": "Financial analysis unavailable.",
                "sources": [d.get("source") for d in docs] if docs else [],
                "confidence": 0.2,
                "disclaimer": "Educational only — not financial, tax, or legal advice."
            }

        # postprocess
        parsed = None
        try:
            parsed = json.loads(raw)
        except Exception:
            # attempt salvage
            try:
                start_i = raw.find("{")
                end_i = raw.rfind("}") + 1
                if start_i != -1 and end_i > start_i:
                    parsed = json.loads(raw[start_i:end_i])
            except Exception:
                parsed = None

        if not parsed:
            logger.warning("LLM returned non-JSON inside graph; using fallback.")
            return {
                "answer": "Unable to answer this right now.",
                "sources": [d.get("source") for d in docs] if docs else [],
                "confidence": 0.2,
                "disclaimer": "Educational only — not financial, tax, or legal advice."
            }

        # validate and normalize
        valid, errors, normalized = validate_and_normalize(parsed, "financial_qa")
        logger.info("[FG] Parsed LLM output keys: %s", list(parsed.keys()) if isinstance(parsed, dict) else type(parsed))
        if errors:
            logger.debug("[FG] Validation errors: %s", errors)
        normalized.setdefault("sources", [d.get("source") for d in docs])
        normalized.setdefault("disclaimer", "Educational only — not financial, tax, or legal advice.")

        # Detect and log pronoun-based follow-ups resolution (simple heuristic)
        try:
            qlow = query.lower()
            if any(p in qlow for p in [" this", " it", " that", " these", " those"]):
                resolved = None
                for turn in reversed(getattr(ctx, "history", [])):
                    a = turn.get("assistant", "").lower()
                    if "etf" in a or "exchange-traded" in a:
                        resolved = "ETF"
                        break
                logger.info("[FG] Follow-up pronoun detected in query '%s'. Resolved to: %s", query, resolved)
        except Exception:
            logger.exception("[FG] Error while detecting follow-up resolution")

        # update memory + profile
        logger.info("[FG] Adding turn to conversation. user='%s' assistant(first100)='%s'", query, normalized.get("answer", "")[0:100])
        ctx.add_turn(query, normalized.get("answer", ""))
        user_profile.update(normalized.get("learned_topics", {}))

        return normalized

    g = StateGraph(dict)
    g.add_node("pipeline", _pipeline)
    g.set_entry_point("pipeline")

    compiled = g.compile()
    out = compiled.invoke({})
    return out or {}
