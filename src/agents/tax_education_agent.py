
"""
TaxEducationAgent module: Provides educational tax explanations using LLM and optional RAG.
"""

import json
from typing import Dict, Any, Optional

from src.agents.base_agent import BaseAgent
from src.core.config import CONFIG
from src.core.logger import logger
from src.core.prompts import TAX_EDUCATION_SYSTEM_PROMPT
from src.core.langgraph_runner import run_via_langgraph


class TaxEducationAgent(BaseAgent):
    """
    Production-ready Tax Education Agent.

    Aligned with BaseAgent + LangGraph:
    - Uses run(query, ctx, profile) entrypoint
    - Supports RAG (optional)
    - JSON-only output
    - Safe, educational-only tax explanations
    """

    def __init__(self, retriever):
        super().__init__(use_rag=True, retriever=retriever)
        self.llm_model = CONFIG["llm"]["model"]
        self.temperature = CONFIG["llm"]["temperature"]
        self.max_tokens = CONFIG["llm"]["max_tokens"]

    # ----------------------------------------------------
    # BaseAgent required method
    # ----------------------------------------------------
    def system_prompt(self) -> str:
        return TAX_EDUCATION_SYSTEM_PROMPT

    # ----------------------------------------------------
    # BaseAgent required method
    # ----------------------------------------------------
    def extract_profile_updates(self, llm_output: Dict[str, Any]) -> Dict[str, Any]:
        """
        Tax agent does NOT update the user profile.
        """
        return {}

    # ----------------------------------------------------
    # MAIN ENTRY USED BY ORCHESTRATOR
    # ----------------------------------------------------
    def run(self, query: str, ctx, user_profile) -> Dict[str, Any]:
        """
        Entry point required by LangGraph.
        Equivalent of previously `.explain()`
        """
        query = query.strip()
        if not query:
            return self._fallback_response("Empty query.")

        # MEMORY block (BaseAgent memory object exists)
        memory_context = ctx.as_text()

        # RAG retrieval (BaseAgent handles the retriever)
        rag_docs = self.retriever.get_context(query)
        rag_block = self.retriever.to_prompt_block(rag_docs)

        payload = {
            "query": query,
            "conversation_context": memory_context,
            "user_profile": user_profile.to_dict(),
            "rag_context": rag_block,
            "rules": {
                "advice_boundary": "Educational only — no legal or tax advice.",
                "format": "Return ONLY valid JSON."
            }
        }

        try:
            llm_raw, latency = run_via_langgraph(
                system_prompt=self.system_prompt(),
                user_prompt=json.dumps(payload),
                model=self.llm_model,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )

            logger.info(f"[TAX] TaxEducationAgent latency: {latency:.2f}s")
            logger.debug(f"[TAX] LLM raw output: {llm_raw}")
            parsed = self._safe_json_load(llm_raw)
            logger.info(f"[TAX] Parsed LLM output: {parsed}")
            if not parsed:
                logger.warning("[TAX] Agent: LLM returned invalid JSON.")
                return self._fallback_response(query)

            # Save memory
            ctx.add_turn(query, parsed.get("answer", ""))

            return parsed

        except Exception as e:
            logger.exception("[TAX] TaxEducationAgent failed: %s", e)
            return self._fallback_response(query)

    # ----------------------------------------------------
    # SAFE JSON PARSER
    # ----------------------------------------------------
    def _safe_json_load(self, text: str) -> Optional[Dict[str, Any]]:
        try:
            return json.loads(text)
        except Exception:
            pass

        try:
            start = text.find("{")
            end = text.rfind("}") + 1
            if start != -1 and end > start:
                return json.loads(text[start:end])
        except Exception:
            pass

        return None

    # ----------------------------------------------------
    # FALLBACK RESPONSE
    # ----------------------------------------------------
    def _fallback_response(self, query: str) -> Dict[str, Any]:
        return {
            "answer": (
                f"I can help explain tax concepts, but I couldn't fully process your question: '{query}'. "
                "Here is a general educational overview."
            ),
            "key_points": [
                "Tax rules vary by country and individual circumstances.",
                "Common concepts include capital gains, dividend taxation, and tax brackets.",
                "Learn about tax-advantaged accounts such as 401(k), HSA, IRA."
            ],
            "related_topics": [
                "capital gains vs income tax",
                "short-term vs long-term gains",
                "deductions and exemptions",
            ],
            "disclaimer": "Educational only — not tax, legal, or financial advice.",
            "confidence": 0.2
        }
