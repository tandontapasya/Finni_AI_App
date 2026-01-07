
"""
PortfolioAnalysisAgent module: Provides portfolio analysis and educational insights using LLM.
"""

import json
from typing import Dict, Any, Optional

from src.agents.base_agent import BaseAgent
from src.core.logger import logger
from src.core.langgraph_runner import run_via_langgraph
from src.core.prompts import PORTFOLIO_SYSTEM_PROMPT
from src.core.config import CONFIG


class PortfolioAnalysisAgent(BaseAgent):
    """
    Portfolio analysis agent:
    - Accepts portfolio JSON ONLY
    - Computes education-oriented analysis via LLM
    - Returns structured JSON strictly matching schema
    """

    def __init__(self):
        super().__init__(use_rag=False)   # No RAG needed
        self.llm_model = CONFIG["llm"]["model"]
        self.temperature = CONFIG["llm"]["temperature"]
        self.max_tokens = CONFIG["llm"]["max_tokens"]

    # ------------------------------------------------------
    # REQUIRED BY BaseAgent
    # ------------------------------------------------------
    def system_prompt(self) -> str:
        return PORTFOLIO_SYSTEM_PROMPT

    def extract_profile_updates(self, llm_output: Dict[str, Any]) -> Dict[str, Any]:
        """
        Update user profile with generalized learning insights.
        """
        updates = {}

        if "suggested_learning_topics" in llm_output:
            updates["learned_topics"] = llm_output["suggested_learning_topics"]

        return updates

    # ------------------------------------------------------
    # MAIN RUN METHOD
    # ------------------------------------------------------
    def run(self, query: str, ctx, user_profile) -> Dict[str, Any]:
        """
        Expected format: 'portfolio {"stocks":60,"bonds":20,...}'
        Router ensures the prefix 'portfolio ' exists.
        """

        # Remove router prefix (robust)
        prefix = "portfolio"
        if query.lower().startswith(prefix):
            clean_query = query[len(prefix):].strip()
        else:
            clean_query = query.strip()
        logger.info("[PORTFOLIO] Received portfolio input: %s", clean_query)

        # Validate JSON
        try:
            portfolio_json = json.loads(clean_query)
            if not isinstance(portfolio_json, dict):
                raise ValueError("Portfolio must be a JSON object.")
        except Exception as e:
            logger.error("[PORTFOLIO] Invalid portfolio format: %s", e)
            return self._fallback_response("Your portfolio must be a valid JSON object.")

        # Build LLM payload
        payload = {
            "portfolio": portfolio_json,
            "conversation_context": ctx.as_text(),
            "user_profile": user_profile.to_dict(),
        }

        # ------------------------------------------------------
        # CALL LLM
        # ------------------------------------------------------
        try:
            llm_raw, latency = run_via_langgraph(
                system_prompt=self.system_prompt(),
                user_prompt=json.dumps(payload),
                model=self.llm_model,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )


            logger.debug(f"[PORTFOLIO] LLM raw output: {llm_raw}")
            parsed = self._safe_json_load(llm_raw)
            logger.info(f"[PORTFOLIO] Parsed LLM output: {parsed}")

            if parsed:
                parsed.setdefault("disclaimer", "Educational purposes only — not financial advice.")
                parsed.setdefault("confidence", 0.65)

                # update memory
                ctx.add_turn(clean_query, parsed.get("summary", ""))

                # update profile
                user_profile.update(self.extract_profile_updates(parsed))

                return parsed

            # fallback
            logger.warning("[PORTFOLIO] Agent failed to parse JSON output.")
            return self._fallback_response("Unable to generate formatted portfolio summary.")

        except Exception as e:
            logger.exception("[PORTFOLIO] LLM pipeline error: %s", e)
            return self._fallback_response("Portfolio analysis temporarily unavailable.")

    # ------------------------------------------------------
    # JSON salvage and fallback
    # ------------------------------------------------------
    def _safe_json_load(self, text: str) -> Optional[Dict[str, Any]]:
        try:
            return json.loads(text)
        except Exception:
            pass

        # salvage last {...}
        try:
            start = text.find("{")
            end = text.rfind("}") + 1
            if start != -1 and end > start:
                return json.loads(text[start:end])
        except Exception:
            pass

        return None

    def _fallback_response(self, msg: str) -> Dict[str, Any]:
        return {
            "summary": msg,
            "asset_class_breakdown": {},
            "concentration_risks": [],
            "diversification_notes": [],
            "risk_level_estimate": "unknown",
            "suggested_learning_topics": ["asset allocation", "diversification basics"],
            "disclaimer": "Educational purposes only — not financial advice.",
            "confidence": 0.2,
        }
