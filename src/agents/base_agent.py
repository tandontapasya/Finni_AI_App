# src/agents/base_agent.py

import json
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List

from src.core.logger import logger
from src.core.config import CONFIG
from src.core.langgraph_runner import run_via_langgraph


class BaseAgent(ABC):
    """
    Memory-enabled agent base class that supports:
    - Conversation context
    - User profile adaptation
    - Optional RAG retrieval
    - Standardized JSON response handling

    All agents (Q&A, Portfolio, Market, Tax, News, Goal)
    should inherit from this class.
    """

    def __init__(self, use_rag: bool = False, retriever=None):
        self.use_rag = use_rag
        self.retriever = retriever  # injected, never created here

        self.llm_model = CONFIG["llm"]["model"]
        self.temperature = CONFIG["llm"].get("temperature", 0.0)
        self.max_tokens = CONFIG["llm"].get("max_tokens", 800)

        # memory + profile are injected later by orchestrator
        self.memory = None
        self.user_profile = None


    @abstractmethod
    def system_prompt(self) -> str:
        """Agents must define their system prompt."""
        pass

    @abstractmethod
    def extract_profile_updates(self, llm_output: Dict[str, Any]) -> Dict[str, Any]:
        """Agents should extract information that updates user profile."""
        pass

    # --------------------------
    # MAIN EXECUTION FLOW
    # --------------------------

    def run(self, query: str, ctx, user_profile) -> Dict[str, Any]:
        """
        Full agent pipeline:
        - RAG retrieval (optional)
        - System + memory-aware LLM call
        - JSON-safe output parsing
        - Context + profile updates
        """

        logger.info(f"[{self.__class__.__name__}] Running agent for query: {query}")

        # --- STEP 1: RAG Retrieval ---------------------------------------------
        rag_context = ""
        sources = []

        if self.use_rag and self.retriever:
            try:
                rag_context, sources = self.retriever.get_context(query)

            except Exception as e:
                logger.warning("RAG retrieval failed: %s", e)
                rag_context = ""

        # --- STEP 2: Build LLM Input ------------------------------------------
        llm_payload = {
            "query": query,
            "conversation_context": ctx.as_text(),
            "user_profile": user_profile.to_dict(),
            "rag_context": rag_context,
        }

        # --- STEP 3: LLM Call --------------------------------------------------
        try:
            llm_raw, latency = run_via_langgraph(
                system_prompt=self.system_prompt(),
                user_prompt=json.dumps(llm_payload),
                model=self.llm_model,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )

            logger.info(f"[{self.__class__.__name__}] LLM latency: {latency:.2f}s")
            logger.debug(f"RAW LLM OUTPUT:\n{llm_raw}")

            parsed = self._safe_json_load(llm_raw)

            if not parsed:
                logger.warning("Invalid JSON output. Using fallback.")
                return self._fallback_response(query, sources)

            # Validate & normalize parsed output against a small schema.
            try:
                from src.core.validation import validate_and_normalize
                schema = getattr(self, "schema_name", "default")
                valid, errors, normalized = validate_and_normalize(parsed, schema)
                parsed = normalized
                if not valid:
                    logger.warning("Parsed output failed schema validation: %s", errors)
                    # continue with normalized object rather than immediate failure
            except Exception:
                logger.exception("Schema validation failed unexpectedly")

        except Exception as e:
            logger.exception("LLM failure in %s: %s", self.__class__.__name__, e)
            return self._fallback_response(query, sources)

        # --- STEP 4: Update memory + profile -----------------------------------
        answer_text = parsed.get("answer", "")
        ctx.add_turn(query, answer_text)

        profile_updates = self.extract_profile_updates(parsed)
        user_profile.update(profile_updates)

        # --- STEP 5: Add RAG sources -------------------------------------------
        parsed["sources"] = sources

        return parsed

    # --------------------------
    # HELPERS
    # --------------------------

    def _safe_json_load(self, text: str) -> Optional[Dict[str, Any]]:
        """Graceful JSON parsing with salvage."""
        try:
            return json.loads(text)
        except:
            pass

        # salvage { ... } block
        try:
            start = text.find("{")
            end = text.rfind("}") + 1
            if start != -1 and end > start:
                return json.loads(text[start:end])
        except:
            pass

        return None

    def _fallback_response(
        self,
        query: str,
        sources: Optional[List[str]] = None,
        answer_override: Optional[str] = None,
        confidence: float = 0.2
    ) -> Dict[str, Any]:
        """
        Default fallback when LLM fails or upstream data fetch fails.

        Parameters:
        - query: original user query / brief reason
        - sources: optional list of strings identifying data sources (e.g., ["Alpha Vantage (AAPL)"])
        - answer_override: optional explicit answer text to return instead of generic message
        - confidence: float between 0.0 and 1.0 representing fallback confidence

        Returns:
        A dictionary conforming to agent response schema used across agents.
        """
        sources = sources or []
        if answer_override:
            answer_text = answer_override
        else:
            answer_text = f"I couldn't fully process your request: '{query}'. Please try again later."

        return {
            "answer": answer_text,
            "sources": sources,
            "confidence": confidence,
            "disclaimer": "Educational only — not financial, tax, or legal advice."
        }
