# src/agents/financial_qa_agent.py
import json
from typing import Dict, Any

from src.agents.base_agent import BaseAgent
from src.core.prompts import FINANCIAL_QA_SYSTEM_PROMPT
from src.core.langgraph_runner import run_via_langgraph
from src.core.logger import logger
from src.core.config import CONFIG


class FinancialQnAAgent(BaseAgent):

    def __init__(self, retriever):
        super().__init__(use_rag=True, retriever=retriever)
        self.schema_name = "financial_qa"
        self.llm_model = CONFIG["llm"]["model"]
        self.temperature = CONFIG["llm"]["temperature"]
        self.max_tokens = CONFIG["llm"]["max_tokens"]

    # Required
    def system_prompt(self) -> str:
        return FINANCIAL_QA_SYSTEM_PROMPT

    def extract_profile_updates(self, llm_output: Dict[str, Any]) -> Dict[str, Any]:
        """Teach user profile what financial topics they asked about."""
        updates = {}

        if "topics" in llm_output:
            updates["learned_topics"] = llm_output["topics"]

        if "definitions" in llm_output:
            updates["known_terms"] = list(llm_output["definitions"].keys())

        return updates

    # Main execution
    def run(self, query: str, ctx, user_profile):
        clean = query.strip()

        # --- LLM-based coreference resolution ---
        try:
            from src.core import llm_client
            # Build a prompt for coreference resolution
            context_text = ctx.as_text(last_n=6)
            coref_prompt = (
                "Rewrite the following user query by replacing any pronouns (like 'this', 'that', 'it') "
                "with the most likely entity from the recent conversation.\n"
                "\nRecent conversation:\n" + context_text +
                f"\n\nUser query: {clean}\nRewritten query:"
            )
            rewritten, _ = llm_client.chat_completion(
                system_prompt="You are an expert at resolving pronouns in user queries for a finance chatbot.",
                user_prompt=coref_prompt,
                model=self.llm_model,
                temperature=0.0,
                max_tokens=64
            )
            if rewritten and isinstance(rewritten, str) and rewritten.strip():
                logger.info(f"[FG] Coref-resolved query: {rewritten.strip()}")
                clean = rewritten.strip()
        except Exception as e:
            logger.warning(f"[FG] Coreference resolution failed, using original query: {e}")

        # Use the LangGraph financial_qa subgraph (retrieval -> prompt -> llm -> postprocess)
        try:
            from src.workflow.graphs.financial_qa_graph import run_financial_qa_graph

            parsed = run_financial_qa_graph(
                retriever=self.retriever,
                query=clean,
                ctx=ctx,
                user_profile=user_profile,
                system_prompt=self.system_prompt(),
                model=self.llm_model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            # Update profile using agent extraction logic
            try:
                user_profile.update(self.extract_profile_updates(parsed))
            except Exception:
                logger.exception("Failed to extract profile updates from parsed output")

            return parsed

        except Exception as e:
            logger.exception("Financial Q&A graph execution failed: %s", e)
            return self._fallback_response("Financial analysis unavailable.", sources=[])
