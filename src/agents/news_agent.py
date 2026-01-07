
"""
NewsAgent module: Fetches and summarizes financial news using Alpha Vantage and LLM.
"""

import json
import requests
from typing import Dict, Any, List, Optional

from src.agents.base_agent import BaseAgent
from src.core.config import CONFIG
from src.core.logger import logger
from src.core.langgraph_runner import run_via_langgraph
from src.core.prompts import NEWS_SYSTEM_PROMPT


ALPHA_NEWS_URL = "https://www.alphavantage.co/query"
API_KEY = CONFIG.get("alpha_vantage", {}).get("api_key")
MAX_ARTICLES = 5


class NewsAgent(BaseAgent):
    """
    Memory-enabled news agent:
    - Fetches news headlines from Alpha Vantage
    - Summarizes them using the LLM
    - Updates user profile + conversation memory
    """

    def __init__(self):
        super().__init__(use_rag=False)
        self.api_key = API_KEY
        self.model = CONFIG["llm"]["model"]
        self.temperature = CONFIG["llm"]["temperature"]
        self.max_tokens = CONFIG["llm"]["max_tokens"]

    # BaseAgent requirement
    def system_prompt(self):
        return NEWS_SYSTEM_PROMPT

    def extract_profile_updates(self, llm_output: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "learned_topics": ["news_interpretation"],
            "known_terms": llm_output.get("key_events", [])
        }

    # --------------------
    # Fetch News
    # --------------------
    def _fetch_news(self, ticker: str) -> List[Dict[str, Any]]:
        params = {
            "function": "NEWS_SENTIMENT",
            "tickers": ticker,
            "apikey": self.api_key
        }

        try:
            resp = requests.get(ALPHA_NEWS_URL, params=params, timeout=20)
            data = resp.json()
        except Exception as e:
            logger.error("[NEWS] fetch error for %s: %s", ticker, e)
            return []

        feed = data.get("feed", [])
        if not feed:
            logger.warning("[NEWS] Alpha Vantage returned no news for %s", ticker)
            return []

        # clean & simplify
        cleaned = []
        for a in feed[:MAX_ARTICLES]:
            cleaned.append({
                "title": a.get("title", ""),
                "summary": a.get("summary", ""),
                "source": a.get("source", ""),
                "url": a.get("url", ""),
                "time_published": a.get("time_published", "")
            })

        return cleaned

    # --------------------
    # Main Run
    # --------------------
    def run(self, query, ctx, user_profile) -> Dict[str, Any]:
        parts = query.strip().split()
        if not parts:
            return self._fallback("No ticker provided.", [])

        ticker = parts[-1].upper()
        articles = self._fetch_news(ticker)

        if not articles:
            return self._fallback(f"No recent news for {ticker}.", [])

        # Build improved payload
        llm_payload = {
            "ticker": ticker,
            "articles": [
                {
                    "title": a["title"],
                    "summary": a["summary"],
                    "source": a["source"]
                }
                for a in articles[:3]  # keep it concise
            ],
            "conversation_context": ctx.as_text(),
            "user_profile": user_profile.to_dict(),
        }

        # LLM call
        try:
            llm_raw, latency = run_via_langgraph(
                system_prompt=self.system_prompt(),
                user_prompt=json.dumps(llm_payload),
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )


            logger.debug("[NEWS] LLM raw output: %s", llm_raw)
            parsed = self._safe_load(llm_raw)
            logger.info("[NEWS] Parsed LLM output: %s", parsed)

            if not parsed:
                return self._fallback("LLM returned malformed news summary.", articles)

            # augment output
            parsed.setdefault("articles", articles)
            parsed.setdefault("confidence", 0.7)
            parsed.setdefault("disclaimer", "Educational only — not financial, tax, or legal advice.")

            # memory update
            ctx.add_turn(query, parsed.get("summary", ""))

            # profile update
            user_profile.update(self.extract_profile_updates(parsed))

            return parsed

        except Exception as e:
            logger.error("[NEWS] LLM pipeline error: %s", e)
            return self._fallback("Could not summarize news due to an internal error.", articles)

    # --------------------
    # Helpers
    # --------------------
    def _safe_load(self, text):
        try:
            return json.loads(text)
        except:
            try:
                return json.loads(text[text.find("{"):text.rfind("}") + 1])
            except:
                return None

    def _fallback(self, msg, articles):
        return {
            "summary": msg,
            "articles": articles,
            "sentiment": "neutral",
            "key_events": [],
            "impact_explanation": "",
            "disclaimer": "Educational only — not financial, tax, or legal advice.",
            "confidence": 0.3
        }
