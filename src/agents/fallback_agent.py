
"""
FallbackAgent module: Handles unmatched user requests with a safe, friendly response.
"""

from src.agents.base_agent import BaseAgent

class FallbackAgent(BaseAgent):
    def __init__(self):
        super().__init__(use_rag=False)

    def system_prompt(self):
        return (
            "You are FINNIE, a friendly educational finance assistant. "
            "However, the user's request does not match any known feature. "
            "Give a short, safe, friendly reply explaining what categories "
            "you can help with (Financial Q&A, Market Analysis, News, Tax Education, "
            "Goal Planning, Portfolio Learning). "
            "NEVER provide advice. ALWAYS be safe."
        )

    def extract_profile_updates(self, llm_output):
        # Fallback does not update profile.
        return {}

    def run(self, query: str, ctx, user_profile):
        answer = (
            "I’m not sure which feature you want to use. "
            "You can ask about:\n"
            "- Financial Q&A (general concepts)\n"
            "- Market analysis\n"
            "- News summaries\n"
            "- Tax education\n"
            "- Goal planning\n"
            "- Portfolio learning\n\n"
            "Try asking again more clearly!"
        )

        ctx.add_turn(query, answer)

        return {
            "answer": answer,
            "disclaimer": "Educational use only.",
            "sources": [],
            "confidence": 0.2
        }
