import json
from typing import Dict, Any

from src.agents.base_agent import BaseAgent
from src.core.prompts import GOAL_PLANNING_SYSTEM_PROMPT
from src.core.langgraph_runner import run_via_langgraph
from src.core.logger import logger
from src.core.config import CONFIG


class GoalPlanningAgent(BaseAgent):
    """
    Goal Planning Agent:
    • Helps beginners understand goal planning concepts
    • Converts vague user goals into structured educational guidance
    • NEVER gives financial advice
    • Follows strict JSON schema defined in GOAL_PLANNING_SYSTEM_PROMPT
    """

    def __init__(self):
        super().__init__(use_rag=False)
        self.model = CONFIG["llm"]["model"]
        self.temperature = CONFIG["llm"]["temperature"]
        self.max_tokens = CONFIG["llm"]["max_tokens"]

    # -----------------------------------------------------
    # Required by BaseAgent
    # -----------------------------------------------------
    def system_prompt(self) -> str:
        return GOAL_PLANNING_SYSTEM_PROMPT

    def extract_profile_updates(self, llm_output: Dict[str, Any]) -> Dict[str, Any]:
        """
        Add high-level planning concepts the user interacted with.
        This makes the AI more personalized over time.
        """
        updates = {}

        risk_list = llm_output.get("risk_considerations", [])
        learn_list = llm_output.get("learning_recommendations", [])

        if risk_list:
            updates["risk_topics"] = risk_list

        if learn_list:
            updates["learning_preferences"] = learn_list

        if llm_output.get("time_horizon"):
            updates["time_horizons"] = [llm_output["time_horizon"]]

        return updates

    # -----------------------------------------------------
    # Main Agent Logic
    # -----------------------------------------------------
    def run(self, query: str, ctx, user_profile) -> Dict[str, Any]:
        query = query.strip()
        if not query:
            return self._fallback("Please describe your financial goal so I can explain it.")

        payload = {
            "user_goal": query,
            "conversation_context": ctx.as_text(),
            "user_profile": user_profile.to_dict()
        }

        try:
            llm_raw, latency = run_via_langgraph(
                system_prompt=self.system_prompt(),
                user_prompt=json.dumps(payload),
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )


            logger.debug("[GOAL] LLM raw output: %s", llm_raw)
            parsed = self._safe_json_load(llm_raw)
            logger.info("[GOAL] Parsed LLM output: %s", parsed)

            if parsed:
                parsed.setdefault(
                    "disclaimer",
                    "Educational purposes only — not financial advice."
                )
                parsed.setdefault("confidence", 0.70)

                # update memory + profile
                ctx.add_turn(query, parsed.get("goal_understanding", ""))
                user_profile.update(self.extract_profile_updates(parsed))

                return parsed

            logger.warning("[GOAL] Agent: invalid JSON — falling back.")
            return self._fallback("I couldn't format the goal explanation properly.")

        except Exception as e:
            logger.error("[GOAL] Agent failed: %s", e)
            return self._fallback("Something went wrong while analyzing your goal.")

    # -----------------------------------------------------
    # Helper methods
    # -----------------------------------------------------
    def _safe_json_load(self, text: str):
        try:
            return json.loads(text)
        except Exception:
            try:
                return json.loads(text[text.find("{"): text.rfind("}") + 1])
            except Exception:
                return None

    def _fallback(self, message: str) -> Dict[str, Any]:
        logger.warning("[GOAL] Fallback triggered.")

        return {
            "goal_understanding": message,
            "time_horizon": "medium",
            "risk_considerations": [
                "Understand your personal comfort with uncertainty",
                "Longer timelines generally allow more flexibility"
            ],
            "steps_to_get_started": [
                "Clarify your time horizon",
                "Break your goal into smaller milestones",
                "Learn basic concepts like inflation and risk tolerance"
            ],
            "learning_recommendations": [
                "risk tolerance basics",
                "how time horizon affects planning"
            ],
            "disclaimer": "Educational purposes only — not financial advice.",
            "confidence": 0.40
        }
