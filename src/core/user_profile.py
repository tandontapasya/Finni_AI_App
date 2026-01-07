
"""
UserProfile: Stores and updates long-term user information for personalized agent guidance.
"""

class UserProfile:
    """
    Stores long-term information about the user:
    - skill level
    - risk preference
    - known terms
    - learned topics
    - goals

    All agents can update this profile to enable
    progressively more advanced guidance.
    """

    def __init__(self):
        self.skill_level = "beginner"       # beginner | intermediate | advanced
        self.risk_preference = "unknown"    # conservative | moderate | aggressive
        self.known_terms = set()
        self.learned_topics = set()
        self.goals = []

    # ------------------------------------------------------
    # SERIALIZING FOR LLM PROMPTS
    # ------------------------------------------------------
    def to_dict(self):
        """Converts profile into JSON-safe dict."""
        return {
            "skill_level": self.skill_level,
            "risk_preference": self.risk_preference,
            "known_terms": list(self.known_terms),
            "learned_topics": list(self.learned_topics),
            "goals": self.goals,
        }

    # ------------------------------------------------------
    # UPDATE PROFILE BASED ON AGENT OUTPUT
    # ------------------------------------------------------
    def update(self, updates: dict):
        """
        Updates the user profile with fields extracted by agents.
        """
        if not updates:
            return

        # generic fields
        if "skill_level" in updates:
            self.skill_level = updates["skill_level"]

        if "risk_preference" in updates:
            self.risk_preference = updates["risk_preference"]

        # merge sets
        if "known_terms" in updates:
            self.known_terms.update(updates["known_terms"])

        if "learned_topics" in updates:
            self.learned_topics.update(updates["learned_topics"])

        # extend goals
        if "goals" in updates:
            for g in updates["goals"]:
                if g not in self.goals:
                    self.goals.append(g)
