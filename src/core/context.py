
"""
ConversationContext: Maintains conversation history and provides utilities for context summarization.
"""

class ConversationContext:
    def __init__(self):
        self.history = []  # list of {"user": "...", "assistant": "..."}
        self.metadata = {} # agent-specific cached data

    def add_turn(self, user: str, assistant: str):
        self.history.append({
            "user": user,
            "assistant": assistant
        })

    def as_text(self, last_n: int | None = None) -> str:
        turns = self.history[-last_n:] if last_n else self.history
        lines = []
        for t in turns:
            lines.append(f"User: {t['user']}")
            lines.append(f"Assistant: {t['assistant']}")
        return "\n".join(lines)

    def summarize_for_router(self, last_n: int = 3) -> str:
        """
        Returns a short, router-safe summary of recent conversation
        to resolve follow-ups like 'this', 'that', etc.
        """
        if not self.history:
            return "No prior context."

        recent = self.history[-last_n:]

        text = " ".join(
            t["user"].lower() + " " + t["assistant"].lower()
            for t in recent
        )

        return text
