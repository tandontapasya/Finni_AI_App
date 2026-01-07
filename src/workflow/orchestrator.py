
"""
LangGraphOrchestrator: Orchestrates agent workflows using the LangGraph graph structure.
"""
from src.orchestrator.graph import build_graph


class LangGraphOrchestrator:
    def __init__(self, agents, ctx, profile):
        self.graph = build_graph(agents, ctx, profile)
        self.agents = agents
        self.ctx = ctx
        self.profile = profile

    def run(self, query: str):
        state = {
            "query": query,
            "agents": self.agents,
            "context": self.ctx,
            "profile": self.profile
        }

        final = self.graph.invoke(state)
        return final["response"]
