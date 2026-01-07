
"""
LangGraph orchestration: Defines the state schema and node functions for agent workflow graphs.
"""
from typing import TypedDict, Dict, Any

from langgraph.graph import StateGraph, END
from src.core.router import router_node, router_fn


# -------------------------
# 1. State Schema
# -------------------------
#
# This is what flows through the LangGraph.
#

class AgentState(TypedDict, total=False):
    """
    LangGraph uses a dictionary-like state. This is the persisted context
    shared across router → agent nodes → final state.
    """
    query: str
    clean_query: str
    route: str
    response: Dict[str, Any]
    agents: Dict[str, Any]
    context: Any
    profile: Any


# -------------------------
# 2. Node Wrapper Functions
# -------------------------
#
# These functions take LangGraph `state` and call your existing agent classes.
#


def financial_qa_node(state: AgentState):
    agent = state["agents"]["financial_qa"]
    ctx = state["context"]
    profile = state["profile"]

    result = agent.run(state["clean_query"], ctx, profile)

    return {
        "response": result,
        "context": ctx,        # after memory updated inside agent
        "profile": profile,    # after profile updated
    }

def market_node(state: AgentState):
    agent = state["agents"]["market"]
    ctx = state["context"]
    profile = state["profile"]

    result = agent.run(state["clean_query"], ctx, profile)

    return {
        "response": result,
        "context": ctx,
        "profile": profile,
    }


def news_node(state: AgentState):
    agent = state["agents"]["news"]
    ctx = state["context"]
    profile = state["profile"]

    result = agent.run(state["clean_query"], ctx, profile)

    return {
        "response": result,
        "context": ctx,
        "profile": profile,
    }


def portfolio_node(state: AgentState):
    agent = state["agents"]["portfolio"]
    ctx = state["context"]
    profile = state["profile"]

    result = agent.run(state["clean_query"], ctx, profile)

    return {
        "response": result,
        "context": ctx,
        "profile": profile,
    }


def goal_node(state: AgentState):
    agent = state["agents"]["goal"]
    ctx = state["context"]
    profile = state["profile"]

    result = agent.run(state["clean_query"], ctx, profile)

    return {
        "response": result,
        "context": ctx,
        "profile": profile,
    }

def tax_node(state: AgentState):
    agent = state["agents"]["tax"]
    ctx = state["context"]
    profile = state["profile"]

    result = agent.run(state["clean_query"], ctx, profile)

    return {
        "response": result,
        "context": ctx,
        "profile": profile,
    }


def fallback_node(state: AgentState):
    agent = state["agents"]["fallback"]
    ctx = state["context"]
    profile = state["profile"]

    result = agent.run(state["clean_query"], ctx, profile)

    return {
        "response": result,
        "context": ctx,
        "profile": profile,
    }


# -------------------------
# 3. Build the Graph
# -------------------------

def build_graph(agents, context, profile):
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("route", router_node)
    workflow.add_node("financial_qa", financial_qa_node)
    workflow.add_node("market", market_node)
    workflow.add_node("news", news_node)
    workflow.add_node("portfolio", portfolio_node)
    workflow.add_node("goal", goal_node)
    workflow.add_node("tax", tax_node)
    workflow.add_node("fallback", fallback_node)

    workflow.add_conditional_edges(source="route",
    path=router_fn,        # <--- This function returns a hashable key OR list of keys
    path_map={
        "financial_qa": "financial_qa",
        "market": "market",
        "news": "news",
        "tax": "tax",
        "goal": "goal",
        "portfolio": "portfolio",
        "default": "fallback",
    })

    # All agent nodes → END
    for name in ["financial_qa", "market", "news", "portfolio", "goal", "tax"]:
        workflow.add_edge(name, END)

    workflow.set_entry_point("route")

    return workflow.compile()
