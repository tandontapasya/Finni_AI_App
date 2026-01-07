# src/workflow/graphs/market_analysis_graph.py
"""
LangGraph workflow for market analysis agent.
"""
from src.core.langgraph_runner import run_via_langgraph

def run_market_analysis_graph(
    ticker: str,
    metrics: dict,
    trend: str,
    volatility: str,
    ctx,
    user_profile,
    system_prompt: str,
    model: str,
    temperature: float,
    max_tokens: int,
):
    """
    Orchestrates the LLM call for market analysis using LangGraph.
    """
    llm_payload = {
        "ticker": ticker,
        "market_data": metrics,
        "trend_heuristic": trend,
        "volatility_heuristic": volatility,
        "conversation_context": ctx.as_text() if hasattr(ctx, "as_text") else "",
        "user_profile": user_profile.to_dict() if hasattr(user_profile, "to_dict") else {},
        "notes": "Provide an educational summary using only this data. Do NOT provide personalized advice."
    }
    llm_raw, latency = run_via_langgraph(
        system_prompt=system_prompt,
        user_prompt=str(llm_payload),
        model=model,
        temperature=temperature,
        max_tokens=max_tokens
    )
    return llm_raw
