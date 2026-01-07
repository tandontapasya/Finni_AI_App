
"""
Streamlit web application for Finnie AI: Personal Finance Assistant.
"""
import streamlit as st
import sys
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.workflow.orchestrator import LangGraphOrchestrator
from src.core.logger import logger
from src.core.log_buffer import attach_to, get_logs
from src.agents.financial_qa_agent import FinancialQnAAgent
from src.agents.goal_planning_agent import GoalPlanningAgent
from src.agents.market_analysis_agent import MarketAnalysisAgent
from src.agents.news_agent import NewsAgent
from src.agents.tax_education_agent import TaxEducationAgent
from src.core.context import ConversationContext
from src.core.user_profile import UserProfile
from src.agents.portfolio_agent import PortfolioAnalysisAgent
from src.rag.retriever_manager import RetrieverManager
from src.agents.fallback_agent import FallbackAgent

import json

st.set_page_config(
    page_title="Finnie AI - Personal Finance Assistant",
    layout="wide",
    page_icon="💹"
)

st.title("💹 Finnie AI - Personal Finance Assistant")

retriever_manager = RetrieverManager()

retriever_manager.register(
    name="finance",
    index_path="src/data/faiss_finance"
)

retriever_manager.register(
    name="tax",
    index_path="src/data/faiss_tax"
)

agents = {
    "financial_qa": FinancialQnAAgent(
        retriever=retriever_manager.get("finance")
    ),
    "market": MarketAnalysisAgent(),
    "news": NewsAgent(),
    "portfolio": PortfolioAnalysisAgent(),
    "goal": GoalPlanningAgent(),
    "tax": TaxEducationAgent(
        retriever=retriever_manager.get("tax")
    ),
    "fallback": FallbackAgent()
}

ctx = ConversationContext()
profile = UserProfile()

# -----------------------------------------------------
# INIT ORCHESTRATOR ONCE PER SESSION
# -----------------------------------------------------
if "orch" not in st.session_state:
    st.session_state.orch = LangGraphOrchestrator(agents, ctx, profile)
    logger.info("Orchestrator initialized in session state.")

# attach in-memory log buffer so UI can surface recent logs
attach_to(logger, capacity=2000)

orch = st.session_state.orch


# -----------------------------------------------------
# UI TABS
# -----------------------------------------------------
tabs = st.tabs([
    "Financial Q&A",
    "Market Analysis",
    "Portfolio Analysis",
    "Goal Planning",
    "News & Insights",
    "Tax Education"
])


# -----------------------------------------------------
# 1️⃣ FINANCIAL Q&A TAB
# -----------------------------------------------------
with tabs[0]:
    st.header("🤔 Financial Q&A")

    query = st.text_input("Ask any finance question:")

    if st.button("Ask"):
        if not query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Thinking..."):
                result = orch.run(query)

            # Add turn to conversation context for follow-up/coref
            answer = result.get("answer", "")
            if hasattr(orch, "ctx") and hasattr(orch.ctx, "add_turn"):
                orch.ctx.add_turn(query, answer)

            st.subheader("📘 Answer")
            st.write(answer)

            if result.get("sources"):
                st.subheader("📚 Sources Used")
                for src in result["sources"]:
                    st.markdown(f"- {src}")

            if result.get("follow_up_questions"):
                st.subheader("💬 Follow-up Questions")
                for fq in result["follow_up_questions"]:
                    st.markdown(f"- {fq}")

            st.caption(result.get("disclaimer", ""))

            # Debug logs (FG = Financial Graph)
            with st.expander("Debug logs (recent)"):
                logs = get_logs(tail=200)
                if not logs:
                    st.write("No logs available.")
                else:
                    for line in logs:
                        st.text(line)


# -----------------------------------------------------
# 2️⃣ MARKET ANALYSIS TAB
# -----------------------------------------------------
with tabs[1]:
    st.header("📈 Market Analysis")

    ticker = st.text_input("Enter a stock ticker (AAPL, TSLA, MSFT):")


    if st.button("Analyze Market"):
        if not ticker.strip():
            st.warning("Enter a ticker symbol.")
        else:
            with st.spinner("Fetching market data..."):
                result = orch.run(f"market {ticker}")

            st.subheader("📘 Summary")
            st.write(result.get("summary", ""))

            st.subheader("📊 Key Metrics")
            st.json(result.get("key_metrics", {}))

            # --- Chart Section ---
            key_metrics = result.get("key_metrics", {})
            price_series = key_metrics.get("price_series")
            if price_series and isinstance(price_series, list) and len(price_series) > 1:
                import pandas as pd
                df = pd.DataFrame(price_series, columns=["date", "close"])
                df["date"] = pd.to_datetime(df["date"])
                df = df.sort_values("date")
                df = df.set_index("date")
                st.subheader("📈 Price Chart (last 60 days)")
                st.line_chart(df["close"], use_container_width=True)
            else:
                st.info("No chartable price series available.")

            st.write(f"**Trend:** {result.get('trend')}  |  **Volatility:** {result.get('volatility')}")

            st.caption(result.get("disclaimer", ""))

            # Debug logs
            with st.expander("Debug logs (recent)"):
                logs = get_logs(tail=200)
                if not logs:
                    st.write("No logs available.")
                else:
                    for line in logs:
                        st.text(line)


# -----------------------------------------------------
# 3️⃣ PORTFOLIO ANALYSIS TAB
# -----------------------------------------------------
with tabs[2]:

    st.header("💼 Portfolio Analysis")
    st.markdown("Enter your portfolio in **JSON format**:")
    st.code('{"stocks": 60, "bonds": 20, "cash": 20, "crypto": 10}', language="json")
    portfolio_text = st.text_area("Portfolio JSON:")

    if st.button("Analyze Portfolio"):
        if not portfolio_text.strip():
            st.warning("Please enter portfolio JSON.")
            st.stop()
        try:
            parsed_json = json.loads(portfolio_text)
        except Exception as e:
            st.error(f"Invalid JSON: {e}")
            st.stop()
        with st.spinner("Analyzing portfolio..."):
            result = orch.run(f"portfolio {portfolio_text}")

        st.subheader("📘 Summary")
        st.write(result.get("summary", ""))

        # Essential metrics
        st.subheader("📈 Essential Metrics")
        st.write(f"**Total Value:** {result.get('total_value', 'N/A')}")
        st.write(f"**Diversification Score:** {result.get('diversification_score', 'N/A')}")
        st.write(f"**Risk Assessment:** {result.get('risk_assessment', 'N/A')}")

        # Allocation Percentages Pie Chart
        alloc = result.get("allocation_percentages")
        if alloc:
            import pandas as pd
            import matplotlib.pyplot as plt
            labels = list(alloc.keys())
            values = list(alloc.values())
            fig, ax = plt.subplots()
            ax.pie(values, labels=labels, autopct='%1.1f%%', startangle=90)
            ax.axis('equal')
            st.subheader("📊 Allocation Percentages")
            st.pyplot(fig)

        # Expense Ratios
        expense_ratios = result.get("expense_ratios")
        if expense_ratios:
            st.subheader("💸 Expense Ratios")
            st.json(expense_ratios)

        st.subheader("⚠️ Concentration Risks")
        for r in result.get("concentration_risks", []):
            st.markdown(f"- {r}")

        st.subheader("🌱 Diversification Notes")
        for d in result.get("diversification_notes", []):
            st.markdown(f"- {d}")

        st.subheader("📚 Suggested Learning Topics")
        for t in result.get("suggested_learning_topics", []):
            st.markdown(f"- {t}")

        st.caption(result.get("disclaimer", ""))

        # Debug logs
        with st.expander("Debug logs (recent)"):
            logs = get_logs(tail=200)
            if not logs:
                st.write("No logs available.")
            else:
                for line in logs:
                    st.text(line)


# -----------------------------------------------------
# 4️⃣ GOAL PLANNING TAB
# -----------------------------------------------------
with tabs[3]:
    st.header("🎯 Goal Planning Assistant")

    st.write("""
    Describe a financial goal, such as:
    - “I want to save for a down payment in 5 years”
    - “I want to retire comfortably”
    - “I want to fund my child’s education”
    - “I want to build an emergency fund”
    """)

    goal_text = st.text_area(
        "Describe your goal:",
        height=140,
        placeholder="Example: I want to buy a house in 5 years and I want to understand how to plan for it."
    )

    if st.button("Analyze Goal"):
        if not goal_text.strip():
            st.warning("Please enter a goal description.")
        else:
            with st.spinner("Analyzing your goal..."):
                result = orch.run(f"goal {goal_text}")

            # --------------------------
            # DISPLAY OUTPUT SECTIONS
            # --------------------------

            st.subheader("📘 Understanding Your Goal")
            st.write(result.get("goal_understanding", ""))

            st.subheader("⏳ Time Horizon")
            st.write(result.get("time_horizon", "unknown"))

            st.subheading = st.subheader("⚠️ Risk Considerations")
            for item in result.get("risk_considerations", []):
                st.markdown(f"- {item}")

            st.subheader("🪜 Steps to Get Started")
            for step in result.get("steps_to_get_started", []):
                st.markdown(f"- {step}")

            st.subheader("📚 Learning Recommendations")
            for topic in result.get("learning_recommendations", []):
                st.markdown(f"- {topic}")

            st.caption(result.get("disclaimer", ""))

            # Debug logs
            with st.expander("Debug logs (recent)"):
                logs = get_logs(tail=200)
                if not logs:
                    st.write("No logs available.")
                else:
                    for line in logs:
                        st.text(line)

# -----------------------------------------------------
# 5️⃣ NEWS & INSIGHTS TAB
# -----------------------------------------------------
with tabs[4]:
    st.header("📰 Financial News & Insights")

    ticker_news = st.text_input("Enter ticker to fetch news (TSLA, AAPL, etc):")

    if st.button("Get News"):
        with st.spinner("Fetching news..."):
            result = orch.run(f"news {ticker_news}")

        st.subheader("📘 Summary")
        st.write(result.get("summary", ""))

        st.subheader("🔑 Key Events")
        for evt in result.get("key_events", []):
            st.markdown(f"- {evt}")

        st.subheader("🧠 Context")
        st.write(result.get("impact_explanation", ""))

        st.subheader("📰 Articles")
        for a in result.get("articles", []):
            st.markdown(
                f"""
**[{a['title']}]({a['url']})**  
Source: {a.get('source', 'Unknown')}  
Published: {a.get('time_published', 'N/A')}
                """
            )

        st.caption(result.get("disclaimer", ""))

        # Debug logs
        with st.expander("Debug logs (recent)"):
            logs = get_logs(tail=200)
            if not logs:
                st.write("No logs available.")
            else:
                for line in logs:
                    st.text(line)


# -----------------------------------------------------
# 6️⃣ TAX EDUCATION TAB
# -----------------------------------------------------
with tabs[5]:
    st.header("🧾 Tax Education")

    tax_q = st.text_input("Ask a tax-related question:")

    if st.button("Explain Tax Concept"):
        if not tax_q.strip():
            st.warning("Please enter a tax question.")
        else:
            with st.spinner("Explaining..."):
                result = orch.run(f"tax {tax_q}")

        st.subheader("📘 Explanation")
        st.write(result.get("answer", ""))

        if "key_points" in result:
            st.subheader("🔑 Key Points")
            for kp in result["key_points"]:
                st.markdown(f"- {kp}")

        if "related_topics" in result:
            st.subheader("📚 Related Topics")
            for t in result["related_topics"]:
                st.markdown(f"- {t}")

        st.caption(result.get("disclaimer", ""))

        # Debug logs
        with st.expander("Debug logs (recent)"):
            logs = get_logs(tail=200)
            if not logs:
                st.write("No logs available.")
            else:
                for line in logs:
                    st.text(line)
