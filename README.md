# Finnie AI - Personal Finance Assistant

## 🏗️ Architecture

The AI Finance Assistant is built using a **modular, agent-based architecture** designed for scalability, safety, and educational correctness.  
Each user query is routed to a specialized agent, optionally enhanced with Retrieval-Augmented Generation (RAG).

---

## 🔄 High-Level Data Flow

```
User Query
   ↓
Workflow Router (LLM-based)
   ↓
Specialized Agent
   ↓
(Optional) RAG Retrieval (FAISS)
   ↓
LLM Processing
   ↓
Structured JSON Response
   ↓
Streamlit UI
```

---

## 🧠 Core Components

### 1️⃣ User Interface (Streamlit)
- Tab-based UI for each capability:
  - Financial Q&A
  - Market Analysis
  - News
  - Portfolio Education
  - Goal Planning
  - Tax Education
- Stateless UI; all state handled in backend memory objects.

---

### 2️⃣ Orchestrator
- Central execution controller.
- Maintains conversation context and user profile.
- Executes LangGraph workflow and returns final agent response.

---

### 3️⃣ Workflow Router (LangGraph + LLM)
- LLM-powered routing logic.
- Outputs structured routing decisions:
```json
{
  "route": "financial_qa",
  "clean_query": "What is compound interest?"
}
```

---

### 4️⃣ Specialized Agents

Each agent extends a common `BaseAgent` and implements:
- `system_prompt()`
- `run(query, context, user_profile)`
- `extract_profile_updates()`

| Agent | Purpose | RAG |
|-----|-------|-----|
| FinancialQnAAgent | Finance concepts | ✅ |
| TaxEducationAgent | Tax concepts | ✅ |
| MarketAnalysisAgent | Market trends | ❌ |
| NewsAgent | Financial news | ❌ |
| PortfolioAnalysisAgent | Portfolio education | ❌ |
| GoalPlanningAgent | Goal planning | ❌ |

---

### 5️⃣ Retrieval-Augmented Generation (RAG)

- JSONL documents
- Chunking with overlap
- SentenceTransformer embeddings
- FAISS vector store
- Score-based filtering
- Source attribution

Separate indexes:
- `faiss_index/` → Finance docs
- `faiss_tax/` → Tax docs

---

### 6️⃣ Memory & User Profile
- Conversation memory for context continuity
- User profile for progressive learning

---

### 7️⃣ Compliance Layer
Applied globally:
- Educational-only enforcement
- Disclaimer injection
- Schema validation
- Safe fallback responses

---

### 8️⃣ LLM Client
- Retry with backoff
- Token guards
- Latency logging
- JSON-safe output handling

---

## 📦 Technology Stack
- Python 3.11
- Streamlit
- LangGraph
- OpenAI GPT-4o-mini
- FAISS
- SentenceTransformers
- Alpha Vantage API

---

## PDF ingestion (RAG)

You can add PDFs into `src/data` or `data` and ingest them into per-section FAISS indexes used by the RAG retrievers.

1) Install PDF dependency in your `finnie_faiss` env:

```bash
export PATH="$HOME/miniconda3/bin:$PATH"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate finnie_faiss
pip install pypdf
```

2) Run the CLI wrapper (from repo root) to scan configured dirs and build per-section indexes:

```bash
python scripts/ingest_pdfs.py
```

3) You can pass explicit input dirs:

```bash
python scripts/ingest_pdfs.py --input src/data data/pdfs
```

4) After ingestion the indexes are written under `src/data/faiss_<section>` (e.g. `src/data/faiss_finance`, `src/data/faiss_tax`). The Streamlit app registers `faiss_finance` and `faiss_tax` by default; register additional sections in `src/web_app/app.py` or via `RetrieverManager.register(...)`.

Guard rails: if a query has no matching documents above the relevance threshold, the Financial Q&A agent will return a guarded response saying the information was not found in the provided documents to avoid hallucination. You can enable an explicit fallback to general-knowledge answers later.

---

## ⚡ Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/finnie_ai.git
cd finnie_ai
```

### 2. Create and activate a Python environment

#### Option A: Using conda (recommended)
```bash
conda create -n finnie_faiss python=3.11 -y
conda activate finnie_faiss
```

#### Option B: Using venv
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables
- Copy `config.yaml.example` to `config.yaml` and update with your OpenAI API key and any other required settings.
- Optionally, create a `.env` file for secrets (see `.env.example`).

### 5. (Optional) Ingest PDFs for RAG
See the PDF ingestion section above to add and index your own documents.

### 6. Run the Streamlit app
```bash
streamlit run src/web_app/app.py
```

- The app will be available at the local URL shown in the terminal (usually http://localhost:8501).

---

## 🛠️ API Documentation

### Orchestrator

**LangGraphOrchestrator**
- `run(query: str) -> dict`
  - Routes the query to the appropriate agent and returns a structured response.
  - Example:
    ```python
    result = orchestrator.run("What is compound interest?")
    print(result["answer"])
    ```

### Agent Interface

All agents inherit from `BaseAgent` and implement:
- `system_prompt() -> str`
- `extract_profile_updates(llm_output: dict) -> dict`
- `run(query: str, ctx: ConversationContext, user_profile: UserProfile) -> dict`
  - Handles RAG (if enabled), LLM call, JSON parsing, context/profile update, and returns a structured response.

**Agent Response Schema:**
```json
{
  "answer": "string",
  "sources": ["list", "of", "strings"],
  "confidence": 0.0,
  "disclaimer": "string"
}
```

### ConversationContext

- `add_turn(user: str, assistant: str)`
- `as_text(last_n: int | None = None) -> str`
- `summarize_for_router(last_n: int = 3) -> str`

---

## 💡 Usage Examples

### Financial Q&A
```python
result = orchestrator.run("What is an ETF?")
print(result["answer"])
# Output: "An ETF (Exchange-Traded Fund) is ..."
```

### Market Analysis
```python
result = orchestrator.run("market TSLA")
print(result["summary"])
# Output: "Tesla's stock has shown..."
```

### Portfolio Analysis
```python
portfolio = '{"stocks": 60, "bonds": 20, "cash": 20}'
result = orchestrator.run(f"portfolio {portfolio}")
print(result["summary"])
# Output: "Your portfolio is diversified..."
```

### Goal Planning
```python
result = orchestrator.run("goal I want to retire at 60")
print(result["goal_understanding"])
# Output: "You want to plan for retirement at age 60..."
```

### News & Insights
```python
result = orchestrator.run("news AAPL")
print(result["summary"])
# Output: "Apple's latest news includes..."
```

### Tax Education
```python
result = orchestrator.run("tax What is capital gains tax?")
print(result["answer"])
# Output: "Capital gains tax is a tax on the profit..."
```
