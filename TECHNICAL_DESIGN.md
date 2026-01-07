# Technical Design Document: Finnie AI

## 1. System Architecture Decisions

### Overview
Finnie AI is a modular, agent-based personal finance assistant designed for extensibility, safety, and educational value. The system leverages LLMs, Retrieval-Augmented Generation (RAG), and a robust routing/orchestration layer to provide accurate, explainable, and context-aware responses.

### Key Technology Choices
- **Python 3.11**: Modern language features and ecosystem support.
- **Streamlit**: Rapid development of interactive web UIs.
- **LangGraph**: LLM-based workflow routing and orchestration.
- **FAISS**: High-performance vector search for RAG.
- **SentenceTransformers**: Embedding generation for document retrieval.
- **OpenAI GPT-4o-mini**: LLM backbone for all agent reasoning.
- **pypdf**: PDF ingestion for custom document RAG.

### Rationale
- **Agent-based design**: Each agent encapsulates domain logic, making the system easy to extend and maintain.
- **RAG**: Ensures answers are grounded in trusted documents, reducing hallucination and improving explainability.
- **Central Orchestrator**: Manages context, user profile, and agent routing for consistent, stateful interactions.
- **Schema-enforced JSON**: All agent outputs are validated and normalized, ensuring UI and downstream consumers receive predictable data.
- **Compliance Layer**: Enforces educational-only responses and safe fallbacks.

### Component Interaction
- **UI**: Streamlit app with tabs for each agent/capability.
- **Orchestrator**: Receives user queries, maintains context/profile, invokes LangGraph workflow.
- **Router**: LLM-powered, determines which agent should handle each query.
- **Agents**: Specialized for Q&A, market, news, portfolio, goals, and tax. Some use RAG, others are LLM-only.
- **RAG**: FAISS-backed retrievers for finance and tax, with chunked, embedded JSONL docs.
- **Memory/Profile**: Conversation context and user profile objects are updated on every turn.
- **LLM Client**: Handles all LLM calls, with retry, latency logging, and output validation.

---

## 2. Extensibility
- Add new agents by subclassing `BaseAgent` and registering in the orchestrator.
- Add new RAG sections by ingesting docs and registering new FAISS indexes.
- UI auto-updates with new tabs if agents are added to the orchestrator.

---

## 3. Security & Compliance
- All responses are educational-only, with disclaimers.
- No user data is persisted beyond session.
- API keys and secrets are loaded from config and `.env` files.

---

## 5. Agent Communication Protocols

### Message Flow
- All user queries are passed to the orchestrator, which maintains context and user profile.
- The orchestrator invokes the LangGraph router, which uses an LLM to select the appropriate agent and clean the query.
- The selected agent receives:
  - `query`: cleaned user query
  - `ctx`: ConversationContext object (recent turns, metadata)
  - `user_profile`: UserProfile object (preferences, learning progress)

### Message Format
- All agent responses are structured JSON objects, validated against a schema.
- Example agent response:
```json
{
  "answer": "string",
  "sources": ["list", "of", "strings"],
  "confidence": 0.0,
  "disclaimer": "string"
}
```

### Routing
- The router LLM outputs a JSON object:
```json
{
  "route": "agent_name",
  "clean_query": "user query"
}
```
- The orchestrator dispatches the query to the agent specified by `route`.

### Error Handling
- If an agent fails (exception, invalid output), the orchestrator returns a fallback response with a low confidence score and disclaimer.
- All errors are logged with context for debugging.
- The fallback agent is used for unsupported or ambiguous queries.

---

## 6. RAG Implementation Details

### Document Ingestion
- Documents (PDFs, JSONL) are placed in `src/data` or `data` directories.
- The `ingest_pdfs.py` script chunks documents, generates embeddings using SentenceTransformers, and builds FAISS vector indexes per section (e.g., finance, tax).
- Indexes are stored in `src/data/faiss_finance`, `src/data/faiss_tax`, etc.

### Vector Store
- FAISS is used for fast, in-memory vector search.
- Each RAG-enabled agent is assigned a retriever pointing to the relevant FAISS index.

### Retrieval Process
- On query, the agent's retriever searches the FAISS index for relevant chunks.
- Retrieved context and sources are injected into the LLM prompt.
- If no relevant documents are found above a threshold, the agent returns a guarded response to avoid hallucination.

### Source Attribution
- All RAG responses include a `sources` field listing the documents or chunks used.

### Extending RAG
- To add new domains, ingest new documents and register the resulting FAISS index with the `RetrieverManager` and relevant agent.

---

## 7. Performance Considerations

### Bottlenecks
- LLM latency: Most user-facing latency comes from LLM API calls (OpenAI GPT-4o-mini).
- RAG retrieval: FAISS is fast, but embedding generation and large index sizes can impact ingestion time.
- Streamlit UI: Suitable for prototyping, but may not scale to many concurrent users.

### Optimizations
- LLM calls use retry with exponential backoff and token guards to avoid runaway costs.
- FAISS indexes are loaded once per session and kept in memory for fast retrieval.
- Only the most relevant document chunks are injected into LLM prompts to minimize context size.
- Logging and error handling are centralized for quick debugging.

---

## 8. LLM Model Details

### Model Used
- **OpenAI GPT-4o-mini** (or as configured in `config.yaml`)
- All agent reasoning, routing, and summarization is performed via this LLM.

### Configuration
- Model name, temperature, and max tokens are set in `src/core/config.py` and/or `config.yaml`.
- Example config:
  ```yaml
  llm:
    model: gpt-4o-mini
    temperature: 0.2
    max_tokens: 800
  ```
- The orchestrator and all agents read these settings at runtime.

### Rationale
- Chosen for its strong reasoning, summarization, and safety features.
- Supports JSON mode for reliable structured outputs.
- Can be swapped for other OpenAI-compatible models by changing the config.