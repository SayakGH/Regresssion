# Product Requirements Document (PRD): Production-Ready RAG IT Help Desk Agent

**Version:** 1.0  
**Status:** Draft  
**Tech Stack:** FastAPI, Gemini API, LangChain, `uv`, SQLAlchemy + SQLite, In-Memory ChromaDB, Pydantic  

---

## 1. Executive Summary
The **IT Help Desk RAG Agent** is a lean, production-grade internal support assistant designed to resolve Tier-1 and Tier-2 IT support queries using internal documentation (SOPs, troubleshooting guides, FAQs). 

Rather than bloating the application with unnecessary UI/UX features, this system prioritizes **architectural integrity (SOLID principles)**, **retrieval accuracy (Ensemble Retrieval)**, and **measurable reliability (Automated RAG Evaluations)**. It is built to be fast, maintainable, easily testable, and ready for deployment.

---

## 2. Goals & Non-Goals

### 2.1 Goals
* **Accurate Issue Resolution:** Provide grounded, hallucination-free answers with exact source citations based on internal IT knowledge bases.
* **Hybrid Retrieval Accuracy:** Combine semantic search (Dense) and keyword search (Sparse) via Ensemble Retrieval to handle both conceptual questions and exact error codes (e.g., `ERR_CONNECTION_TIMED_OUT` or `BSOD 0x0000007E`).
* **Production Readiness:** Implement structured logging, strict input/output validation, persistent audit/chat history, and clean dependency injection.
* **Quantifiable Quality:** Integrate an automated evaluation pipeline (RAGAS / LLM-as-a-Judge) to measure faithfulness, answer relevance, and context precision.

### 2.2 Non-Goals
* Complex frontend UI (API-first design; Swagger/OpenAPI docs suffice for testing, or a minimal client can be attached later).
* Multi-tenant enterprise RBAC (Role-Based Access Control) in v1.
* Automated ticket execution/mutation in external systems (e.g., Jira/ServiceNow write-backs) — v1 is strictly advisory and diagnostic.

---

## 3. System Architecture & SOLID Design Principles

To prevent tight coupling to LangChain or Gemini, the application will follow a layered **Clean / Hexagonal Architecture** adhering strictly to SOLID principles:

### 3.1 SOLID Application
1. **Single Responsibility Principle (SRP):** 
   * Routers handle HTTP only.
   * Services orchestrate business logic (Ingestion, Retrieval, Generation, Evaluation).
   * Repositories handle SQLite database operations.
2. **Open/Closed Principle (OCP):** 
   * Document parsers (PDF, Markdown, TXT) and chunking strategies are extensible via base interfaces without modifying core ingestion pipelines.
3. **Liskov Substitution Principle (LSP):** 
   * Vector store and LLM wrappers adhere to strict abstract base classes so swapping In-Memory ChromaDB for a persistent vector DB (e.g., Qdrant/Pgvector) requires zero changes to business logic.
4. **Interface Segregation Principle (ISP):** 
   * Separate interfaces for `IRetriever`, `ILLMGenerator`, `IDocumentRepository`, and `IEvaluator`.
5. **Dependency Inversion Principle (DIP):** 
   * High-level RAG orchestration depends on abstract interfaces, injected via FastAPI's `Depends()` system.

### 3.2 Directory Structure (Managed via `uv`)
```text
it-helpdesk-agent/
├── pyproject.toml           # Managed by uv
├── uv.lock
├── .env.example
├── src/
│   ├── core/
│   │   ├── config.py        # Pydantic BaseSettings
│   │   ├── exceptions.py    # Custom domain exceptions
│   │   └── logging.py       # Structured JSON logging
│   ├── domain/
│   │   ├── interfaces.py    # ABCs for LLM, Retriever, Repo, Evaluator
│   │   └── schemas.py       # Pydantic V2 DTOs (Requests/Responses)
│   ├── infrastructure/
│   │   ├── database.py      # SQLAlchemy engine & session setup (SQLite)
│   │   ├── models.py        # SQLAlchemy ORM models (Sessions, Messages, Evals)
│   │   ├── repositories.py  # Concrete SQLite repositories
│   │   ├── llm_gemini.py    # Gemini API adapter (LangChain / Google GenAI)
│   │   └── vector_store.py  # In-Memory ChromaDB + BM25 Ensemble setup
│   ├── services/
│   │   ├── ingestion.py     # Chunking, metadata tagging, indexing
│   │   ├── rag_agent.py     # Query rewriting, Ensemble retrieval, Generation
│   │   └── evaluation.py    # RAG evaluation pipeline
│   └── api/
│       ├── dependencies.py  # DI container wiring
│       └── v1/
│           ├── chat.py      # Chat & session endpoints
│           ├── docs.py      # Knowledge base ingestion endpoints
│           └── eval.py      # Evaluation trigger & metrics endpoints
└── tests/
    ├── unit/
    └── integration/
```

---

## 4. Core Functional Requirements

### 4.1 Knowledge Base Ingestion & State Sync (`POST /api/v1/docs/ingest`)
* **Challenge with In-Memory ChromaDB:** Since ChromaDB runs in-memory, data is lost on server restart.
* **Solution:** Source files (or raw text/chunks) and their metadata are persisted in **SQLite**. On application startup (`lifespan` event in FastAPI), a startup hook automatically hydrates the In-Memory ChromaDB and BM25 index from SQLite.
* **Chunking Strategy:** Recursive character text splitting with overlap (e.g., `chunk_size=800`, `chunk_overlap=150`) preserving Markdown headers and document titles in metadata.

### 4.2 Ensemble Retrieval Engine
IT help desk queries often contain exact error codes, software names, or acronyms alongside natural language. Pure vector search often fails on exact alphanumeric strings.
* **Dense Retriever:** In-Memory ChromaDB using Gemini Embeddings (`models/text-embedding-004` or `models/gemini-embedding-001`).
* **Sparse Retriever:** `BM25Retriever` (from `langchain_community.retrievers`) built over the same document corpus.
* **Ensemble Combination:** `EnsembleRetriever` utilizing **Reciprocal Rank Fusion (RRF)** with configurable weights (default: `0.6` Dense / `0.4` Sparse) to retrieve the top-$k$ ($k=5$) most relevant chunks.

### 4.3 Conversational Help Desk Agent (`POST /api/v1/chat`)
* **Context-Aware Query Condensing:** If chat history exists in SQLite for a given `session_id`, use a fast Gemini model (e.g., `gemini-2.5-flash`) to reformulate follow-up questions into standalone search queries before hitting the Ensemble Retriever.
* **Grounded Generation:** Use structured output (via Pydantic + Gemini) to force the LLM to return:
  1. `answer`: Clear, step-by-step troubleshooting instructions.
  2. `citations`: List of source document IDs/titles used.
  3. `confidence_score`: Self-assessed grounding confidence (`low`, `medium`, `high`).
  4. `escalation_needed`: Boolean flag indicating if the issue requires human Tier-3 intervention (triggered when context is missing or confidence is low).
* **Persistence:** Store user queries, standalone queries, retrieved chunk IDs, assistant responses, and latency metrics in SQLite.

### 4.4 Production RAG Evaluation Pipeline (`POST /api/v1/eval/run`)
To ensure production reliability, the system includes a built-in evaluation module using **LLM-as-a-Judge** (Gemini Pro/Flash) or **RAGAS** metrics:
* **Golden Dataset Support:** Accepts a JSON/CSV payload of `{question, ground_truth_answer, expected_doc_id}`.
* **Core Metrics Tracked:**
  1. **Context Recall / Hit Rate:** Did the Ensemble Retriever fetch the expected document in the top-$k$ results?
  2. **Faithfulness (Groundedness):** Are all claims in the generated answer strictly supported by the retrieved context? (Score: $0.0 - 1.0$)
  3. **Answer Relevance:** Does the response directly address the user's IT issue? (Score: $0.0 - 1.0$)
* **Auditability:** Evaluation runs are saved to SQLite (`eval_runs` table) with timestamps, ensemble weights used, and aggregate scores to track regressions when prompts or chunk sizes change.

---

## 5. Data Models (SQLite via SQLAlchemy)

| Table Name | Key Columns | Purpose |
| :--- | :--- | :--- |
| `documents` | `id`, `title`, `source_type`, `content_hash`, `created_at` | Tracks ingested IT guides; prevents duplicate ingestion via SHA-256 hash. |
| `document_chunks` | `id`, `document_id`, `chunk_index`, `content`, `metadata_json` | Source of truth used to hydrate In-Memory ChromaDB & BM25 on startup. |
| `chat_sessions` | `id`, `user_id`, `created_at`, `updated_at` | Groups multi-turn troubleshooting conversations. |
| `chat_messages` | `id`, `session_id`, `role`, `content`, `retrieved_chunk_ids`, `latency_ms`, `escalated`, `created_at` | Full audit trail of interactions, retrieved context, and performance. |
| `eval_results` | `id`, `run_name`, `hit_rate`, `avg_faithfulness`, `avg_relevance`, `config_snapshot`, `created_at` | Tracks RAG performance over time across different configurations. |

---

## 6. Non-Functional Requirements (Production Readiness)

* **Dependency Management:** Managed strictly via `uv` (`pyproject.toml` + `uv.lock`) for deterministic, sub-second builds.
* **Validation & Serialization:** 100% Pydantic V2 schemas for environment configuration (`pydantic-settings`), API payloads, and structured LLM outputs.
* **Resilience & Rate Limiting:** Implement exponential backoff retries (via `tenacity`) on Gemini API calls to handle transient `429 Too Many Requests` or `503` errors.
* **Observability:** 
  * Health check endpoint (`GET /health`) verifying SQLite connection, ChromaDB index count, and Gemini API key presence.
  * Request ID middleware injecting correlation IDs into structured JSON logs.
* **Testing:** Unit tests mocking `ILLMGenerator` and `IRetriever` to verify business logic without incurring API costs, plus integration tests using an in-memory SQLite database (`sqlite:///:memory:`).

---

## 7. Implementation Roadmap

1. **Phase 1: Foundation & Setup**
   * Initialize project with `uv init`, configure `pyproject.toml`, set up Pydantic `Settings`, SQLite SQLAlchemy async/sync models, and structured logging.
2. **Phase 2: Ingestion & Ensemble Retrieval**
   * Implement document chunking, SQLite persistence, startup hydration hook, In-Memory ChromaDB + BM25 `EnsembleRetriever`.
3. **Phase 3: Agent Core & API**
   * Build the conversational query rewriter, Gemini structured output generator, and FastAPI v1 endpoints with Dependency Injection.
4. **Phase 4: Evaluation & Hardening**
   * Implement the RAG evaluation service, add `tenacity` retries, write pytest suite, and finalize Dockerfile.