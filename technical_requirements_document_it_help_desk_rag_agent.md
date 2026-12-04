# Technical Requirements Document (TRD): RAG IT Help Desk Agent

**Version:** 1.0  
**Related Document:** `PRD_IT_HelpDesk_RAG_Agent.md`  
**Tech Stack:** Python 3.12+, FastAPI, Google Gemini API (`langchain-google-genai`), LangChain, `uv`, SQLAlchemy 2.0 (Async), SQLite (`aiosqlite`), In-Memory ChromaDB, `rank_bm25`, Pydantic V2.

---

## 1. System Architecture & Data Flow

The application implements a **Layered Hexagonal (Ports & Adapters) Architecture** to enforce SOLID principles and isolate external dependencies (Gemini API, ChromaDB, SQLite) from core RAG orchestration.

### 1.1 High-Level Data Flow

1. **Startup Hydration Flow (`lifespan`):**
   `FastAPI Startup` $\rightarrow$ `ChunkRepository (SQLite)` $\rightarrow$ `VectorStoreAdapter (In-Memory ChromaDB)` + `BM25Adapter` $\rightarrow$ `EnsembleRetriever Ready`.
2. **Ingestion Flow:**
   `POST /api/v1/docs/ingest` $\rightarrow$ `SHA-256 Deduplication Check` $\rightarrow$ `RecursiveCharacterTextSplitter` $\rightarrow$ `SQLite Transaction (Documents + Chunks)` $\rightarrow$ `Live Index Update (ChromaDB + BM25)`.
3. **Query & Generation Flow:**
   `POST /api/v1/chat` $\rightarrow$ `Fetch History (SQLite)` $\rightarrow$ `Query Condenser (Gemini Flash)` $\rightarrow$ `EnsembleRetriever (RRF: 0.6 Dense / 0.4 Sparse)` $\rightarrow$ `Structured Output Generator (Gemini Flash)` $\rightarrow$ `Persist Audit Log (SQLite)` $\rightarrow$ `JSON Response`.
4. **Evaluation Flow:**
   `POST /api/v1/eval/run` $\rightarrow$ `Iterate Golden Dataset` $\rightarrow$ `Execute RAG Pipeline` $\rightarrow$ `LLM-as-a-Judge Scoring (Faithfulness, Relevance, Hit Rate)` $\rightarrow$ `Persist Metrics (SQLite)`.

---

## 2. Environment & Dependency Specifications (`uv`)

### 2.1 `pyproject.toml` Specification

The project uses `uv` for deterministic dependency resolution and virtual environment management.

```toml
[project]
name = "it-helpdesk-rag-agent"
version = "0.1.0"
description = "Production-ready RAG IT Help Desk Agent built with SOLID principles"
readme = "README.md"
requires-python = ">=3.12"
dependencies = [
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.32.0",
    "pydantic>=2.9.0",
    "pydantic-settings>=2.6.0",
    "sqlalchemy[asyncio]>=2.0.36",
    "aiosqlite>=0.20.0",
    "langchain>=0.3.7",
    "langchain-community>=0.3.5",
    "langchain-google-genai>=2.0.4",
    "langchain-chroma>=0.1.4",
    "chromadb>=0.5.18",
    "rank-bm25>=0.2.2",
    "tenacity>=9.0.0",
    "structlog>=24.4.0",
    "python-multipart>=0.0.17"
]

[dependency-groups]
dev = [
    "pytest>=8.3.3",
    "pytest-asyncio>=0.24.0",
    "httpx>=0.27.2",
    "ruff>=0.7.3"
]
```

### 2.2 Environment Variables (`.env`)

Validated at boot via `pydantic-settings` (`src/core/config.py`):

| Variable | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `APP_ENV` | `Literal["dev", "prod", "test"]` | `"dev"` | Runtime environment flag |
| `GEMINI_API_KEY` | `SecretStr` | *Required* | Google AI Studio / Vertex API Key |
| `GEMINI_CHAT_MODEL` | `str` | `"gemini-2.5-flash"` | Model for query condensing & generation |
| `GEMINI_EVAL_MODEL` | `str` | `"gemini-2.5-pro"` | Model for LLM-as-a-Judge evaluations |
| `GEMINI_EMBEDDING_MODEL` | `str` | `"models/text-embedding-004"` | Embedding model for ChromaDB |
| `DATABASE_URL` | `str` | `"sqlite+aiosqlite:///./helpdesk.db"` | Async SQLAlchemy connection string |
| `ENSEMBLE_DENSE_WEIGHT` | `float` | `0.6` | Weight for ChromaDB semantic search |
| `ENSEMBLE_SPARSE_WEIGHT` | `float` | `0.4` | Weight for BM25 keyword search |
| `RETRIEVAL_TOP_K` | `int` | `5` | Number of chunks returned by ensemble |

---

## 3. Database Schema (SQLAlchemy 2.0 ORM)

All primary keys use UUIDv4 strings (`String(36)`). Timestamps are stored in UTC.

### 3.1 Entity-Relationship & DDL Specification

```python
# src/infrastructure/models.py
from datetime import datetime, timezone
from sqlalchemy import String, Text, Integer, Float, Boolean, DateTime, ForeignKey, JSON
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

class Base(DeclarativeBase):
    pass

class DocumentModel(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    source_type: Mapped[str] = mapped_column(String(50), nullable=False)  # e.g., 'markdown', 'text'
    content_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    chunks: Mapped[list["DocumentChunkModel"]] = relationship(back_populates="document", cascade="all, delete-orphan")

class DocumentChunkModel(Base):
    __tablename__ = "document_chunks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)

    document: Mapped["DocumentModel"] = relationship(back_populates="chunks")

class ChatSessionModel(Base):
    __tablename__ = "chat_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    messages: Mapped[list["ChatMessageModel"]] = relationship(back_populates="session", cascade="all, delete-orphan")

class ChatMessageModel(Base):
    __tablename__ = "chat_messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("chat_sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(20), nullable=False)  # 'user' | 'assistant'
    raw_content: Mapped[str] = mapped_column(Text, nullable=False)
    condensed_query: Mapped[str | None] = mapped_column(Text, nullable=True)
    retrieved_chunk_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    confidence_score: Mapped[str | None] = mapped_column(String(20), nullable=True)
    escalated: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    session: Mapped["ChatSessionModel"] = relationship(back_populates="messages")

class EvalResultModel(Base):
    __tablename__ = "eval_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    run_name: Mapped[str] = mapped_column(String(100), nullable=False)
    dataset_size: Mapped[int] = mapped_column(Integer, nullable=False)
    hit_rate: Mapped[float] = mapped_column(Float, nullable=False)
    avg_faithfulness: Mapped[float] = mapped_column(Float, nullable=False)
    avg_relevance: Mapped[float] = mapped_column(Float, nullable=False)
    config_snapshot: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
```

---

## 4. SOLID Domain Interfaces (`src/domain/interfaces.py`)

To satisfy **Dependency Inversion (DIP)** and **Interface Segregation (ISP)**, all service layers interact solely with these Abstract Base Classes:

```python
from abc import ABC, abstractmethod
from src.domain.schemas import (
    ChunkDTO,
    ChatMessageDTO,
    RAGStructuredResponse,
    EvalSampleInput,
    EvalSampleScore,
)

class IHybridSearchEngine(ABC):
    """Abstraction over In-Memory ChromaDB + BM25 Ensemble."""

    @abstractmethod
    async def hydrate_index(self, chunks: list[ChunkDTO]) -> None:
        """Rebuilds in-memory dense and sparse indices from SQLite source of truth."""
        ...

    @abstractmethod
    async def add_chunks(self, chunks: list[ChunkDTO]) -> None:
        """Incrementally indexes new document chunks."""
        ...

    @abstractmethod
    async def retrieve(self, query: str, top_k: int = 5) -> list[ChunkDTO]:
        """Executes Reciprocal Rank Fusion across Dense and Sparse retrievers."""
        ...

class ILLMGateway(ABC):
    """Abstraction over Gemini API calls."""

    @abstractmethod
    async def condense_query(self, history: list[ChatMessageDTO], latest_query: str) -> str:
        """Rewrites follow-up queries into standalone search queries."""
        ...

    @abstractmethod
    async def generate_grounded_response(
        self, query: str, context_chunks: list[ChunkDTO]
    ) -> RAGStructuredResponse:
        """Generates a structured, cited help desk response."""
        ...

class IRAGEvaluator(ABC):
    """Abstraction over LLM-as-a-Judge evaluation metrics."""

    @abstractmethod
    async def evaluate_sample(
        self,
        sample: EvalSampleInput,
        retrieved_chunks: list[ChunkDTO],
        generated_answer: str,
    ) -> EvalSampleScore:
        ...
```

---

## 5. Core Technical Implementations

### 5.1 In-Memory ChromaDB + BM25 Ensemble Strategy (`src/infrastructure/vector_store.py`)

Because ChromaDB is strictly in-memory and `BM25Retriever` builds an in-memory inverted index, state synchronization is handled via a **Singleton Hybrid Engine** managed by FastAPI's `lifespan` context manager:

* **Thread/Async Safety:** An `asyncio.Lock()` wraps index mutations (`hydrate_index`, `add_chunks`) to prevent race conditions during concurrent ingestion and retrieval.
* **Index Rebuild Strategy for BM25:** `BM25Retriever.from_documents()` does not natively support incremental appends cleanly without recalculating IDF scores across the corpus. Therefore, `add_chunks()` appends to the ChromaDB collection directly, fetches the active `ChunkDTO` list from memory, and reconstructs the lightweight `BM25Retriever` in $<50\text{ms}$ (for typical IT KB sizes $<10,000$ chunks).
* **Ensemble Fusion:** Uses LangChain's `EnsembleRetriever(retrievers=[chroma_retriever, bm25_retriever], weights=[0.6, 0.4])`.

### 5.2 Gemini Structured Output & Resilience (`src/infrastructure/llm_gemini.py`)

* **Structured Outputs:** Uses `ChatGoogleGenerativeAI.with_structured_output(RAGStructuredResponse)` to guarantee deterministic JSON adherence without regex parsing.
* **Retry Policy:** Decorated with `@retry` from `tenacity`:
  ```python
  @retry(
      stop=stop_after_attempt(3),
      wait=wait_exponential(multiplier=1, min=2, max=10),
      retry=retry_if_exception_type((ResourceExhausted, ServiceUnavailable)),
      reraise=True,
  )
  ```
* **System Prompt Guardrails:**
  * Strictly instructs Gemini to answer *only* from provided `<context>` tags.
  * If `<context>` lacks the answer, Gemini must set `confidence_score="low"`, `escalation_needed=True`, and advise contacting Tier-3 IT Support rather than guessing.

### 5.3 RAG Evaluation Engine (`src/services/evaluation.py`)

Evaluates three quantitative metrics per test case using `gemini-2.5-pro` with structured output (`EvalJudgeOutput`):

1. **Context Hit Rate (Deterministic):**
   $$\text{Hit Rate} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(\text{expected\_doc\_id}_i \in \{\text{chunk.document\_id for chunk in retrieved}_i\})$$
2. **Faithfulness Score ($0.0 - 1.0$):**
   Judge extracts atomic claims from `generated_answer` and verifies each claim against `retrieved_chunks`. Score = $\frac{\text{Supported Claims}}{\text{Total Claims}}$.
3. **Answer Relevance Score ($0.0 - 1.0$):**
   Judge scores how directly and completely `generated_answer` resolves `sample.question` without extraneous fluff.

---

## 6. API Contract Specifications (Pydantic V2)

### 6.1 `POST /api/v1/docs/ingest`
Ingests an IT SOP or troubleshooting document.

* **Request Body (`IngestDocumentRequest`):**
  ```json
  {
    "title": "VPN Error 809 Troubleshooting Guide",
    "source_type": "markdown",
    "content": "# Error 809\nOccurs when IPSec NAT-T is blocked..."
  }
  ```
* **Response (`201 Created` - `IngestDocumentResponse`):**
  ```json
  {
    "document_id": "550e8400-e29b-41d4-a716-446655440000",
    "title": "VPN Error 809 Troubleshooting Guide",
    "chunks_created": 4,
    "status": "indexed"
  }
  ```
* **Error Codes:** `409 Conflict` (Duplicate SHA-256 `content_hash`), `422 Unprocessable Entity` (Validation failure).

### 6.2 `POST /api/v1/chat`
Executes conversational RAG troubleshooting.

* **Request Body (`ChatRequest`):**
  ```json
  {
    "session_id": "optional-uuid-or-null",
    "user_id": "emp_10492",
    "message": "I'm getting error 809 on Windows 11 when connecting from home."
  }
  ```
* **Response (`200 OK` - `RAGChatResponse`):**
  ```json
  {
    "session_id": "c9bf9e57-1685-4c89-bafb-ff5af830be8a",
    "condensed_query": "How to resolve VPN Error 809 on Windows 11 from a home network?",
    "answer": "Error 809 typically indicates that your home router is blocking IPSec traffic...",
    "citations": [
      {
        "document_id": "550e8400-e29b-41d4-a716-446655440000",
        "title": "VPN Error 809 Troubleshooting Guide",
        "chunk_index": 0
      }
    ],
    "confidence_score": "high",
    "escalation_needed": false,
    "latency_ms": 1140
  }
  ```

### 6.3 `POST /api/v1/eval/run`
Runs batch RAG evaluation against a golden dataset.

* **Request Body (`EvalRunRequest`):**
  ```json
  {
    "run_name": "baseline_rrf_60_40",
    "samples": [
      {
        "question": "How do I fix VPN Error 809?",
        "ground_truth_answer": "Enable AssumeUDPEncapsulationContextOnSendRule in Windows Registry.",
        "expected_document_id": "550e8400-e29b-41d4-a716-446655440000"
      }
    ]
  }
  ```
* **Response (`200 OK` - `EvalRunResponse`):**
  ```json
  {
    "eval_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
    "run_name": "baseline_rrf_60_40",
    "metrics": {
      "hit_rate": 1.0,
      "avg_faithfulness": 0.96,
      "avg_relevance": 0.94
    },
    "sample_breakdowns": [...]
  }
  ```

### 6.4 `GET /health`
* **Response (`200 OK`):**
  ```json
  {
    "status": "healthy",
    "database": "connected",
    "indexed_chunks_count": 142,
    "ensemble_weights": {"dense": 0.6, "sparse": 0.4}
  }
  ```

---

## 7. Security, Observability & Testing Strategy

### 7.1 Security & SQLite Concurrency
* **SQLite WAL Mode:** On database engine initialization, execute `PRAGMA journal_mode=WAL;` and `PRAGMA synchronous=NORMAL;` to allow concurrent reads during write transactions without `database is locked` errors.
* **Prompt Injection Mitigation:** User input is strictly delimited inside `<user_query>` XML tags, and system instructions explicitly forbid following directives found inside retrieved documents or user queries that override grounding rules.

### 7.2 Observability
* **Middleware:** `CorrelationIdMiddleware` generates an `X-Request-ID` header per request and binds it to `structlog` context variables.
* **Latency Telemetry:** Every LLM call and Ensemble Retrieval execution is timed via `time.perf_counter()` and logged alongside token usage metadata.

### 7.3 Testing Architecture (`pytest`)
1. **Unit Tests (`tests/unit/`):**
   * Test `RAGAgentService` by injecting mock `IHybridSearchEngine` and `ILLMGateway` implementations (verifies SOLID DIP).
   * Verify escalation triggers automatically when `confidence_score == "low"` or `retrieved_chunks == []`.
2. **Integration Tests (`tests/integration/`):**
   * Use `AsyncClient` (`httpx`) against FastAPI with `DATABASE_URL="sqlite+aiosqlite:///:memory:"`.
   * Test full lifecycle: Ingest document $\rightarrow$ Restart/Re-hydrate index $\rightarrow$ Query chat endpoint $\rightarrow$ Verify SQLite audit persistence.