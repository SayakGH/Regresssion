# iHelp Desk Agent — Product Requirements Document

| | |
|---|---|
| **Status** | Draft v1.0 |
| **Date** | 2026-12-04 |
| **Owner** | Sayak |
| **Type** | Backend service (REST API) |

---

## 1. Overview

**iHelp Desk Agent** is a Retrieval-Augmented Generation (RAG) service that answers helpdesk questions (IT / product support) using only an organisation's own knowledge base (KB) documents. Every answer is grounded in retrieved sources, includes citations, and falls back to a safe "I don't know / escalate" response when the KB does not contain the answer.

The product is deliberately **small in surface area and strong in engineering fundamentals**: clean architecture, a hybrid **ensemble retriever**, a built-in **evaluation harness**, and production-grade operability (config, logging, health checks, tests, CI gate).

### 1.1 Problem

Support teams answer the same questions repeatedly. Existing KB search is keyword-only and returns documents rather than answers. Generic LLM chatbots hallucinate and cannot cite company-specific policy.

### 1.2 Vision

A trustworthy first-line support agent: *accurate, cited, measurable.* If it can't be measured, it doesn't ship — hence evaluations are a first-class feature, not an afterthought.

---

## 2. Goals & Non-Goals

### 2.1 Goals

| # | Goal | Success signal |
|---|---|---|
| G1 | Answer questions grounded strictly in the KB, with citations | Faithfulness ≥ 0.90 on golden set |
| G2 | Retrieve the right content reliably via an ensemble (BM25 + vector) | Ensemble Hit@5 beats best single retriever on golden set |
| G3 | Make quality measurable and regressions blockable | Eval run in CI; fails build under threshold |
| G4 | Be production-ready: observable, configurable, testable, secure by default | Passes the NFR checklist (§9) |
| G5 | Keep the codebase small and SOLID | Swappable components behind interfaces; no feature creep |

### 2.2 Non-Goals (v1)

- No UI / chat frontend (API only; Swagger UI is sufficient)
- No ticketing system integration, no email/Slack channels
- No multi-tenant auth / RBAC (a single API key is enough in v1)
- No fine-tuning, no agentic multi-tool workflows, no web browsing
- No persistent vector store (see §7.3 for the rebuild strategy)
- No multi-language support (English only)

---

## 3. Users & Use Cases

| Persona | Need |
|---|---|
| **End user (employee/customer)** | Ask a question in natural language, get a short, correct, cited answer |
| **KB admin** | Upload/update/remove KB documents and see them reflected in answers |
| **Maintainer (you)** | Run evals, compare retrieval configs, see where answers fail |

### Core user stories

1. As an end user, I ask *"How do I reset my VPN password?"* and get a step-by-step answer with a link/reference to the source document.
2. As an end user, when the KB has no answer, I'm told so clearly and given an escalation hint rather than a made-up answer.
3. As an end user, I ask a follow-up ("what if I don't have access to email?") and the agent uses conversation context.
4. As a KB admin, I upload a Markdown/PDF/TXT file and it becomes searchable within seconds.
5. As a maintainer, I run one command to score the system against a golden dataset and compare retrieval strategies.
6. As an end user, I can give thumbs up/down on an answer so quality issues feed back into the eval set.

---

## 4. Scope (v1 Features)

### 4.1 Must-have

| ID | Feature | Description |
|---|---|---|
| F1 | **Document ingestion** | Upload `.md`, `.txt`, `.pdf`; parse → clean → chunk → embed → index. Idempotent via content hash |
| F2 | **Ensemble retrieval** | BM25 (lexical) + Chroma vector search (dense), fused with Reciprocal Rank Fusion (RRF); weights configurable |
| F3 | **Grounded answer generation** | Gemini generates from retrieved context only; structured output with citations |
| F4 | **Abstain / fallback** | If retrieval confidence is below a threshold or the model flags insufficient context → "can't answer" + escalation message |
| F5 | **Conversation memory** | Session-based chat history (stored in SQLite); follow-up questions are rewritten into standalone queries |
| F6 | **Evaluation harness** | Retrieval + generation metrics, run from CLI and API, results stored in SQLite, CI threshold gate |
| F7 | **Feedback capture** | Thumbs up/down + optional comment per answer |
| F8 | **Observability** | Structured JSON logs, request IDs, per-stage latency & token usage, `/health` and `/ready` |

### 4.2 Nice-to-have (explicitly deferred)

Cross-encoder reranking, query expansion/multi-query, streaming responses (SSE), semantic caching, admin auth/RBAC, Ragas integration.

> **Scope guard:** anything not in §4.1 needs a written justification before it enters the backlog.

---

## 5. Functional Requirements

### 5.1 Ingestion (F1)

- **FR-1.1** Accept file upload via `POST /v1/documents`; supported types: `.md`, `.txt`, `.pdf`. Max size configurable (default 10 MB).
- **FR-1.2** Compute SHA-256 of normalised content; if identical to an existing document, return the existing record (idempotent, no re-embedding).
- **FR-1.3** Chunk using a recursive splitter that respects headings/paragraphs. Defaults: chunk size 800 chars, overlap 120 (configurable). Each chunk stores `document_id`, `chunk_index`, `heading_path` (if available), and `page` (PDF).
- **FR-1.4** Embed chunks via Gemini embeddings in batches with retry/backoff.
- **FR-1.5** Persist documents and chunks in SQLite (**source of truth**); add embeddings to in-memory Chroma and the BM25 index.
- **FR-1.6** `DELETE /v1/documents/{id}` removes the document, chunks, and index entries.
- **FR-1.7** Ingestion status is tracked: `pending → processing → ready | failed` with error message.

### 5.2 Retrieval — Ensemble (F2)

- **FR-2.1** Two retrievers implement a common `Retriever` interface:
  - `BM25Retriever` (lexical, in-memory index built from chunks)
  - `VectorRetriever` (Chroma, cosine similarity, Gemini embeddings)
- **FR-2.2** `EnsembleRetriever` runs both retrievers (concurrently), then fuses ranked lists using **Reciprocal Rank Fusion**: `score(d) = Σ w_i / (k + rank_i(d))`, with `k = 60` default and per-retriever weights (default 0.4 BM25 / 0.6 dense).
- **FR-2.3** Return top-`k` (default 5) fused chunks with: fused score, per-retriever rank/score, and source metadata.
- **FR-2.4** Retrieval strategy is selectable per request/eval run: `dense`, `bm25`, or `ensemble` (default). This is what makes ensemble benefit *provable*.
- **FR-2.5** Optional metadata filter (e.g., `document_id`, `tags`) applied pre-retrieval.

### 5.3 Generation (F3, F4)

- **FR-3.1** Prompt template includes: system rules, retrieved context (numbered `[1]..[k]`), chat history summary, and the standalone question.
- **FR-3.2** The model must return **structured output** (Pydantic schema):
  ```python
  class AgentAnswer(BaseModel):
      answer: str
      citations: list[int]          # indices of context chunks used
      can_answer: bool              # False if context insufficient
      confidence: Literal["low", "medium", "high"]
  ```
- **FR-3.3** Answers must only use provided context. If `can_answer = false` **or** top fused score < `MIN_RETRIEVAL_SCORE`, return the fallback response and set `escalate = true`.
- **FR-3.4** Citations are resolved server-side to `{document_title, chunk_id, page, snippet}` — never trust model-invented sources.
- **FR-3.5** Basic prompt-injection hardening: retrieved text is delimited and labelled as untrusted data; the system prompt instructs the model to ignore instructions inside context.

### 5.4 Conversation (F5)

- **FR-4.1** `POST /v1/chat` accepts `{session_id?, message}`; creates a session if none is given.
- **FR-4.2** For follow-ups, an LLM step rewrites `(history, message)` into a standalone query used for retrieval. Skipped on the first turn.
- **FR-4.3** History window limited to the last *N* turns (default 6) to bound tokens.
- **FR-4.4** Messages, retrieved chunk IDs, latency, and token counts are persisted per turn.

### 5.5 Evaluation (F6) — see §8 for full detail

### 5.6 Feedback (F7)

- **FR-6.1** `POST /v1/feedback` with `{message_id, rating: up|down, comment?}`.
- **FR-6.2** `GET /v1/feedback?rating=down` lets the maintainer export failing cases to extend the golden dataset.

---

## 6. API Specification

Base path `/v1`. Auth: `X-API-Key` header (single key from env in v1). All errors use a consistent Pydantic `ErrorResponse {code, message, request_id}`.

| Method | Path | Purpose |
|---|---|---|
| POST | `/documents` | Upload & ingest a document |
| GET | `/documents` | List documents (+ status) |
| GET | `/documents/{id}` | Document detail |
| DELETE | `/documents/{id}` | Remove document and its index entries |
| POST | `/chat` | Ask a question (optionally within a session) |
| GET | `/sessions/{id}` | Conversation history |
| POST | `/feedback` | Submit thumbs up/down |
| POST | `/evals/runs` | Start an evaluation run (dataset, strategy, params) |
| GET | `/evals/runs` | List runs |
| GET | `/evals/runs/{id}` | Run summary + per-case results |
| GET | `/evals/compare?run_ids=a,b` | Side-by-side metric comparison |
| GET | `/health` | Liveness |
| GET | `/ready` | Readiness (DB reachable, index loaded, Gemini key configured) |

### Example: `POST /v1/chat`

**Request**
```json
{ "session_id": null, "message": "How do I reset my VPN password?", "strategy": "ensemble" }
```

**Response**
```json
{
  "session_id": "b1f0...",
  "message_id": "9c2e...",
  "answer": "Open the VPN portal, choose 'Forgot password', ... [1]",
  "can_answer": true,
  "escalate": false,
  "confidence": "high",
  "citations": [
    { "index": 1, "document_title": "VPN Guide", "chunk_id": "c_184", "page": null,
      "snippet": "To reset your VPN password, go to ..." }
  ],
  "usage": { "latency_ms": 1840, "input_tokens": 1320, "output_tokens": 210 }
}
```

---

## 7. Architecture & Design

### 7.1 Design principles (SOLID applied)

| Principle | How it's applied here |
|---|---|
| **S**ingle Responsibility | Separate modules for parsing, chunking, embedding, retrieval, generation, evaluation, persistence. Routers contain no business logic |
| **O**pen/Closed | New retriever/reranker/LLM added by implementing an interface, not editing the pipeline |
| **L**iskov | Any `Retriever` (dense, BM25, ensemble) is substitutable; the RAG pipeline only knows the interface |
| **I**nterface Segregation | Small `Protocol`s: `Retriever`, `Embedder`, `LLMClient`, `DocumentParser`, `Chunker`, `Judge` |
| **D**ependency Inversion | Services depend on protocols; concrete Gemini/Chroma/SQLAlchemy adapters are wired in one composition root via FastAPI `Depends` |

Additional conventions: typed everything (Pydantic v2 + type hints, `mypy --strict` on core), settings via `pydantic-settings`, no global state outside the composition root, pure functions for scoring/fusion (easy to unit-test).

### 7.2 Layered architecture

```
┌──────────────────────────────────────────────────────────┐
│ API layer (FastAPI routers, schemas, auth, error handler)│
├──────────────────────────────────────────────────────────┤
│ Service layer                                            │
│  IngestionService · ChatService · EvaluationService      │
│  FeedbackService                                         │
├──────────────────────────────────────────────────────────┤
│ Domain / RAG core (framework-agnostic)                   │
│  Chunker · Retriever(s) · EnsembleFusion · PromptBuilder │
│  AnswerGenerator · QueryRewriter · Metrics · Judge       │
├──────────────────────────────────────────────────────────┤
│ Adapters / Infrastructure                                │
│  GeminiLLM · GeminiEmbedder · ChromaStore · BM25Index    │
│  SQLAlchemy repositories · Logging/Tracing               │
└──────────────────────────────────────────────────────────┘
```

### 7.3 Data flow

**Ingestion**
`Upload → validate → hash/dedupe → parse → chunk → persist chunks (SQLite) → embed (Gemini) → add to Chroma + BM25 → status=ready`

**Query**
`Message → (rewrite w/ history) → ensemble retrieve (BM25 ∥ dense → RRF) → score gate → build prompt → Gemini structured answer → resolve citations → persist turn → respond`

### 7.4 In-memory ChromaDB — operational note

Chroma runs in-memory, so the index is **lost on restart**. Design decision:

- **SQLite is the source of truth** (documents + chunks, and stored embeddings as a BLOB column to avoid re-paying for embedding calls).
- On startup (FastAPI `lifespan`), an `IndexBootstrapper` rebuilds Chroma + BM25 from SQLite and flips `/ready` to true only when complete.
- The Chroma store is hidden behind a `VectorStore` protocol, so swapping to persistent Chroma or another store later is a one-class change.
- Known limit: single-process, memory-bound. Acceptable for v1 KB sizes (≤ ~50k chunks). Run with **one worker** (or each worker rebuilds its own index).

### 7.5 Data model (SQLAlchemy / SQLite)

| Table | Key columns |
|---|---|
| `documents` | id, title, filename, content_hash (unique), status, error, created_at |
| `chunks` | id, document_id (FK), chunk_index, text, heading_path, page, embedding (BLOB), token_count |
| `sessions` | id, created_at |
| `messages` | id, session_id (FK), role, content, rewritten_query, retrieved_chunk_ids (JSON), strategy, can_answer, escalate, latency_ms, input_tokens, output_tokens, created_at |
| `feedback` | id, message_id (FK), rating, comment, created_at |
| `eval_datasets` | id, name, version, created_at |
| `eval_cases` | id, dataset_id (FK), question, reference_answer, relevant_chunk_ids / relevant_doc_ids (JSON), should_abstain (bool) |
| `eval_runs` | id, dataset_id, config (JSON: strategy, weights, k, models), git_sha, aggregate_metrics (JSON), created_at |
| `eval_results` | id, run_id, case_id, retrieved_ids (JSON), answer, per-case metric scores (JSON), judge_rationale |

Schema migrations: **Alembic** from day one.

### 7.6 Technology mapping

| Concern | Choice | Notes |
|---|---|---|
| Web framework | FastAPI | Async endpoints, DI, OpenAPI |
| Validation/Settings | Pydantic v2 + pydantic-settings | Request/response models, LLM structured output, config |
| LLM + embeddings | Gemini API via `langchain-google-genai` | Model names are env-configurable, not hard-coded |
| Orchestration | LangChain (used narrowly) | Text splitters, loaders, Chroma/BM25 wrappers, structured-output; keep the domain core behind our own interfaces so LangChain is replaceable |
| Vector store | ChromaDB (in-memory) | Behind `VectorStore` protocol |
| Lexical search | `rank_bm25` via LangChain `BM25Retriever` | Rebuilt on ingest/startup |
| Relational DB | SQLite + SQLAlchemy 2.0 (async via `aiosqlite`) | WAL mode enabled |
| Packaging | **uv** | `pyproject.toml`, lockfile committed |
| Lint/Type/Test | ruff, mypy, pytest (+ pytest-asyncio), httpx | |

---

## 8. Evaluation Framework (First-Class Feature)

### 8.1 Objectives

1. Quantify retrieval and generation quality with repeatable numbers.
2. Prove (or disprove) that the ensemble retriever beats single retrievers.
3. Block regressions in CI.

### 8.2 Golden dataset

- JSONL file in `evals/datasets/` (versioned in git) imported into `eval_datasets` / `eval_cases`.
- Each case: `question`, `reference_answer`, `relevant_doc_ids` (and optionally `relevant_chunk_ids`), and `should_abstain` for out-of-scope questions.
- **Minimum 50 cases at launch**: ~70% answerable single-doc, ~15% multi-doc / paraphrased, ~15% unanswerable (abstain tests).
- Growth path: thumbs-down feedback → triage → new cases.
- Optional helper: a script that uses Gemini to *draft* synthetic Q&A from chunks; **a human must review before adding** to the dataset.

### 8.3 Metrics

**Retrieval (deterministic, no LLM cost)**

| Metric | Definition |
|---|---|
| Hit@k / Recall@k | Relevant doc/chunk appears in top-k |
| MRR | Mean reciprocal rank of first relevant result |
| nDCG@k | Rank-aware gain |
| Context precision@k | Fraction of retrieved chunks that are relevant |

**Generation (LLM-as-judge using Gemini, structured Pydantic verdicts)**

| Metric | Question the judge answers |
|---|---|
| **Faithfulness / groundedness** | Is every claim in the answer supported by retrieved context? |
| **Answer relevance** | Does the answer address the question asked? |
| **Answer correctness** | Does it agree with the reference answer? |
| **Citation accuracy** | Do cited chunks actually support the cited statements? |

**Behavioural**

| Metric | Definition |
|---|---|
| Abstention accuracy | Correctly refuses on `should_abstain` cases; doesn't refuse answerable ones (report precision/recall) |
| Latency p50/p95, tokens/query | From stage timings |

**Judge reliability:** judge uses a fixed prompt, temperature 0, and a *different/stronger* model setting than the generator where practical; periodically spot-check judge scores against ~20 human labels and record agreement.

### 8.4 Running evals

- **CLI:** `uv run python -m ihelp.evals run --dataset core-v1 --strategy ensemble`
- **API:** `POST /v1/evals/runs`
- **Comparison:** `--strategy all` runs `dense`, `bm25`, `ensemble` over the same dataset; `GET /v1/evals/compare` renders a metric table.
- Each run stores config + git SHA + aggregate and per-case results for reproducibility.
- **Weight sweep (small):** optional grid over ensemble weights (e.g., 0.2/0.8 … 0.8/0.2) to pick defaults empirically.

### 8.5 Quality gates (initial targets — tune after first baseline)

| Metric | Gate |
|---|---|
| Hit@5 (ensemble) | ≥ 0.90 |
| MRR (ensemble) | ≥ 0.70 |
| Faithfulness | ≥ 0.90 |
| Answer relevance | ≥ 0.85 |
| Abstention accuracy | ≥ 0.85 |
| Ensemble vs best single retriever (Hit@5) | ≥ −0 (must not be worse) |

CI runs a **smaller "smoke" dataset** (≈15 cases) on every PR with the gate; the full set runs nightly/manually (LLM cost control). Fail the build if any gate is missed by more than a tolerance (default 0.03) vs. the stored baseline.

---

## 9. Non-Functional Requirements (Production Readiness)

| Area | Requirement |
|---|---|
| **Performance** | `/chat` p95 ≤ 6 s end-to-end (target p50 ≤ 3 s); retrieval stage p95 ≤ 300 ms at 10k chunks |
| **Reliability** | Gemini calls: timeouts, exponential backoff with jitter, max retries, circuit-breaker-style fail-fast; graceful 503 with clear error |
| **Security** | API-key auth; secrets only via env; upload type/size validation; no raw stack traces to clients; prompt-injection mitigations (FR-3.5); PII not logged by default |
| **Observability** | JSON structured logs; `request_id` propagated; per-stage timings (rewrite, retrieve, generate); token/cost counters; optional LangSmith/OpenTelemetry hook behind a flag |
| **Config** | 12-factor: all tunables (models, k, weights, chunk size, thresholds, timeouts) in `pydantic-settings`; `.env.example` provided |
| **Testing** | Unit (chunking, RRF fusion, metrics, prompt builder), integration (API + SQLite + Chroma with a fake LLM/embedder), contract tests for Gemini adapters (recorded/mocked); coverage target ≥ 80% on domain + services |
| **Determinism** | LLM temperature low (≤ 0.2) for answers, 0 for judge/rewriter; fake deterministic embedder for tests |
| **Cost control** | Embedding cache via stored vectors; batch embeds; max context tokens; eval smoke set in CI |
| **Deployment** | Dockerfile (uv-based, multi-stage, non-root), single container, `/health` + `/ready` probes, graceful shutdown |
| **Maintainability** | ruff + mypy in pre-commit and CI; ADRs for key decisions; README with quickstart |
| **Rate limiting** | Simple per-key in-process limiter (e.g., `slowapi`) |

---

## 10. Project Structure

```
ihelp/
├── pyproject.toml            # managed with uv
├── uv.lock
├── .env.example
├── Dockerfile
├── alembic/
├── evals/
│   ├── datasets/             # core-v1.jsonl, smoke-v1.jsonl
│   └── baselines/            # stored baseline metrics for the CI gate
├── src/ihelp/
│   ├── main.py               # app factory + lifespan (index bootstrap)
│   ├── config.py             # pydantic-settings
│   ├── container.py          # composition root / DI wiring
│   ├── api/
│   │   ├── routers/          # documents, chat, feedback, evals, health
│   │   ├── schemas.py
│   │   └── deps.py, errors.py, auth.py
│   ├── services/             # ingestion, chat, evaluation, feedback
│   ├── domain/
│   │   ├── interfaces.py     # Protocols: Retriever, Embedder, LLMClient, VectorStore, Judge...
│   │   ├── chunking.py
│   │   ├── retrieval/        # dense.py, bm25.py, ensemble.py (RRF)
│   │   ├── generation/       # prompts.py, answerer.py, rewriter.py
│   │   └── evaluation/       # metrics.py, judge.py, runner.py
│   ├── adapters/
│   │   ├── gemini.py         # LLM + embeddings
│   │   ├── chroma_store.py
│   │   └── parsers.py
│   ├── db/                   # models.py, session.py, repositories.py
│   └── observability/        # logging.py, timing.py
└── tests/
    ├── unit/
    ├── integration/
    └── fakes.py              # FakeLLM, FakeEmbedder
```

---

## 11. Milestones

| Phase | Deliverable | Exit criteria |
|---|---|---|
| **M0 — Foundations** | uv project, config, DB models + Alembic, logging, health endpoints, CI (ruff, mypy, pytest) | App boots; CI green |
| **M1 — Ingestion & Dense RAG** | Parse/chunk/embed/index, Chroma + SQLite rebuild on startup, basic `/chat` with citations | Answer a question end-to-end |
| **M2 — Ensemble retrieval** | BM25 + RRF + strategy switch; abstain gate; conversation rewrite | Strategy selectable per request |
| **M3 — Evaluation harness** | Golden dataset v1, retrieval + judge metrics, CLI + API, compare endpoint, CI smoke gate | Baseline report for dense vs bm25 vs ensemble |
| **M4 — Hardening** | Retries/timeouts, rate limit, API-key auth, feedback endpoint, Dockerfile, README, tuning of weights/thresholds | NFR checklist passes |

---

## 12. Success Metrics

**Quality (offline):** targets in §8.5.
**Product (online, once used):** thumbs-up rate ≥ 75%; abstain/escalation rate tracked (healthy band 10–25% initially); share of answers with ≥ 1 valid citation ≥ 95%.
**Engineering:** CI green; coverage ≥ 80% core; zero un-gated releases.

---

## 13. Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| In-memory Chroma loses data on restart | Downtime until rebuild | SQLite as source of truth + stored embeddings + `/ready` gating; `VectorStore` protocol for easy swap |
| LLM-judge bias/noise | Misleading metrics | Temp 0, fixed prompts, human spot-checks, track agreement; rely on deterministic retrieval metrics as anchor |
| Golden set too small/biased | False confidence | Grow from feedback; include abstain and paraphrase cases; version datasets |
| Gemini rate limits / latency / model deprecation | Failed or slow answers | Backoff, timeouts, model names in config, adapter isolation |
| Hallucination despite grounding | Trust erosion | Structured output + abstain gate + faithfulness gate in CI + server-side citation resolution |
| Prompt injection via KB docs | Unsafe behaviour | Delimited untrusted context, instruction-ignoring system rule, upload restricted to admins |
| LangChain API churn | Maintenance cost | Use narrowly behind own interfaces; pin versions in `uv.lock` |
| SQLite write contention | Slow ingestion under load | WAL mode, short transactions, single-writer ingestion queue |

---

## 14. Open Questions

1. What is the real KB source for v1 (Markdown folder, PDFs, exported wiki)? This drives parser priorities.
2. Which Gemini chat and embedding models to standardise on after the first eval baseline (cost vs. quality)?
3. Should the escalation path in v1 be only a message, or a simple `escalations` record in SQLite for later ticketing integration?
4. Is single-key auth enough, or is per-user identity needed for feedback attribution?
5. Expected KB size and concurrent users (to confirm in-memory Chroma is adequate)?

---

## 15. Definition of Done (v1)

- [ ] All §4.1 features implemented with FR acceptance tests
- [ ] Golden dataset (≥ 50 cases) + smoke set committed; baseline report produced for dense / bm25 / ensemble
- [ ] Ensemble meets or beats best single retriever on Hit@5 and MRR
- [ ] CI enforces lint, types, tests, and the eval smoke gate
- [ ] Container builds and runs with `/health` and `/ready` working
- [ ] README: quickstart, config reference, how to run evals, architecture diagram
