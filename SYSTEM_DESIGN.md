# RAG Vector Search — Full-Stack System Design

A production-oriented architecture proposal that turns the current CLI RAG
pipeline into a **full-stack, multi-tenant web application** that recruiters
can actually demo: FastAPI/Django API, React frontend, async job queue,
observability, auth, and deployment. The design keeps the existing `src/rag`
library untouched as the core engine and layers infrastructure around it.

---

## 1. Goals & Non-Goals

### Goals
- A recruiter can sign up, upload a PDF, ask a question, and watch the
  pipeline run live **end to end** in the browser.
- Show senior-level decisions: async ingestion, layered architecture,
  caching, auth/RBAC, observability, containerized deployment.
- Reuse the existing RAG engine as a pure library (no rewrite).

### Non-Goals
- No vector-DB vendor lock-in decision made here (Chroma → pgvector /
  Qdrant later).
- No auto-scaling/DAG orchestration complexity (Airflow) in v1.

---

## 2. High-Level Architecture

```
                            ┌──────────────────────────────────────────────┐
                            │                 REACT SPA                    │
                            │  Dashboard · Upload · Chat · Trace viewer    │
                            └──────────────────┬───────────────────────────┘
                                               │ HTTPS / JSON
                            ┌──────────────────▼───────────────────────────┐
                            │              API GATEWAY / LB               │
                            │         (nginx / Caddy / cloud LB)          │
                            └──────────────────┬───────────────────────────┘
                                               │
                            ┌──────────────────▼───────────────────────────┐
                            │                 BACKEND API                 │
                            │        FastAPI (async) or Django + DRF      │
                            │  Auth · Tenants · Upload · Chat · Ingestion │
                            └──────┬──────────────┬──────────────┬─────────┘
                                   │              │              │
                    ┌──────────────▼───┐  ┌───────▼───────┐  ┌───▼────────────┐
                    │ RAG ENGINE (lib) │  │  JOB QUEUE    │  │  METADATA DB   │
                    │ src/rag (reuse)  │  │ Redis/Celery  │  │ Postgres (SQL) │
                    │ chunk/embed/_    │  │ or SQS+Worker │  │ users, docs,   │
                    │ retrieve/answer  │  └───────┬───────┘  │ chats, tenants │
                    └──────┬───────────┘          │          └───────┬────────┘
                           │                      │                  │
                  ┌────────▼─────────┐   ┌────────▼────────┐  ┌───────▼────────┐
                  │ VECTOR STORE     │   │ OBJECT STORE    │  │ CACHE Redis    │
                  │ Chroma / Qdrant  │   │ S3 / MinIO      │  │ sessions,      │
                  │ embeddings + meta│   │ source PDFs     │  │ job results,   │
                  └──────────────────┘   └─────────────────┘  │ LLM responses  │
                                                              └────────────────┘
```

### Request flows

**A. Ingestion (async, background)**
```
POST /api/documents (upload)  →  return document_id (202 Accepted)
        │
        ▼
enqueue job {doc_id, tenant_id}  →  Redis queue
        │
        ▼
worker: fetch file → loader → clean → chunk → embed → store vectors + metadata
        │
        ▼
mark document status: pending → indexing → ready | failed (with trace jsonl)
        │
        ▼ (poll / WebSocket)
Frontend poll GET /api/documents/{id} or SSE notifications
```

**B. Question answering (live chat)**
```
POST /api/chats/{id}/messages {text}   → message_id, status: queued
        │
        ▼
worker: validate → rewrite/expand → hybrid retrieve (vector+BM25)
        → RRF fuse → MMR → rerank → LLM → answer + sources
        │
        ▼
store message + retrieved sources (RAG trace) in Postgres
        │
        ▼
WebSocket/SSE push token-by-token answer + source cards to the UI
```

---

## 3. Tech Stack

| Layer            | Choice                                  | Why |
|------------------|-----------------------------------------|-----|
| Backend          | **FastAPI** (recommended)               | Async + background tasks + native WebSocket/SSE; light for ML services. Django if you want batteries-included admin/RBAC. |
| Frontend         | **React** + Vite + TypeScript           | Fast DX, rich chat UI; pair with Tailwind for fast styling. |
| State/Server     | TanStack Query + Zustand                | Server-state caching + light client store. |
| Realtime         | WebSocket (chat tokens) / SSE (status)  | Streaming answers without polling. |
| ORM / DB         | SQLAlchemy (async) + PostgreSQL         | Relational metadata (tenants, docs, chats, messages). |
| Vector store     | Chroma (dev) → pgvector (prod)          | pgvector keeps one DB for metadata + vectors. |
| Object storage   | MinIO / S3                              | Original files + exported traces. |
| Queue            | Celery + Redis (or Dramatiq)            | Durable async ingestion & inference. |
| Models           | Sentence-Transformers + Groq/self-host  | Existing RAG engine. |
| Auth/RBAC        | JWT + OAuth2 (FastAPI) / Django all-auth | Multi-tenant isolation by `tenant_id`. |
| Observability    | Prometheus + Grafana + OpenTelemetry    | Metrics, traces, logs; reuse `Tracer`. |
| Deployment       | Docker Compose → Kubernetes / PaaS      | One-command local demo. |

---

## 4. Backend API Design (FastAPI)

```
API                  | Method | Description
---------------------|--------|--------------------------------------------
/auth/register       |  POST  | create tenant + user
/auth/login          |  POST  | issue JWT
/tenants/me          |  GET   | current tenant profile + quotas
/documents           |  POST  | multipart upload → 202 + doc_id
/documents           |  GET   | list my docs + ingestion status
/documents/{id}      |  GET   | status, chunk count, trace
/documents/{id}      |  DELETE| remove doc + vectors + files
/chats               |  POST  | create chat
/chats/{id}/messages |  POST  | ask a question (async)
/chats/{id}/messages |  GET   | list messages + sources
/ws/chat/{id}        |  WS    | stream answer tokens + retrieval events
/admin/tenants       |  GET   | (admin) quota & usage
/health  /metrics    |  GET   | liveness + Prometheus metrics
```

**Layering (preserves the existing library):**

```
┌────────────────────────────────────────────────────────────┐
│  api/        routes, schemas (pydantic), auth deps        │
│  services/   orchestration: ingestion.py, chat.py         │
│  workers/    celery tasks wrapping services                │
│  repos/      data access (SQLAlchemy queries)              │
│  rag engine  src/rag (imported as-is, no changes)         │
└────────────────────────────────────────────────────────────┘
```

Example: chat service calls the existing library, then persists.

```python
# services/chat.py (illustration only)
async def answer_message(db, doc_set, question):
    hits = retriever.retrieve(question, metadata_filter={"tenant_id": ...})
    system, user = prompts.build_rag_messages(question, hits)
    answer = llm.complete(user, system)
    await save_message(db, question, answer, hits)   # hits = RAG trace
    return answer, hits
```

---

## 5. Frontend (React) Design

```
src/
  app/          routers, providers (auth, query client, ws)
  components/
    chat/       ChatWindow, MessageBubble, SourceCard, TokenStream
    documents/  UploadDropzone, DocTable, IngestionStatusBadge
    layout/     Sidebar, Header, TenantSwitcher, ThemeToggle
    ui/         Button, Input, Modal, Toast (design system)
  features/
    auth/       LoginPage, RegisterPage
    chat/       useChat (WS hook), ChatPage
    docs/       DocumentsPage, useUploadDocuments
  api/          typed client (fetch wrappers), endpoints.ts
  hooks/        useWebSocket, useDocumentStatus (polling+SSE)
  stores/       sessionStore (Zustand)
  styles/       Tailwind tokens (dark/light)
```

### Key UX moments (impression matters)
1. **Live streaming answer** — WebSocket streams tokens and stages
   (`retrieving → reranking → answering`) in real time.
2. **Source cards** — each answer shows clickable source snippets with page
   numbers; clicking opens a PDF preview with the highlight.
3. **Trace inspector** — a timeline panel showing load/chunk/embed/
   retrieve/answer durations pulled from the RAG trace (the `Tracer` already
   produces this — expose it, don't hide it).
4. **Upload → auto-index → ready** with live progress states.
5. Polished data-table, empty states, skeletons; theme switch.

---

## 6. Database Schema (Postgres, simplified)

```sql
tenants      (id, name, quota_limit, created_at)
users        (id, tenant_id, email, password_hash, role)
documents    (id, tenant_id, filename, s3_key, status, chunk_count, trace_key)
chats        (id, tenant_id, title, created_at)
messages     (id, chat_id, role, content, sources JSONB, created_at)
vector_index (tenant_id, chunk_id, embedding, metadata JSONB)   -- pgvector table
api_quota    (tenant_id, date, requests)                        -- rate limiting
```

All RAG reads filter by `tenant_id` (row-level isolation). `sources` is
stored as JSONB so the UI can render source cards from messages without a
second fetch.

---

## 7. Multi-Tenancy, Security & Compliance
- **Isolation**: every table carries `tenant_id`; every query is scoped;
  vector metadata also stores `tenant_id` so Chroma/pgvector filters match.
- **Auth**: OAuth2/JWT with scopes (`tenant:read`, `tenant:write`, `admin`);
  refresh tokens; optional 2FA.
- **Uploads**: validate type/size (e.g. ≤25MB, only pdf/txt/docx) before
  enqueue; antivirus scan hook optional.
- **Prompt injection**: the existing prompt already says "use ONLY the
  provided context"; add output filtering in the service layer.
- **Secrets**: `GROQ_API_KEY` stays server-side via env/secrets manager;
  never exposed to the SPA.
- **Rate limiting**: per-tenant quota on `POST /messages`.

---

## 8. Reliability & Performance
- Queue ingestion and inference so HTTP stays fast; 202 + poll/WS pattern.
- LRU-model serving: keep SentenceTransformer + CrossEncoder warm in the
  worker process (single model per worker, not per request).
- Caches:
  - **Redis** — job status, short-lived LLM/rerank results, session store.
  - **DiskCache** — existing TTL cache for repeated embeddings/answers.
- Pagination, indexes on `(tenant_id, created_at)`, JSONB GIN indexes on
  `metadata`.
- Graceful degradation: if reranker/BM25 unavailable, fall back to vector-only.

---

## 9. Observability (reuse existing `Tracer`)
- Convert `Tracer` emit into OpenTelemetry spans (durations already recorded).
- Structured logs: `{tenant_id, doc_id, chat_id, stage, duration_ms}`.
- Metrics: ingestion throughput, retrieval p50/p95, LLM latency, queue depth.
- Trace viewer: the stored JSONL per run powers the frontend trace panel.

---

## 10. Deployment Topology

```
Local dev (docker compose):
  react:nginx  →  fastapi:8080  →  postgres · redis · minio
                               ↳  worker (celery)  ↳  models dir mounted

Prod (k8s / PaaS):
  ingress → api (2+ replicas, autoscaled)
          → worker (horizontal, queue-scaled, warm models)
          → postgres (managed) · redis (managed) · s3 (managed)
          → prometheus + grafana · loki · otel collector
```

### CI/CD
- GitHub Actions: run `pytest tests/` + `pyflakes`, build frontend, build &
  push images, deploy to staging, run smoke queries against a seeded PDF.

---

## 11. Suggested Implementation Roadmap

1. **API layer** — auth, documents CRUD, chat CRUD (no engine yet) on FastAPI.
2. **Async ingestion** — Celery worker wraps `pipeline.index` per doc; status
   endpoints; MinIO upload.
3. **Chat API** — worker wraps `Retriever` + `llm.complete`; persist messages
   + sources JSONB.
4. **React app** — auth pages, documents page with live status, chat page with
   streaming WebSocket + source cards.
5. **Trace panel** — expose per-run JSONL from `Tracer` in the UI.
6. **Hardening** — multi-tenant scoping everywhere, rate limits, observability
   stack (Prometheus/OTel/Grafana), Docker Compose for the whole stack.
7. **Polish** — theming, empty/loading states, demo seed data, README with
   architecture diagram + screenshots.

---

## 12. What Stays vs What's New

| Component                          | Action            |
|------------------------------------|-------------------|
| `src/rag` engine (chunk/embed/_retrieve/answer) | **Reuse as-is** (library) |
| `Tracer`, cache, settings, connector registry  | **Reuse**, expose over API |
| `pipeline.py`                    | Split into per-doc/per-chat service calls (thin wrapper) |
| CLI (`main.py`)                   | Keep for ops/debugging; UI is the primary path |
| New: API, DB, queue, React SPA, auth, deploy   | **Build new** around the engine |

The value proposition for a recruiter: the same core RAG machinery is shown
working as a **product** — real-time chat, ingestion pipeline, per-tenant
isolation, and observable internals — not just a script.