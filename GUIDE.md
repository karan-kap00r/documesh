# DocuMesh — Working Guide

DocuMesh is a RAG (Retrieval-Augmented Generation) service over your own
documentation. You **ingest** documents, they get chunked + embedded + indexed, and
you can then **search** them or **ask questions** that are answered strictly from
that content.

---

## 1. Prerequisites (what you need)

- **Docker Desktop** (with Docker Compose). Nothing else is required on your
  machine — Python, PostgreSQL and pgvector all run inside containers.
- Optional: `curl` for the examples below (built into macOS/Linux).
- No API keys are needed to start — the default providers are deterministic
  "fake" implementations so everything runs offline.

---

## 2. Quick start

```bash
# from the project root
docker compose up --build
```

This starts three services:

| Service | What it does | Port |
|---|---|---|
| `api` | FastAPI app. Applies DB migrations on start, serves all endpoints. | 8000 |
| `worker` | Long-running process that picks up ingestion jobs and processes them. | — |
| `postgres` | PostgreSQL 16 + pgvector. Stores documents, chunks, embeddings, jobs. | 5432 |

Check it's alive:

```bash
curl localhost:8000/health   # {"status":"ok","service":"documesh"}
curl localhost:8000/ready    # {"status":"ready","database":"available"}
```

Interactive API docs (Swagger): <http://localhost:8000/docs>

To stop: `docker compose down` (add `-v` to also wipe the database).

> **Deploying to production?** Use the hardened profile instead:
>
> ```bash
> cp .env.production.example .env.production   # fill in real secrets
> docker compose -f docker-compose.prod.yml --env-file .env.production up -d --build
> ```
>
> It builds the slim non-root runtime image (no tests/dev deps), keeps PostgreSQL
> off the host, disables `/docs`, and refuses to start with a default DB password
> or an empty CORS allowlist. See [SECURITY.md](SECURITY.md) and the README's
> *Production deployment* section.

---

## 3. How the system works (workflow)

### Ingestion (write path)

```text
POST /documents ──▶ durable job (PENDING) ──▶ 202 Accepted
                          │
                    worker claims job
                          ▼
   normalize → hash → (new version) → chunk → embed → store chunks
                          ▼
                   job COMPLETED (document_id + version_id)
```

Ingestion is **asynchronous**: the POST returns immediately with a `job_id`. A
background worker does the real work. Poll the job endpoint to know when it's done.

### Query (read path)

```text
Question
   │
   ▼
Semantic search (pgvector)  +  Lexical search (PostgreSQL full-text)
   │                                   │
   └──────────────┬────────────────────┘
                  ▼
        RRF rank fusion (merge both lists)
                  ▼
        Reranker (cross-encoder rescores candidates)
                  ▼
        Context builder (bounded, deduplicated, labelled S1..Sn)
                  ▼
        Prompt builder (system instructions + untrusted context + question)
                  ▼
        LLM provider (Gemini or fake)
                  ▼
        Grounded answer + source metadata
```

---

## 4. Endpoints — what each one is for

All app endpoints are under `/api/v1` (except `/health` and `/ready`).

### Health
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Process is up (no DB check). |
| GET | `/ready` | Process can reach the database. |

### Documents & ingestion
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/documents` | **Submit a document** for ingestion. Returns `202` + `job_id`. |
| GET | `/api/v1/documents` | List documents (pagination + filters: `technology`, `document_type`, `status`). |
| GET | `/api/v1/documents/{id}` | One document's detail (status, active version, chunk count). |
| GET | `/api/v1/documents/{id}/versions` | Version history (ACTIVE vs SUPERSEDED). |
| GET | `/api/v1/documents/{id}/chunks` | Chunks of the active version (or `?version_number=N`). |
| DELETE | `/api/v1/documents/{id}` | **Soft-delete (archive)**. Archived docs are excluded from search. |
| GET | `/api/v1/ingestion-jobs/{job_id}` | **Poll ingestion progress**: `PENDING → PROCESSING → COMPLETED / FAILED`. |

### Search (retrieval only — no LLM)
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/search` | Retrieve ranked chunks. `mode`: `hybrid` (default), `semantic`, `lexical`, `hybrid_rerank`. |

### Ask (full RAG — uses the LLM)
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/query` | **Ask a question.** Runs retrieval → rerank → context → prompt → LLM, returns a grounded answer + sources (citations validated). |
| POST | `/api/v1/query/stream` | **Ask a question, streamed.** Same pipeline, delivered as Server-Sent Events: `sources` → `token`… → `citations` → `done`. |

### Internal / debugging (non-production only)
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/rag/context` | Inspect the assembled context + prompt **without** calling the LLM. Not mounted when `APP_ENV=production`. |

---

## 5. Worked example (copy‑paste)

### Step 1 — Ingest a document

```bash
curl -X POST localhost:8000/api/v1/documents \
  -H 'Content-Type: application/json' \
  -d '{
    "title": "JWT Authentication",
    "slug": "jwt-authentication",
    "technology": "security",
    "content_format": "markdown",
    "content": "# JWT\n\n## Validation\n\nJWT token validation verifies the signature and checks expiry before granting access."
  }'
```

Response (`202`):

```json
{"job_id": 1, "status": "PENDING", "status_url": "/api/v1/ingestion-jobs/1", "created": true}
```

### Step 2 — Wait for the worker

```bash
curl localhost:8000/api/v1/ingestion-jobs/1
```

Repeat until `"status": "COMPLETED"`. Note the `document_id`.

### Step 3 — Ask a question (full RAG)

```bash
curl -X POST localhost:8000/api/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"query": "How does JWT validation work?"}'
```

Response:

```json
{
  "answer": "JWT validation verifies the signature and checks expiry ...",
  "sources": [
    {"source_id": "S1", "chunk_id": 1, "document_id": 1,
     "document_version_id": 1, "document_title": "JWT Authentication"}
  ],
  "mode": "hybrid_rerank",
  "provider": "fake",
  "model": "gemini-2.0-flash",
  "insufficient_context": false,
  "usage": {"input_tokens": 120, "output_tokens": 20, "total_tokens": 140}
}
```

> `sources` = the context given to the model, labelled `S1`, `S2`, … Each
> `cited` flag and the `citation_violations` list report whether the answer's
> `[Sn]` references actually pointed at supplied sources (fabricated refs are
> stripped by default).

### Optional — retrieval only (no LLM)

```bash
curl -X POST localhost:8000/api/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "JWT validation", "top_k": 5, "mode": "hybrid"}'
```

Modes: `semantic` (vector only), `lexical` (keyword only), `hybrid` (fused),
`hybrid_rerank` (fused + reranked).

### Optional — stream the answer

```bash
curl -N -X POST localhost:8000/api/v1/query/stream \
  -H 'Content-Type: application/json' \
  -d '{"query": "How does JWT validation work?"}'
```

Events arrive in a fixed order: `sources` (before any token), then `token`
chunks, then `citations` (valid/fabricated labels), then `done`. On failure a
terminal `error` event carries a safe code/message.

---

## 6. Environment variables

Copy `.env.example` to `.env` to override defaults. **No secrets are needed for
the defaults** (fake providers). Values below are the defaults.

### Core
| Variable | Default | Notes |
|---|---|---|
| `APP_ENV` | `local` | `production` hides `/docs` and the internal `/rag/context` route. |
| `LOG_LEVEL` | `INFO` | Structured JSON logs. |
| `API_PORT` | `8000` | Host port for the API. |

### Database
| Variable | Default | Notes |
|---|---|---|
| `POSTGRES_DB` | `documesh` | Main database. |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` | `documesh` | Local dev only. |
| `POSTGRES_TEST_DB` | `documesh_test` | Used by the test suite. |
| `DATABASE_URL` | *(derived)* | Leave empty to derive from the fields above. |

### Embeddings (document + query vectors)
| Variable | Default | Notes |
|---|---|---|
| `EMBEDDING_PROVIDER` | `fake` | `fake` or `openai`. |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Model id. |
| `EMBEDDING_DIMENSION` | `1536` | Must match model; fixes DB column type. |
| `EMBEDDING_API_KEY` | *(empty)* | Required only for `openai`. |

### Retrieval / search
| Variable | Default | Notes |
|---|---|---|
| `SEARCH_DEFAULT_TOP_K` | `5` | Used when `top_k` omitted. |
| `SEARCH_MAX_TOP_K` | `50` | Above this → `422`. |
| `HYBRID_CANDIDATE_MULTIPLIER` | `4` | Candidates per retriever before fusion. |
| `RRF_K` | `60` | Rank-fusion constant. |

### Reranking
| Variable | Default | Notes |
|---|---|---|
| `RERANK_PROVIDER` | `fake` | `fake` or `cohere`. |
| `RERANK_MODEL` | `fake-reranker` | Model id. |
| `RERANK_CANDIDATE_LIMIT` | `20` | Max candidates sent to reranker. |
| `RERANK_API_KEY` | *(empty)* | Required only for `cohere`. |

### Context assembly
| Variable | Default | Notes |
|---|---|---|
| `MAX_CONTEXT_CHUNKS` | `8` | Max sources in the context. |
| `MAX_CONTEXT_CHARACTERS` | `6000` | Character budget for context. |

### LLM (answer generation)
| Variable | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `fake` | `fake` or `gemini`. |
| `LLM_MODEL` | `gemini-2.0-flash` | Model id. |
| `LLM_API_KEY` | *(empty)* | **Required only for `gemini`.** |
| `LLM_TIMEOUT_SECONDS` | `30` | Per-call timeout. |
| `LLM_MAX_OUTPUT_TOKENS` | `1024` | Output cap. |
| `LLM_TEMPERATURE` | `0.2` | Conservative for factual answers. |
| `LLM_MAX_RETRIES` | `1` | Retries for transient failures only. |

### Citations, streaming, evaluation (Step 10)
| Variable | Default | Notes |
|---|---|---|
| `CITATION_STRIP_FABRICATED` | `true` | Strip `[Sn]` refs to non-supplied sources (else reject with 502). |
| `LLM_MAX_STREAM_CHARACTERS` | `16000` | Safety cap on total streamed characters. |
| `LLM_STREAM_IDLE_TIMEOUT_SECONDS` | `30` | Abort a stalled stream. |
| `RAG_PROMPT_VERSION` | `v1` | Prompt version tag on answers. |

---

## 7. Enabling real providers (optional)

Everything works with `fake` providers by default. To use real models, edit `.env`:

**Real answers (Gemini):**
```bash
LLM_PROVIDER=gemini
LLM_API_KEY=your-google-ai-studio-key
```

**Real embeddings (OpenAI):**
```bash
EMBEDDING_PROVIDER=openai
EMBEDDING_API_KEY=sk-...
```
> Changing `EMBEDDING_MODEL`/`EMBEDDING_DIMENSION` requires re-embedding all
> documents (the DB column type is fixed at migration time).

Then restart: `docker compose up -d --build`.

Never commit `.env` — keep secrets out of version control.

---

## 8. Tests

```bash
docker compose run --rm api pytest          # full suite (uses fake providers)
docker compose run --rm api ruff check app tests
docker compose run --rm api mypy app
```

Tests use the dedicated `documesh_test` database and deterministic fake
embedding/reranker/LLM providers — no API keys, no network.

### Evaluate retrieval/citation quality

```bash
# scores hit@k, recall@k, MRR against a labeled query set (no LLM needed)
docker compose exec api python scripts/evaluate_rag.py queries.json --k 5
# also run answers and score citations
docker compose exec api python scripts/evaluate_rag.py queries.json --answers
```

---

## 9. Common questions

- **Why is my document not in search results?** Ingestion is async — poll
  `/api/v1/ingestion-jobs/{job_id}` until `COMPLETED`. Archived documents are
  excluded from search.
- **`/query` says "not enough information".** No usable chunks were retrieved
  (empty or all-archived corpus). The LLM is intentionally not called to avoid
  hallucination.
- **Which endpoint should I use?** Use `/api/v1/query` for an answer;
  `/api/v1/search` if you only want ranked chunks.
- **Need the prompt/context for debugging?** `POST /api/v1/rag/context` (not
  available in production).
