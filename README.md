# DocuMesh

**An evaluated, production-oriented RAG service over your own technical documentation.**

DocuMesh ingests documents, chunks and embeds them into PostgreSQL + pgvector,
retrieves answers with hybrid search (semantic + full-text), reranks candidates,
and generates **grounded, citation-checked** answers from an LLM — or streams them
token-by-token. Everything runs end-to-end with no credentials using deterministic
"fake" providers, so you can clone, start, and explore before wiring real models.

[![CI](https://github.com/karan-kap00r/documesh/actions/workflows/ci.yml/badge.svg)](https://github.com/karan-kap00r/documesh/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-%E2%9C%93-009688.svg)](https://fastapi.tiangolo.com/)



## Highlights

- **Asynchronous ingestion** — durable job queue in PostgreSQL (`FOR UPDATE SKIP
  LOCKED`), bounded retries with exponential backoff, crash-safe leases, stuck-job
  recovery, and idempotent (content-hash) processing.
- **Hybrid retrieval** — pgvector cosine search fused with PostgreSQL full-text
  search via Reciprocal Rank Fusion (RRF); per-retriever ranks exposed.
- **Reranking** — pluggable cross-encoder reranker (Cohere-compatible) with one
  bounded retry and an explicit, logged RRF fallback.
- **Grounded generation** — provider-independent LLM layer (Gemini or fake), strict
  prompt separation (retrieved text is untrusted *data*), bounded output, timeouts,
  and no LLM call when there is no usable context.
- **Citation validation** — every `[Sn]` the model emits is checked against the
  sources actually supplied; fabricated references are stripped or rejected.
- **Streaming** — `POST /api/v1/query/stream` delivers answers as Server-Sent
  Events with a fixed event protocol.
- **Evaluation harness** — deterministic hit@k / recall@k / MRR and citation-quality
  metrics against a labeled query set.
- **Production-minded** — non-root runtime image, production compose profile that
  rejects default DB passwords and requires an explicit CORS allowlist, and safe
  error handling that never leaks provider/SQL/stack details.

## Architecture

```text
                 ┌──────────── ingestion (async) ───────────┐
 POST /documents │ job (PENDING) → worker → normalize → hash  │
                 │ → version → chunk → embed → store chunks │
                 └─────────────────┬─────────────────────────┘
                                   ▼
                          PostgreSQL + pgvector
                                   │
 POST /query ──► hybrid retrieval (vector + FTS) ──► RRF ──► rerank
                                   ▼
                 context builder ──► prompt builder ──► LLM provider
                                   ▼
                 grounded answer + citations (or streamed over SSE)
```

See the sections below for the full design of each stage, and [GUIDE.md](GUIDE.md)
for a task-oriented walkthrough.

## Quick start

Requires Docker + Docker Compose. Nothing else is needed on the host.

```bash
git clone <your-repo-url> documesh && cd documesh
cp .env.example .env            # local defaults; no secrets required
docker compose up --build
```

The API applies migrations before serving; the worker waits until the API is
healthy.

```bash
curl localhost:8000/health      # {"status":"ok","service":"documesh"}
curl localhost:8000/ready       # {"status":"ready","database":"available"}
```

Interactive docs: <http://localhost:8000/docs>.

### Ask a question end-to-end

```bash
# 1) submit a document (returns 202 + job_id)
curl -X POST localhost:8000/api/v1/documents \
  -H 'Content-Type: application/json' \
  -d '{"title":"JWT","slug":"jwt","technology":"security",
       "content_format":"markdown",
       "content":"# JWT\n\nJWT validation verifies the signature and checks expiry."}'

# 2) poll until "COMPLETED"
curl localhost:8000/api/v1/ingestion-jobs/1

# 3) ask (grounded answer + validated citations)
curl -X POST localhost:8000/api/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"How does JWT validation work?"}'

# or stream it as SSE
curl -N -X POST localhost:8000/api/v1/query/stream \
  -H 'Content-Type: application/json' \
  -d '{"query":"How does JWT validation work?"}'
```

With default `fake` providers the answer is a deterministic, grounded summary that
cites the supplied source labels. Set `LLM_PROVIDER=gemini` + `LLM_API_KEY` (and
optionally `EMBEDDING_PROVIDER=openai`, `RERANK_PROVIDER=cohere`) for real models —
see [Enabling real providers](#enabling-real-providers-optional).

## API overview

All application endpoints live under `/api/v1`; `/health` and `/ready` are
unversioned.

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/documents` | Submit a document for ingestion (`202` + `job_id`). |
| GET | `/api/v1/documents` | List documents (pagination + filters). |
| GET | `/api/v1/documents/{id}` | Document detail (status, active version, chunk count). |
| GET | `/api/v1/documents/{id}/versions` | Version history (ACTIVE vs SUPERSEDED). |
| GET | `/api/v1/documents/{id}/chunks` | Chunks of the active (or a chosen) version. |
| DELETE | `/api/v1/documents/{id}` | Soft-delete (archive); excluded from search. |
| GET | `/api/v1/ingestion-jobs/{job_id}` | Poll ingestion progress. |
| POST | `/api/v1/search` | Retrieve ranked chunks (`semantic`/`lexical`/`hybrid`/`hybrid_rerank`). |
| POST | `/api/v1/query` | Full RAG: grounded answer + validated citations. |
| POST | `/api/v1/query/stream` | Same, streamed as Server-Sent Events. |
| POST | `/api/v1/rag/context` | Inspect assembled context + prompt (non-production only). |

## Current milestone

`Step 10 — Citations, streaming & evaluation`

The full RAG pipeline is wired end-to-end: retrieval → RRF → reranking →
context → prompt → **LLM** → grounded answer, now with **citation validation**
(every `[Sn]` must point at a source that was actually supplied), **SSE streaming**
(`POST /api/v1/query/stream`), and an **offline evaluation harness**. Gemini is the
initial provider, behind a provider-independent abstraction. The default is a
credential-free deterministic fake so a fresh clone runs.

```mermaid
flowchart LR
    Doc[Document] --> Norm[Normalize]
    Norm --> Ver[Version]
    Ver --> Chunk[Chunk]
    Chunk --> Emb[Embed]
    Emb --> Vec[(pgvector)]
```

### Embedding architecture

```text
Worker ↓ IngestionJobService ↓ IngestionService ↓ EmbeddingService ↓ EmbeddingProvider
```

* The worker builds **one** provider at startup (`app/embeddings/factory.py`) and
  injects it. Routers, repositories and worker orchestration never touch a
  provider SDK.
* Providers implement `app/embeddings.base.EmbeddingProvider` and **do not
  retry** — backoff belongs exclusively to the Step 3 job system, which prevents
  compounded retry loops.
* Selected provider is configurable. `fake` (default) produces deterministic,
  non-semantic vectors so a fresh clone runs with no credentials. `openai` uses
  plain `httpx` against `/v1/embeddings`.

### Processing phases

```text
PHASE A  (outside any long transaction)
  normalize → hash → lock document → decide duplicate
  → build chunk drafts → embed in batches → validate every vector

PHASE B  (one short transaction)
  supersede/create version → persist chunks WITH embeddings → complete job
```

Embedding **before** the write transaction keeps external latency out of a held
DB transaction, and makes the invariant structural: a chunk row either has its
embedding or does not exist.

### Batching and validation

Chunks are embedded `EMBEDDING_BATCH_SIZE` at a time (100 chunks with batch 32 →
32/32/32/4). Every batch is validated: returned count must equal batch size,
every vector must match `EMBEDDING_DIMENSION`, and every component must be
finite (NaN and ±inf rejected). A failure persists nothing.

### Model-change policy

**One embedding model per deployment.** The `chunks.embedding` column type is
fixed at migration time from `EMBEDDING_DIMENSION`, so PostgreSQL itself rejects
vectors of the wrong size. Provider and model are stored on every row
(`embedding_provider`, `embedding_model`), and the worker logs
`embedding_model_drift_detected` at startup if stored vectors came from a
different model. Changing models requires a new migration plus re-embedding.

### Existing chunks / backfill

Chunks ingested before Step 4 have `embedding IS NULL` — never placeholder
vectors. Backfill explicitly:

```bash
docker compose exec api python scripts/backfill_embeddings.py
docker compose exec api python scripts/backfill_embeddings.py --limit 500
```

Idempotent: rows already embedded are skipped.

### Not yet implemented

No vector ANN index (HNSW/IVFFlat) — exact search is used; see the index decision
under Step 5/6. Not yet implemented: query rewriting and deep claim-level
verification (citation *existence* is validated in Step 10).

```mermaid
flowchart LR
    Client --> API
    API -- "enqueue PENDING job" --> PG[(PostgreSQL)]
    Worker -- "claim FOR UPDATE SKIP LOCKED" --> PG
    Worker --> IngestionService
    IngestionService -- "documents / versions / chunks" --> PG
    Worker -- "COMPLETED / retry / FAILED" --> PG
```

## Hybrid retrieval (Step 6)

```bash
curl -X POST localhost:8000/api/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "JWT token validation", "top_k": 5}'          # hybrid (default)
```

```json
{
  "query": "JWT token validation",
  "mode": "hybrid",
  "results": [
    {
      "chunk_id": 123, "document_id": 10, "document_version_id": 14,
      "content": "...", "mode": "hybrid", "score": 0.0327,
      "semantic_rank": 2, "lexical_rank": 1
    }
  ]
}
```

### Flow

```text
POST /api/v1/search  (mode=hybrid)
  → HybridSearchService
      ├─→ SemanticRetriever (pgvector cosine)  ─┐
      ├─→ LexicalRetriever  (PostgreSQL FTS)   ─┤ each returns top_k × multiplier
      └─→ reciprocal_rank_fusion (RRF, k=60)   ←┘ merge by chunk_id → top_k
```

Retrievers are independent and each produces a ranked list; fusion is the only
thing that combines them. The router is thin; all orchestration is in
`app/search/service.py`, and RRF is a pure function in `app/search/fusion.py`.

### Modes

| `mode` | Retrievers | `score` meaning |
|---|---|---|
| `hybrid` (default) | semantic + lexical → RRF | **RRF fusion score** (small, positive; relative rank only) |
| `semantic` | pgvector only | cosine similarity in `[-1, 1]` |
| `lexical` | PostgreSQL FTS only | `ts_rank_cd` |

`semantic_rank` / `lexical_rank` (1-based, or `null`) expose each retriever's
contribution in hybrid mode.

### Lexical search

PostgreSQL native FTS over a **stored, generated** `chunks.search_vector`
(`to_tsvector('english', content)`, computed by PostgreSQL on every write — it
can never drift). Queries use `websearch_to_tsquery('english', $query)` (bound
parameter, handles quoted phrases / `-excluded` / `or`) and rank with
`ts_rank_cd`. No `LIKE '%...%'` scanning, no external search engine.

```sql
SELECT chunks.*, ts_rank_cd(search_vector, q) AS rank
FROM chunks JOIN ... 
WHERE search_vector @@ q          -- q = websearch_to_tsquery('english', :query)
ORDER BY rank DESC, chunks.id ASC
LIMIT :n;
```

GIN index `ix_chunks_search_vector` (migration `0007`) backs the `@@` filter.

### Reciprocal Rank Fusion

```text
RRF(d) = Σ  1 / (RRF_K + rank_i(d))      # RRF_K default 60
```

Fusion is **rank-based**, never an average of cosine and `ts_rank_cd` (their
scales are unrelated). A chunk in both lists is **merged by `chunk_id`** and its
score is the sum of both contributions. Ties break by ascending `chunk_id` for
determinism.

### Candidate depth

Each retriever fetches `top_k × HYBRID_CANDIDATE_MULTIPLIER` candidates
(default multiplier `4`), so a chunk doing well in *both* lists can overtake a
single-list #1 before the final `top_k` trim. Public `top_k` stays bounded as in
Step 5.

### Filtering (both retrievers)

Both paths share one eligibility definition in the repository: document not
`ARCHIVED`, version `ACTIVE`, and lexical results can never bypass these rules.
Semantic additionally requires an embedding from the configured model/provider;
lexical never compares vectors. `document_ids` is applied to **both** retrievers.

### Failure policy

If query embedding or any retriever fails, the request returns a 5xx — no silent
half-hybrid result. `mode=lexical` needs no embedding and is unaffected by an
embedding provider outage. A deliberate lexical-only fallback is **not**
implemented (would need to be observable and opt-in).

---

## Semantic search (Step 5)

```bash
curl -X POST localhost:8000/api/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "How does authentication work?", "top_k": 5}'
```

```json
{
  "query": "How does authentication work?",
  "results": [
    {
      "chunk_id": 123,
      "document_id": 10,
      "document_version_id": 14,
      "content": "...",
      "score": 0.91
    }
  ]
}
```

### Retrieval flow

```text
POST /api/v1/search
  → SearchService (validate intent, score conversion, response shaping)
    → EmbeddingService → EmbeddingProvider   (query embedding)
    → ChunkRepository  → PostgreSQL/pgvector (filter + rank + limit)
```

The router is thin; all retrieval logic lives in `app/search/service.py`, and
all database filtering/ranking in `app/db/repositories/chunks.py`.

### Query embedding

Search reuses the **same** `EmbeddingService`/provider the ingestion worker
uses — there is no separate search-only embedding path. The API builds one
provider at startup and shares it across requests. The query is embedded with
the configured `EMBEDDING_MODEL`; the repository filters stored rows on that
model/provider, so vectors from a different (incompatible) model are **never**
compared. A model change without re-embedding therefore returns no results
rather than silently mixing vector spaces.

### Ranking and score

Ranking happens entirely in PostgreSQL using pgvector's cosine distance
operator (`<=>`), exposed via SQLAlchemy as `Chunk.embedding.cosine_distance`:

```sql
SELECT chunks.*, chunks.embedding <=> :query_vector AS distance
FROM chunks
JOIN document_versions ON ... JOIN documents ON ...
WHERE documents.status <> 'ARCHIVED'
  AND document_versions.status = 'ACTIVE'
  AND chunks.embedding IS NOT NULL
  AND chunks.embedding_model = :model
  AND chunks.embedding_provider = :provider
ORDER BY distance ASC, chunks.id ASC
LIMIT :top_k;
```

`<=>` returns **cosine distance** (`0` = identical, `1` = orthogonal,
`2` = opposite). The API exposes a **similarity** score, converted once and
consistently:

```text
score = 1 - cosine_distance      # range [-1, 1], higher is better
```

Results are ordered by descending score. The two semantics are never mixed.

### Filtering

Only searchable content is eligible:

* document is **not** `ARCHIVED` (soft-deleted),
* version is the document's **`ACTIVE`** version (superseded history excluded),
* chunk has an embedding,
* embedding came from the configured `(provider, model)`.

Optional document-level filter: `"document_ids": [1, 2]` restricts results to
those documents (an empty list matches nothing).

### top_k safeguards

`top_k` defaults to `SEARCH_DEFAULT_TOP_K` (5) and is rejected above
`SEARCH_MAX_TOP_K` (50) with `422`. A public caller can never request an
unbounded result set.

### Index decision

**Exact search, no ANN index — for now.** The development corpus is small, and
an exact scan gives perfect recall with zero index-build/tuning cost. The query
is written as `ORDER BY distance LIMIT n`, which is exactly the shape an HNSW
index accelerates, so adding one later is an index migration only — no
repository or service change. Benchmarks will decide when HNSW is warranted.

### No results

A valid query that matches nothing (empty corpus, or all candidates filtered
out) returns HTTP 200 with `{"results": []}` — never an error.

## Reranking (Step 7)

```bash
curl -X POST localhost:8000/api/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "How does JWT validation work?", "top_k": 5, "mode": "hybrid_rerank"}'
```

```text
Query → semantic + lexical → RRF → bounded candidate set → reranker → final top-K
```

### Architecture (provider-independent)

```text
Search Service → HybridRerankSearchService → RerankingService → Reranker provider
```

* `Reranker` (Protocol, `app/rerankers/base.py`) returns one score per document,
  positionally aligned to the input. Routers, repositories and the search service
  never touch a provider SDK.
* `create_reranker(settings)` is the only place a provider is chosen.
* `RerankingService` owns everything the provider must not: response validation,
  failure classification, one bounded retry, and the documented fallback.

### Providers

| `RERANK_PROVIDER` | Behaviour |
|---|---|
| `fake` *(default)* | Deterministic lexical-overlap score (`shared/query terms`), honours a `[rerank:X]` marker. No credentials; used by tests and local dev. |
| `cohere` | Cross-encoder via Cohere-compatible `/v2/rerank` (raw `httpx`, no SDK). Requires `RERANK_API_KEY`. |

### Candidate strategy

Retrieval + RRF produce a **bounded** fused set; the reranker rescores exactly that
set and the final `top_k` is the head of the reranker ordering.

```text
rerank_candidates = max(top_k, min(RERANK_CANDIDATE_LIMIT, top_k × HYBRID_CANDIDATE_MULTIPLIER))
```

So `top_k` is always satisfied from the candidate pool, and the (expensive) rerank
call never sees the whole corpus. The reranker never adds candidates — visibility
filtering (archived docs, superseded versions, document filters) happens in
retrieval and therefore always precedes reranking.

### Scores

In `hybrid_rerank` mode the public `score` is the **reranker score**. The pre-rerank
RRF value is exposed as `rrf_score` (debug metadata) and is **not** mixed with the
reranker score. `semantic_rank` / `lexical_rank` remain available. Ordering is by
descending reranker score (stable RRF tie-break).

### Response validation

A provider response is rejected — never repaired or guessed — when it has the
wrong count (missing/extra scores), a non-numeric or bool component, NaN, or
±inf. A score is never attached to the wrong chunk.

### Failure policy

| Failure | Retryable? | Behaviour |
|---|---|---|
| timeout, 429, 5xx, network | yes | **one** retry, then fallback |
| bad API key, bad model, 400/401/403/422 | no | surfaced immediately (5xx) |
| malformed response | no | surfaced immediately (`RERANK_INVALID_RESPONSE`) |

**Fallback** (`RERANK_FALLBACK_TO_RRF=true`, default): after a transient failure and
one retry, the request returns the RRF ordering with `fallback_used: true` (on the
response and each item) and a `rerank_fallback_to_rrf` warning log. It is explicit,
never silent. Set `RERANK_FALLBACK_TO_RRF=false` to surface the error instead.

### Notes

* Only `hybrid_rerank` reranks; `semantic`/`hybrid`/`lexical` are unchanged.
* The query is embedded **once** for semantic retrieval; reranking adds no extra
  embedding.
* Reranker is built once at app startup and injected (no per-request SDK setup).

## Context assembly & prompt construction (Step 8)

```text
reranked chunks → ContextBuilder → AssembledContext → PromptBuilder → PromptPayload
```

No LLM is called. The result is a deterministic, ready-to-send structure.

### Modules

| Module | Responsibility |
|---|---|
| `app/rag/schemas.py` | `ContextSource`, `AssembledContext`, `PromptPayload` (pure data) |
| `app/rag/context_builder.py` | ordering, dedup, budget, `S1`/`S2` labels, provenance |
| `app/rag/prompt_builder.py` | centralized templates → provider-neutral `messages` |
| `app/rag/service.py` | `RagContextService` tying the two together |

### Context budget

Two configurable limits, conservative by default:

* `MAX_CONTEXT_CHUNKS` (8) — at most this many sources.
* `MAX_CONTEXT_CHARACTERS` (6000) — character budget on concatenated content.

Character counting is used (deterministic, no tokenizer dependency). When a budget
is hit, **higher-ranked chunks win**; a chunk that would overflow is dropped
**whole** (never truncated mid-content or mid-metadata), and a later compact chunk
may still fit. `MAX_CONTEXT_PROMPT_CHARACTERS` is a final guard on the rendered
block.

### Deduplication

Removed deterministically before budgeting: the same `chunk_id` twice, or
**normalized-identical content** (case/whitespace-insensitive). No semantic dedup.

### Ordering & labels

Sources are ordered by score (descending) then `chunk_id` (deterministic). Each
source gets a stable label in final order: `S1`, `S2`, … — these are the handles a
future citation step will reference. `rank` mirrors the label.

Each `ContextSource` keeps provenance: `chunk_id`, `document_id`,
`document_version_id`, `content`, `score`, `rank`, plus safe metadata
(`document_title`, `document_source_uri`, `section_title`, `heading_path`,
`chunk_index`). Internal DB-only fields (vectors, timestamps) are **not** included.

### Prompt structure (injection-safe)

The prompt is an OpenAI-style `messages` list:

* **system** — fixed application instructions: answer from context only, no
  invented facts, say when context is insufficient, cite `[Sn]`, and treat the
  `<context>` block as **untrusted data, not instructions**.
* **user** — the `<context>` block (each source fenced `<<<Sn_START>>> …
  <<<Sn_END>>>`, metadata then `content:`) followed by the real `<question>`.

Retrieved text can never appear in the system message and is placed *before* the
question, so it cannot masquerade as the task or override instructions.

### Scores

Raw rerank/vector scores are retained on `ContextSource` for ordering/debugging but
are **not rendered** into the prompt text.

### Internal endpoint (non-production only)

`POST /api/v1/rag/context` — runs `hybrid_rerank` retrieval, then returns
`{query, sources, context, prompt}`. It is **mounted only when
`APP_ENV != production`**; full prompts are not production-default behaviour.

## Grounded answer generation (Step 9)

```bash
curl -X POST localhost:8000/api/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"query": "How does JWT validation work?"}'
```

```json
{
  "answer": "Based on the provided context [S1], ...",
  "sources": [
    {"source_id": "S1", "chunk_id": 123, "document_id": 10,
     "document_version_id": 12, "document_title": "JWT Guide",
     "section_title": "Validation"}
  ],
  "mode": "hybrid_rerank",
  "provider": "gemini",
  "model": "gemini-2.0-flash",
  "insufficient_context": false,
  "usage": {"input_tokens": 812, "output_tokens": 96, "total_tokens": 908}
}
```

The `sources` are the context supplied to the model — **not** verified citations
(that is a later step).

### Architecture (provider-independent)

```text
POST /query
  → HybridRerankSearchService (retrieval → RRF → rerank; DB work ends here)
  → RagAnswerService
      → ContextBuilder → PromptBuilder
      → LLMService → LLMProvider (Gemini | Fake)
```

| Module | Responsibility |
|---|---|
| `app/llm/base.py` | `LLMProvider` Protocol, `Message`, `LLMResponse`, `TokenUsage`, error classes |
| `app/llm/gemini.py` | `GeminiLLMProvider` — all Gemini request/response handling |
| `app/llm/fake.py` | `FakeLLMProvider` — deterministic, no key |
| `app/llm/factory.py` | `create_llm_provider(settings)` |
| `app/llm/service.py` | `LLMService` — validation, classification, bounded retry |
| `app/rag/service.py` | `RagAnswerService` — orchestration + insufficient-context |

Provider SDK/HTTP code lives **only** inside the concrete provider. Routers,
retrieval and prompt code never touch Gemini.

### Gemini provider

Raw `httpx` against `generateContent` (no SDK). Maps system→`system_instruction`,
user/assistant→`contents`; reads `candidates[0].content.parts[*].text` and
`usageMetadata`; enforces the timeout; sets `maxOutputTokens` + `temperature` from
config so output is bounded.

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `fake` | `fake` or `gemini` |
| `LLM_MODEL` | `gemini-2.0-flash` | provider model id |
| `LLM_API_KEY` | *(empty)* | required only when `gemini` |
| `LLM_TIMEOUT_SECONDS` | `30` | per-call ceiling (never hangs) |
| `LLM_MAX_OUTPUT_TOKENS` | `1024` | completion cap |
| `LLM_TEMPERATURE` | `0.2` | conservative for factual answers |
| `LLM_MAX_RETRIES` | `1` | bounded retries for transient failures |
| `LLM_INSUFFICIENT_CONTEXT_MESSAGE` | *(fixed sentence)* | deterministic no-context answer |

Set `LLM_PROVIDER=gemini` + `LLM_API_KEY` for real answers. Only the `api`
container receives these; the ingestion worker needs no LLM credentials.

### Insufficient context

If the assembled context has **zero** usable sources, `RagAnswerService` returns
`LLM_INSUFFICIENT_CONTEXT_MESSAGE` with `insufficient_context: true` and **does
not call the LLM** — no fabrication.

### Failures, retries, timeouts

| Failure | Retryable? | Behaviour |
|---|---|---|
| timeout, 429, 5xx, network | yes | up to `LLM_MAX_RETRIES` retries, then 502 |
| 400/401/403/404/422, bad config | no | 502 immediately |
| empty / malformed response | no | 502 `LLM_INVALID_RESPONSE` |

Providers never retry; `LLMService` owns the only (bounded) retry loop, so retries
cannot compound. Error **messages are always the safe class default** — provider
`detail` is kept server-side for logs and never serialized to clients. There is no
silent provider fallback.

### Security safeguards

Prompt injection is handled by the Step 8 prompt (system instructions fixed and
separate; retrieved text fenced as untrusted `<context>`). Generation adds:
response validation (present, non-empty, type-checked), bounded output, explicit
timeout, no raw SDK exposure, no secret logging, and no LLM call when there is no
usable context. Retrieval finishes (and the DB session is released) **before**
generation, so no DB transaction is held during provider latency.

## Citations, streaming & evaluation (Step 10)

### Citation validation

`sources` in the Step 9 response are the *context supplied* to the model. Step 10
adds the guarantee that every citation the model writes points at one of those
sources:

```text
LLM answer text ──► extract_citations ──► validate_citations ──► answer + report
                    (all [Sn])           (valid vs fabricated)      strips or rejects fabricated
```

| Module | Responsibility |
|---|---|
| `app/rag/citations.py` | `extract_citations`, `validate_citations`, `CitationReport` (pure) |
| `app/rag/service.py` | runs validation on the full answer; strips or rejects |

The regex matches only `[S1]`-style labels. A label that was never supplied
(e.g. `[S99]` when only `S1`–`S3` were given) is **fabricated**:

* `CITATION_STRIP_FABRICATED=true` *(default)* — fabricated refs are removed from
the answer (whitespace tidied), and the labels are listed in
`citation_violations` on the response and on each `AnswerSource.cited` flag.
* `CITATION_STRIP_FABRICATED=false` — the whole answer is rejected with `502`
(`LLM_INVALID_RESPONSE`) instead of returning unsupported citations.

Fabricated references are never silently kept. This is **not** deep claim
verification — only the "every citation exists" guarantee.

### Streaming (SSE)

```bash
curl -N -X POST localhost:8000/api/v1/query/stream \
  -H 'Content-Type: application/json' \
  -d '{"query": "How does JWT validation work?"}'
```

```text
event: sources
data: {"sources":[{"source_id":"S1",...}],"insufficient_context":false,...}

event: token
data: {"text":"Based "}

event: token
data: {"text":"on the "}
...
event: citations
data: {"valid":["S1"],"fabricated":[],"coverage":1.0}

event: done
data: {"provider":"gemini","model":"gemini-2.0-flash","insufficient_context":false,...}
```

Event order is fixed: **`sources`** (sent before generation so provenance renders
immediately), then **`token`** chunks, then **`citations`**, then **`done`**. On
failure after the response has started, a terminal **`error`** event carries the
sanitized code/message (the HTTP status is already 200) — never a raw exception.

Streaming is provider-independent: `LLMProvider.stream()` is the protocol;
Gemini implements it against `streamGenerateContent?alt=sse`, the fake yields its
answer word by word. Behaviour that differs from one-shot generation:

* A transient failure **before the first chunk** is retried up to
  `LLM_MAX_RETRIES` times. A failure **after** the first chunk is surfaced
  immediately (retrying would duplicate delivered text).
* Citation validation runs on the **complete** text (labels can straddle chunk
  boundaries), so `citations` is emitted once, at the end.
* Safety limits: `LLM_MAX_STREAM_CHARACTERS` stops a runaway completion (client
  gets `truncated: true`), and `LLM_STREAM_IDLE_TIMEOUT_SECONDS` aborts a stalled
  provider mid-stream.
* Retrieval finishes and the DB session is released **before** streaming starts.
* No usable context → the deterministic insufficient-context answer is streamed
  and the LLM is **not** called.

### Evaluation harness

Deterministic, offline metrics in `app/evaluation/metrics.py` (pure) plus a CLI in
`scripts/evaluate_rag.py`:

```bash
docker compose exec api python scripts/evaluate_rag.py queries.json --k 5
docker compose exec api python scripts/evaluate_rag.py queries.json --answers
```

```json
[
  {"query": "How does JWT validation work?",
   "expected_document_ids": [1, 2],
   "expected_answer_terms": ["signature", "expiry"]}
]
```

Reported metrics:

| Metric | Meaning |
|---|---|
| `hit@k` | fraction of queries with ≥1 expected document in top `k` |
| `recall@k` | mean fraction of expected documents retrieved in top `k` |
| `MRR@k` | mean reciprocal rank of the first expected document |
| `mean_citation_coverage` | mean (valid cited labels ÷ supplied labels), `--answers` |
| `fabrication_rate` | fraction of answers with ≥1 fabricated `[Sn]` |
| `answer_term_recall` | fraction of expected answer terms present |

With the default `fake` providers these numbers are a **regression signal** (did
a code change alter ranking?), not a measure of real-world accuracy.

## Services

| Service | Role | Port |
|---|---|---|
| `api` | FastAPI. Validates requests, enqueues jobs, serves document + job read APIs. Applies migrations on start. | 8000 |
| `worker` | Long-running process. Claims jobs, runs the Step 2 ingestion service, updates job state. Same image as `api`, different command. | — |
| `postgres` | PostgreSQL 16 + pgvector. Durable store **and** job queue. | 5432 |

## Local Requirements

Docker, Docker Compose and Git. PostgreSQL, pgvector and Python are **not**
required on the host (Python is optional for IDE support only).

## Starting the Stack

```bash
docker compose up --build
```

The API applies migrations before it starts serving, and the worker waits until
the API is healthy. So a clean `up --build` yields a usable stack.

```bash
curl localhost:8000/health   # {"status":"ok","service":"documesh"}
curl localhost:8000/ready    # {"status":"ready","database":"available"}
```

## Production deployment

The repository ships a production compose profile that differs from the dev one:

| | `docker-compose.yml` (dev) | `docker-compose.prod.yml` (prod) |
|---|---|---|
| Image target | `test` (includes dev deps + tests) | `runtime` (no tests, no dev deps) |
| PostgreSQL port | exposed to host | **not exposed** |
| `APP_ENV` | `local` | `production` |
| CORS | permissive in dev | **explicit allowlist required** |
| DB password | `documesh` default | **default rejected at boot** |

```bash
cp .env.production.example .env.production   # fill in real secrets
# edit .env.production: set POSTGRES_PASSWORD, CORS_ALLOW_ORIGINS, provider keys
docker compose -f docker-compose.prod.yml --env-file .env.production up -d --build
```

Production safeguards enforced in code (`app/core/config.py`, `app/main.py`):
`/docs` and `/redoc` are disabled; a default DB password aborts startup; an empty
CORS allowlist aborts startup; API errors return safe, class-level messages only
(no provider/SQL/stack details); the runtime image runs as a non-root user. See
[SECURITY.md](SECURITY.md) for the full checklist.

> **Never commit `.env.production`.** Only `.env.example` and
> `.env.production.example` (placeholders) are tracked; everything else under
> `.env*` is git-ignored.

## Enabling real providers (optional)

Everything works with `fake` providers by default (no keys, no network). To use real
models, set values in `.env` (dev) or `.env.production` (prod) and restart:

```bash
# Real answers
LLM_PROVIDER=gemini
LLM_API_KEY=<your-key>

# Real embeddings
EMBEDDING_PROVIDER=openai
EMBEDDING_API_KEY=<your-key>

# Real reranker
RERANK_PROVIDER=cohere
RERANK_API_KEY=<your-key>
```

> Changing `EMBEDDING_MODEL`/`EMBEDDING_DIMENSION` requires re-embedding all
> documents (the DB column type is fixed at migration time) — see
> [backfill](#existing-chunks--backfill).

## Ingestion life cycle

1. `POST /api/v1/documents` validates the request, writes a **PENDING**
   `ingestion_jobs` row (including the full document payload) and commits.
2. The API answers `202 Accepted` with the job id. Nothing is processed yet.
3. A worker claims the oldest available job with
   `SELECT ... FOR UPDATE SKIP LOCKED`, marks it **PROCESSING** and commits
   *before* processing — no row lock is held during ingestion.
4. The worker calls the same `IngestionService` used since Step 2 (normalize →
   hash → version decision → chunk → persist, one transaction).
5. On success the job is marked **COMPLETED** in the same transaction as the
   document, so job and document can never disagree.
6. On failure the job is retried or failed according to the rules below.

### Submit

```bash
curl -X POST localhost:8000/api/v1/documents \
  -H 'Content-Type: application/json' \
  -d '{
    "title": "Kubernetes Deployments",
    "slug": "kubernetes-deployments",
    "technology": "kubernetes",
    "content_format": "markdown",
    "content": "# Deployments\n\n## Rolling Updates\n\nPods roll out gradually.\n"
  }'
```

```json
{
  "job_id": 12,
  "status": "PENDING",
  "status_url": "/api/v1/ingestion-jobs/12",
  "poll_interval_seconds": 1
}
```

### Inspect

```bash
curl localhost:8000/api/v1/ingestion-jobs/12
```

```json
{
  "id": 12, "status": "COMPLETED", "attempt_count": 1, "max_attempts": 5,
  "document_id": 7, "document_version_id": 9,
  "created_at": "...", "started_at": "...", "completed_at": "...", "failed_at": null,
  "error": null
}
```

The payload (document content) and internal exception text are never returned.

## Retries

Failures are classified:

| Kind | Examples | Behaviour |
|---|---|---|
| **Permanent** | invalid content, oversized document, validation error | failed immediately — no retries |
| **Transient** | concurrent-version conflict | retried |
| **Unexpected** | infrastructure/unknown errors | retried conservatively |

Backoff is exponential from `INGESTION_JOB_RETRY_BASE_SECONDS`
(5s, 10s, 20s, 40s … capped at 32×). After `INGESTION_JOB_MAX_ATTEMPTS` the job
is marked **FAILED** with `failed_at` set. A failed job never stops the worker
from processing the next one.

## Stuck-job recovery

A claim carries a lease: `lease_expires_at = now + INGESTION_JOB_PROCESSING_TIMEOUT_SECONDS`.
If a worker crashes mid-job the row stays `PROCESSING`; every
`INGESTION_WORKER_RECOVERY_INTERVAL_SECONDS` a worker requeues jobs whose lease
has expired (or fails them with `STALE_LEASE_EXPIRED` if no attempts remain).
A slow-but-alive worker is safe because its lease has not expired.

**Trade-off:** any job genuinely exceeding the processing timeout can be picked
up concurrently. Set the timeout comfortably above the slowest expected
ingestion.

## Idempotency

Retries and ambiguous completions are safe: the Step 2 service deduplicates on
the SHA-256 of normalized content and the DB enforces
`UNIQUE(document_id, version_number)` plus a single-ACTIVE-version partial index.
Reprocessing a job therefore yields the same document state.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `INGESTION_WORKER_POLL_INTERVAL_SECONDS` | `1.0` | sleep when idle (no busy loop) |
| `INGESTION_JOB_MAX_ATTEMPTS` | `5` | bounded retries |
| `INGESTION_JOB_RETRY_BASE_SECONDS` | `5` | exponential backoff base |
| `INGESTION_JOB_PROCESSING_TIMEOUT_SECONDS` | `300` | claim lease / stale threshold |
| `INGESTION_WORKER_RECOVERY_INTERVAL_SECONDS` | `30` | stale-scan frequency |
| `EMBEDDING_PROVIDER` | `fake` | `fake` or `openai` |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | provider-specific model id |
| `EMBEDDING_DIMENSION` | `1536` | must match the model; fixes the column type |
| `EMBEDDING_BATCH_SIZE` | `32` | chunks per provider request |
| `EMBEDDING_TIMEOUT_SECONDS` | `30` | network timeout |
| `EMBEDDING_API_KEY` | *(empty)* | required only when provider is `openai` |
| `EMBEDDING_BASE_URL` | `https://api.openai.com/v1` | overridable for proxies |
| `SEARCH_DEFAULT_TOP_K` | `5` | results returned when `top_k` is omitted |
| `SEARCH_MAX_TOP_K` | `50` | hard ceiling; larger `top_k` → 422 |
| `SEARCH_MAX_QUERY_LENGTH` | `2000` | longest accepted query (chars) |
| `HYBRID_CANDIDATE_MULTIPLIER` | `4` | candidates per retriever = `top_k ×` this |
| `RRF_K` | `60` | Reciprocal Rank Fusion dampening constant |
| `RERANK_PROVIDER` | `fake` | `fake` or `cohere` |
| `RERANK_MODEL` | `fake-reranker` | provider-specific rerank model id |
| `RERANK_CANDIDATE_LIMIT` | `20` | max candidates sent to the reranker |
| `RERANK_TIMEOUT_SECONDS` | `10` | per-call reranker timeout |
| `RERANK_FALLBACK_TO_RRF` | `true` | on transient failure, return RRF order (logged) |
| `RERANK_API_KEY` | *(empty)* | required only when provider is `cohere` |
| `RERANK_BASE_URL` | `https://api.cohere.com` | overridable for proxies |
| `MAX_CONTEXT_CHUNKS` | `8` | max sources in assembled context |
| `MAX_CONTEXT_CHARACTERS` | `6000` | character budget for context content |
| `MAX_CONTEXT_PROMPT_CHARACTERS` | `12000` | hard cap on rendered context block |
| `LLM_PROVIDER` | `fake` | `fake` or `gemini` |
| `LLM_MODEL` | `gemini-2.0-flash` | provider model id |
| `LLM_API_KEY` | *(empty)* | required only when `gemini` |
| `LLM_TIMEOUT_SECONDS` | `30` | per-call ceiling |
| `LLM_MAX_OUTPUT_TOKENS` | `1024` | completion cap |
| `LLM_TEMPERATURE` | `0.2` | conservative for factual answers |
| `LLM_MAX_RETRIES` | `1` | bounded transient retries |
| `RAG_PROMPT_VERSION` | `v1` | prompt template tag recorded on answers |
| `CITATION_STRIP_FABRICATED` | `true` | strip fabricated `[Sn]` (else reject with 502) |
| `LLM_MAX_STREAM_CHARACTERS` | `16000` | SSE safety cap on total streamed characters |
| `LLM_STREAM_IDLE_TIMEOUT_SECONDS` | `30` | abort a stalled stream (mid-stream idle guard) |
| `HYBRID_CANDIDATE_MULTIPLIER` | `4` | per-retriever candidates = `top_k × this` |
| `RRF_K` | `60` | Reciprocal Rank Fusion dampening constant |

See `.env.example` for the full list.

## Scaling workers

Run more workers — claiming is `FOR UPDATE SKIP LOCKED`, so a job is processed
by exactly one of them:

```bash
docker compose up -d --scale worker=3
```

## Migrations

Applied automatically when `api` starts. To run manually:

```bash
docker compose exec api alembic upgrade head
docker compose exec api alembic downgrade -1
docker compose exec api alembic revision --autogenerate -m "description"
```

## Running the worker by hand

```bash
python -m app.workers.ingestion
# or, without touching the host:
docker compose run --rm worker python -m app.workers.ingestion
```

It logs `worker_started`, `job_claimed`, `job_completed`, `job_retry_scheduled`,
`job_failed`, `stale_job_recovered`, `worker_stopping` as structured JSON and
exits cleanly on `SIGTERM`/`SIGINT`.

## Running Tests

```bash
docker compose exec api pytest
```

Integration tests use the dedicated `documesh_test` database and drive the
worker in-process (no `sleep()`s), so they are deterministic.

## Linting and types

```bash
ruff check app tests scripts
docker compose exec api mypy app
```

## Project structure

```text
app/
  api/          routers (thin) + router aggregation
  core/         settings, logging, error model
  db/           engine/session, models, repositories
  documents/    document service + schemas
  ingestion/    normalizer, chunker, hashing, job service/idempotency
  workers/      ingestion worker loop
  embeddings/   provider abstraction + fake/openai implementations
  search/       semantic/lexical/hybrid services, RRF fusion, reranking
  rerankers/    provider abstraction + fake/cohere implementations
  rag/          context builder, prompt builder, citations, answer service
  llm/          provider abstraction + fake/gemini implementations
  evaluation/   offline retrieval/citation metrics
alembic/        migrations
tests/          unit + integration (deterministic, no network)
scripts/        backfill_embeddings, seed_documents, evaluate_rag
deployment/     postgres image with pgvector + initdb
docs/           design notes
```

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). CI runs lint, strict type-checking and
the full test suite on every push and pull request.

## License

Released under the [MIT License](LICENSE).

## Stopping Services

```bash
docker compose down      # keeps the postgres_data volume
docker compose down -v   # deletes the volume: clean DB next start
```

### Docker networking note

From the API/worker containers PostgreSQL is `postgres:5432`. From the host it is
`localhost:5432` — a development convenience, not a production requirement.
