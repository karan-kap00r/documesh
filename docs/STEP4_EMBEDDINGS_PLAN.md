# Step 4 — Embeddings & pgvector: Implementation Plan & Handoff

> **Audience:** the next engineer/model picking this up. Read §0 and §1 first.
> This file is the contract for Step 4. If code and this document disagree,
> treat the document as the intent and fix the code — or update this document
> deliberately with a stated reason.

---

## 0. Current state (verified before writing this plan)

Stack is running: `api`, `worker`, `postgres` — all healthy.

```
alembic/versions/
  20261128_0001_enable_pgvector.py      # CREATE EXTENSION vector
  20261129_0002_document_domain.py      # documents, document_versions, chunks, ingestion_jobs
  20261130_0003_documents_updated_at.py # updated_at trigger
  20261202_0004_job_queue.py            # job payload/retry/lease
  20261202_0005_job_idempotency.py      # idempotency_key unique
```

Key existing files and their responsibilities:

| File | Responsibility |
|---|---|
| `app/ingestion/service.py` | **The** ingestion transaction owner. normalize → hash → version → chunk → persist. Has an `on_result` hook that runs inside the same transaction. |
| `app/ingestion/jobs/service.py` | `enqueue()` (API side) and `process_claimed()` (worker side) + error classification/backoff. |
| `app/workers/ingestion.py` | Claim loop (`FOR UPDATE SKIP LOCKED`), stale recovery, signals. |
| `app/db/repositories/chunks.py` | `create_many`, `list_for_version`, `count_for_version`. |
| `app/ingestion/chunker.py` | Produces `ChunkDraft` objects (content + offsets + heading path). |
| `app/core/config.py` | All settings, with a `model_validator` that fails fast. |
| `app/core/exceptions.py` | `DocuMeshError` hierarchy + FastAPI handlers. |

Tests: **140 passing**. `pytest`, `ruff`, `mypy --strict` all green.

---

## 1. The single most important design decision

**Embeddings are produced *before* the ingestion transaction opens.**

The naive approach — embed inside `_ingest_inner` — would hold the document
row lock and a DB transaction open across an external HTTP call. That violates
both the Step 4 spec and Step 2's concurrency design (the document row is
locked with `FOR UPDATE` while versions are decided).

So the flow splits into **three phases**:

```
PHASE A  (no DB transaction held across network)
    normalize → hash → resolve/lock document → decide duplicate?
    → build chunk drafts
    → call embedding provider in batches
    → validate every vector

PHASE B  (one short transaction)
    create/supersede version → persist chunks WITH embeddings
    → stamp job completed

PHASE C  (on any failure in A or B)
    rollback; job retry/failure handled by existing Step 3 code
```

`IngestionService.ingest()` gains an optional `embedder: EmbeddingService`.
When provided, it runs Phase A then Phase B. When `None`, behaviour is exactly
Step 2/3 (used by `scripts/seed_documents.py` and existing tests).

> **Why not a separate "attach embeddings later" pass?**
> A job must never be `COMPLETED` with chunks missing embeddings. Two-phase
> commit across two transactions invites exactly that state. Keeping chunk
> creation and embedding in the same Phase B transaction makes the invariant
> structural: *a chunk row either has its embedding or does not exist.*

---

## 2. Provider abstraction

```
app/embeddings/
  __init__.py
  base.py          # EmbeddingProvider protocol, EmbeddingResult, errors
  fake.py          # DeterministicFakeProvider (tests + local dev)
  openai.py        # OpenAIEmbeddingProvider (httpx, no SDK dependency)
  factory.py       # create_embedding_provider(settings)
  service.py       # EmbeddingService: batching, validation, retries-free
  validator.py     # Vector validation helpers (kept separate & testable)
```

### `base.py`

```python
class EmbeddingProvider(Protocol):
    name: str          # e.g. "openai"
    model: str         # e.g. "text-embedding-3-small"
    dimension: int

    async def embed(self, texts: list[str]) -> list[list[float]]: ...
```

Errors (all subclass `EmbeddingError(DocuMeshError)`):

| Exception | `FailureKind` | Meaning |
|---|---|---|
| `EmbeddingTransientError` | TRANSIENT | timeout, 429, 5xx, connection reset |
| `EmbeddingPermanentError` | PERMANENT | 401/403, unknown model, bad request |
| `EmbeddingResponseError` | UNEXPECTED | count/dimension/NaN mismatch |

**Retry ownership:** the provider makes **no retries**. The worker's existing
job retry owns backoff. This avoids the 5×5 retry explosion the spec warns about.

### `openai.py` — why raw `httpx`, not the SDK

- `httpx` is already a dependency (dev + test).
- Avoids pinning an SDK that churns.
- Gives explicit timeout control, which the spec requires.
- One `POST /v1/embeddings`, standard JSON.

Add `httpx` to **runtime** dependencies in `pyproject.toml` (currently it is
dev-only) — the worker needs it.

---

## 3. Storage

### Schema (migration `0006_chunk_embeddings`)

Add to `chunks`:

```sql
embedding            vector(1536)  NULL   -- dimension from EMBEDDING_DIMENSION
embedding_provider   varchar(64)   NULL
embedding_model      varchar(128)  NULL
embedded_at          timestamptz   NULL
content_hash         varchar(64)   NULL   -- hash of chunk.content, see §5
```

Plus a **partial index** for the backfill query (chunks needing embedding):

```sql
CREATE INDEX ix_chunks_missing_embedding ON chunks (id)
  WHERE embedding IS NULL;
```

**No ANN index.** Deliberate: retrieval is not designed yet. Add HNSW/IVFFlat
in the retrieval step after measuring. Record this in the migration docstring.

**Nullable** because pre-existing chunks (Step 2/3) have no embeddings. The
spec explicitly allows this and forbids placeholder vectors.

### Why `vector(N)` in the migration needs care

The dimension must match `EMBEDDING_DIMENSION` at *migration time*. Alembic
reads it from settings:

```python
from app.core.config import get_settings
dim = get_settings().EMBEDDING_DIMENSION
op.execute(f"ALTER TABLE chunks ADD COLUMN embedding vector({dim})")
```

Dimension is validated `> 0` at settings load. Changing it afterwards requires
a new migration doing `ALTER COLUMN ... TYPE vector(new_dim) USING NULL` —
which is exactly why every chunk also stores `embedding_model` (see §6).

---

## 4. Batching & ordering

```
chunks    = [c0, c1, ..., cN]         (ordered by chunk_index)
texts     = [c.content for c in chunks]
batches   = [texts[i:i+B] for i in range(0, len(texts), B)]
```

For each batch:
1. call `provider.embed(batch)`
2. **validate**: `len(returned) == len(batch)`
3. **validate each**: `len(vec) == provider.dimension`, all finite floats
4. append to a flat `vectors` list **in order**

After all batches: `assert len(vectors) == len(chunks)` —
then `zip(chunks, vectors, strict=True)` assigns by position.

> Never use a dict keyed by content. Duplicate chunk text would collide, and
> ordering must be positional. `strict=True` makes a length mismatch loud.

Partial final batch (e.g. 100 chunks, B=32 → 32,32,32,4) falls out naturally.

---

## 5. Idempotency & reuse

`content_hash` on the chunk = `sha256(chunk.content)`.

When re-ingesting the **same document version** content, Step 2 already returns
`duplicate=True` and creates nothing — so no embedding call happens at all.
That is the primary idempotency path and it needs no extra work.

For **new versions**, chunks are always new rows with fresh ids; reusing a
previous version's vectors is *not* attempted. Rationale:

- content differs between versions by definition (hash check upstream),
- chunk boundaries shift, so positional reuse would be wrong,
- the added complexity buys nothing measurable at this scale.

**Decision recorded:** no cross-version or cross-document embedding cache in
Step 4. Revisit with retrieval metrics later.

Reuse *is* implemented for the **backfill path** (§7): a chunk whose content
hash matches and whose existing embedding is from the same model is skipped.

---

## 6. Model-change safety

Invariant, enforced in application code and documented:

> **One embedding model per deployment.** All rows in `chunks.embedding` must
> share the same `(embedding_provider, embedding_model, dimension)` vector space.

Enforcement:

1. `EMBEDDING_DIMENSION` sets the column type; a provider returning a different
   dimension fails validation and the job fails. Mixed dimensions are
   *impossible* — PostgreSQL rejects them.
2. Every embedding row records `embedding_provider` + `embedding_model`.
3. On startup the **worker** logs a warning if existing embeddings were written
   by a different model than currently configured (a cheap `SELECT DISTINCT`
   over a small column). This surfaces drift early.

Changing models requires: new migration (alter dimension) + re-embedding all
chunks. That is a documented operational procedure, not silent behaviour.

---

## 7. Existing chunks / backfill

`scripts/backfill_embeddings.py` — small, explicit, **not** part of the job
system:

```
SELECT id, content FROM chunks
WHERE embedding IS NULL
ORDER BY id
LIMIT batch
```

embeds → writes `embedding`, `embedding_provider`, `embedding_model`,
`content_hash`, `embedded_at`. Idempotent: re-running skips rows already
embedded with the current model. Documented in README; not run automatically.

---

## 8. Settings

| Variable | Default | Notes |
|---|---|---|
| `EMBEDDING_PROVIDER` | `fake` | `fake` \| `openai` |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | provider-specific |
| `EMBEDDING_DIMENSION` | `1536` | **must match model** |
| `EMBEDDING_BATCH_SIZE` | `32` | `>= 1` |
| `EMBEDDING_TIMEOUT_SECONDS` | `30` | network timeout |
| `EMBEDDING_API_KEY` | `""` | required when provider is `openai` |
| `EMBEDDING_BASE_URL` | `https://api.openai.com/v1` | overridable for proxies |

Validation in `model_validator`:
- `EMBEDDING_DIMENSION > 0`
- `EMBEDDING_BATCH_SIZE >= 1`
- `EMBEDDING_TIMEOUT_SECONDS > 0`
- **`EMBEDDING_PROVIDER == "openai"` and no API key → raise at startup**

`fake` is the default so a fresh clone runs end-to-end with no credentials.

---

## 9. Wiring

`app/embeddings/factory.py`:

```python
def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    match settings.EMBEDDING_PROVIDER:
        case "fake":   return DeterministicFakeProvider(...)
        case "openai": return OpenAIEmbeddingProvider(...)
        case other:    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {other!r}")
```

The **worker** builds it once at startup and passes an `EmbeddingService` into
`process_claimed`. The **API** never builds a provider (it does not embed).

`IngestionJobService` gains an optional `embedder: EmbeddingService | None`.

---

## 10. Failure classification additions

In `app/ingestion/jobs/service.py`, extend `PERMANENT_ERRORS` / `TRANSIENT_ERRORS`:

```python
PERMANENT_ERRORS += (EmbeddingPermanentError,)
TRANSIENT_ERRORS += (EmbeddingTransientError,)
# EmbeddingResponseError falls through → UNEXPECTED → retried conservatively,
# then FAILED. A provider returning wrong-sized vectors may be transient.
```

---

## 11. Tests to add

`tests/unit/test_embedding_validation.py` — pure functions:
- correct count/dimension passes
- too few / too many vectors → `EmbeddingResponseError`
- wrong dimension → `EmbeddingResponseError`
- `NaN`, `inf`, non-numeric → `EmbeddingResponseError`
- empty list input → empty output, no provider call

`tests/unit/test_embedding_service.py` — with `FakeEmbeddingProvider`:
- single chunk, multiple chunks
- batching boundaries: 32, 33, 100 chunks with batch_size 32
- ordering preserved (fake returns content-derived vectors)
- partial final batch
- provider raising transient → propagates `EmbeddingTransientError`
- provider raising permanent → propagates `EmbeddingPermanentError`

`tests/integration/test_embeddings_persistence.py`:
- ingest via `IngestionService(embedder=...)` → chunks have embeddings
- `embedding_provider` / `embedding_model` populated
- vector dimension in DB equals configured
- duplicate ingest → no new chunks, no provider call (use a counting fake)
- pre-existing chunk with `embedding IS NULL` survives (existing-data test)

`tests/integration/test_worker_embeddings.py`:
- full job flow → COMPLETED, all chunks embedded
- transient provider failure → job → PENDING with attempt_count+1
- permanent provider failure → job → FAILED immediately
- malformed vector provider → job → FAILED, **zero** rows with bad vectors
- retry the same job id → no duplicate chunks

---

## 12. Execution order (do not reorder)

1. `pyproject.toml`: move `httpx` to runtime deps.
2. `app/core/config.py`: add embedding settings + validation.
3. `app/embeddings/` package (base, validator, fake, openai, factory, service).
4. `app/db/models/document.py`: add chunk columns.
5. `alembic/versions/20261202_0006_chunk_embeddings.py`.
6. `app/ingestion/service.py`: split into Phase A / Phase B, add `embedder`.
7. `app/ingestion/jobs/service.py`: accept + pass `embedder`; extend error sets.
8. `app/workers/ingestion.py`: build provider at startup, pass down.
9. `.env.example`, `docker-compose.yml` worker env.
10. `scripts/backfill_embeddings.py`.
11. Tests.
12. Documentation (README §Step 4).

---

## 13. Known traps (learned the hard way in Steps 2–3)

- **The image bakes source.** Every code change needs
  `docker compose up -d --build` before tests reflect it. On macOS bind mounts
  under `~/Documents` are blocked, so do not "fix" this with a volume mount.
- **`asyncio.run()` inside pytest-asyncio loops fails.** Run Alembic from
  `asyncio.to_thread` in tests (already done in `tests/conftest.py`).
- **`_link_result` needs the ingestion session, not the job session**, and must
  `flush()` before referencing `documents.id` (FK ordering).
- **Pylance errors on the host are noise** — dependencies live in the container.
- **`expire_on_commit=False`** — read ORM attributes before a rollback, or they
  raise `PendingRollbackError`.

---

## 14. Definition of done

- `docker compose up --build` → api, worker, postgres healthy.
- POST a document → job `COMPLETED`; every chunk of the active version has a
  non-null `embedding`, `embedding_provider`, `embedding_model`.
- Provider failure → retry per Step 3; exhaust → `FAILED`.
- Wrong-dimension provider → job fails, no corrupt rows.
- Re-submitting the same document → no new chunks, no new embeddings.
- `pytest` green, `ruff` clean, `mypy app` clean (strict).
- Tests never touch a real network.
