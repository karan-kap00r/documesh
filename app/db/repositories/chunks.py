"""Chunk repository. Never commits; participates in caller's transaction."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import Select, cast, func, literal, select
from sqlalchemy.dialects.postgresql import REGCONFIG
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.document import Chunk, Document, DocumentVersion
from app.documents.enums import DocumentStatus, VersionStatus

#: Localised text-search config used by BOTH the stored tsvector (migration
#: 0007) and every query tsquery. A code constant — never user-influenced.
_TS_CONFIG = "english"


@dataclass(frozen=True, slots=True)
class ChunkMatch:
    """A ranked hit from ONE retriever.

    ``score`` is the retriever's *raw* relevance value where **higher is better**:

    * semantic retriever  → ``-cosine_distance`` (so ``-0.0`` is best),
    * lexical retriever   → ``ts_rank_cd``.

    The two scales are unrelated and are NEVER compared directly. Fusion (Step 6)
    uses only the candidate *order*, so the repository can expose a uniform
    "higher-is-better" number without imposing a shared meaning.
    """

    chunk: Chunk
    document_id: int
    score: float
    #: Provenance carried through retrieval for context assembly (Step 8).
    document_title: str | None = None
    document_source_uri: str | None = None


class ChunkRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_many(self, chunks: list[Chunk]) -> list[Chunk]:
        self.session.add_all(chunks)
        await self.session.flush()
        return chunks

    async def list_for_version(
        self,
        version_id: int,
        *,
        limit: int,
        offset: int,
    ) -> tuple[list[Chunk], int]:
        base = select(Chunk).where(Chunk.document_version_id == version_id)
        total = (
            await self.session.execute(
                select(func.count()).select_from(Chunk).where(
                    Chunk.document_version_id == version_id
                )
            )
        ).scalar_one()
        rows = await self.session.execute(
            base.order_by(Chunk.chunk_index).limit(limit).offset(offset)
        )
        return list(rows.scalars().all()), total

    async def count_for_version(self, version_id: int) -> int:
        stmt = (
            select(func.count())
            .select_from(Chunk)
            .where(Chunk.document_version_id == version_id)
        )
        return (await self.session.execute(stmt)).scalar_one()

    # ------------------------------------------------------------------ search
    @staticmethod
    def _eligible_chunks_stmt() -> Select[Chunk, int, str, str | None]:
        """Base statement: chunks joined to their document, filtered for visibility.

        Exactly one definition of "searchable", shared by BOTH retrieval paths
        so lexical results can never bypass the domain rules semantic search
        enforces:

        * document is not ARCHIVED (soft-delete preserves rows but hides them),
        * version is the document's ACTIVE version (superseded history excluded).

        Path-specific predicates (embedding presence + model for semantic;
        ``@@`` match for lexical) and ``document_ids`` are added by callers.
        """
        return (
            select(Chunk, Document.id, Document.title, Document.source_uri)
            .join(DocumentVersion, Chunk.document_version_id == DocumentVersion.id)
            .join(Document, DocumentVersion.document_id == Document.id)
            .where(
                Document.status != DocumentStatus.ARCHIVED,
                DocumentVersion.status == VersionStatus.ACTIVE,
            )
        )

    async def search_by_embedding(
        self,
        query_vector: list[float],
        *,
        limit: int,
        embedding_model: str,
        embedding_provider: str,
        document_ids: list[int] | None = None,
    ) -> list[ChunkMatch]:
        """Return the ``limit`` nearest chunks to ``query_vector``.

        Ranking happens **inside PostgreSQL** using pgvector's cosine distance
        operator (``Chunk.embedding.cosine_distance`` → ``<=>``). Python never
        sees or scores the corpus: only the ``limit`` winners cross the wire.

        Eligibility = the shared visibility rules plus:

        * chunk has an embedding,
        * the embedding came from the **configured** model/provider, so vectors
          from a different (incompatible) vector space can never be compared.

        ``ORDER BY distance LIMIT n`` is exactly the query shape an HNSW index
        accelerates, so swapping the exact scan for an approximate index later
        needs no change here — only an index migration.
        """
        distance = Chunk.embedding.cosine_distance(query_vector).label("distance")

        stmt = self._eligible_chunks_stmt().add_columns(distance).where(
            Chunk.embedding.is_not(None),
            Chunk.embedding_model == embedding_model,
            Chunk.embedding_provider == embedding_provider,
        )
        if document_ids is not None:
            # An explicit empty list means "no documents are eligible" → no rows
            # (``IN ()`` is always false). ``None`` means "no document filter".
            stmt = stmt.where(Document.id.in_(document_ids))

        stmt = stmt.order_by(distance.asc(), Chunk.id.asc()).limit(limit)

        rows = (await self.session.execute(stmt)).all()
        return [
            # Negate distance so "higher is better" holds for every retriever.
            ChunkMatch(
                chunk=chunk,
                document_id=doc_id,
                score=-float(dist),
                document_title=title,
                document_source_uri=source_uri,
            )
            for chunk, doc_id, title, source_uri, dist in rows
        ]

    async def search_lexical(
        self,
        query: str,
        *,
        limit: int,
        document_ids: list[int] | None = None,
    ) -> list[ChunkMatch]:
        """Return the ``limit`` best full-text matches for ``query``.

        Uses PostgreSQL native FTS against the stored ``chunks.search_vector``:

        * ``websearch_to_tsquery('english', :query)`` builds the tsquery from
          free-form user text (handles quoted phrases, ``-excluded``, ``or``)
          with the query sent as a bound parameter — no injection surface and
          no ``LIKE '%...%'`` scanning.
        * ``ts_rank_cd`` provides the relevance score used for ordering.

        Only ``@@``-matching rows are returned; a stop-word-only query (e.g.
        "the") yields no lexemes and therefore no candidates.

        The shared ``ChunkMatch`` dataclass is reused: ``distance`` carries the
        *negated* rank, because retrieval consumers only care about ordering and
        this keeps both retrievers shaped identically. Lexical ranking is never
        mixed with cosine on the same scale (fusion is rank-based, Step 6).
        """
        tsquery = func.websearch_to_tsquery(
            cast(literal(_TS_CONFIG), REGCONFIG), query
        )
        rank = func.ts_rank_cd(Chunk.search_vector, tsquery)
        match = Chunk.search_vector.op("@@")(tsquery)

        stmt = self._eligible_chunks_stmt().add_columns(rank.label("rank")).where(match)
        if document_ids is not None:
            stmt = stmt.where(Document.id.in_(document_ids))

        # Higher ts_rank_cd is better → order DESC; id breaks ties deterministically.
        stmt = stmt.order_by(rank.desc(), Chunk.id.asc()).limit(limit)

        rows = (await self.session.execute(stmt)).all()
        return [
            ChunkMatch(
                chunk=chunk,
                document_id=doc_id,
                score=float(rank_value),
                document_title=title,
                document_source_uri=source_uri,
            )
            for chunk, doc_id, title, source_uri, rank_value in rows
        ]
