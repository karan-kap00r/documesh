"""Context builder (Step 8): reranked chunks → bounded, deduplicated context.

Responsibilities (and nothing else):

* **Order** by relevance (the incoming results are already best-first; the builder
  re-sorts defensively by score then chunk id so the result is deterministic).
* **Deduplicate** by ``chunk_id`` *and* by normalized content, so accidental
  retrieval duplication never inflates the context.
* **Budget** — stop once ``MAX_CONTEXT_CHUNKS`` or ``MAX_CONTEXT_CHARACTERS`` would
  be exceeded. Higher-ranked chunks win; lower-ranked ones are dropped whole (a
  chunk is never split mid-content, so provenance/metadata stays intact).
* **Label** deterministically: ``S1``, ``S2``, … in final context order.

No prompts are built here and no LLM is involved — this produces pure data.
"""

from __future__ import annotations

import structlog

from app.core.config import get_settings
from app.rag.schemas import AssembledContext, ContextSource
from app.search.schemas import SearchResultItem

logger = structlog.get_logger(__name__)


def _normalize_for_dedup(text: str) -> str:
    """Whitespace/case-insensitive key so near-identical chunks collapse.

    Intentionally simple and deterministic — no semantic similarity in this phase.
    """
    return " ".join(text.split()).casefold()


class ContextBuilder:
    def __init__(
        self,
        *,
        max_chunks: int | None = None,
        max_characters: int | None = None,
    ) -> None:
        settings = get_settings()
        self.max_chunks = (
            max_chunks if max_chunks is not None else settings.MAX_CONTEXT_CHUNKS
        )
        self.max_characters = (
            max_characters
            if max_characters is not None
            else settings.MAX_CONTEXT_CHARACTERS
        )

    def build(self, results: list[SearchResultItem]) -> AssembledContext:
        """Assemble a bounded context from ranked search results."""
        # Deterministic best-first ordering, independent of caller ordering.
        ordered = sorted(results, key=lambda r: (-r.score, r.chunk_id))

        seen_ids: set[int] = set()
        seen_content: set[str] = set()
        sources: list[ContextSource] = []
        used_characters = 0
        dropped = 0
        deduplicated = 0

        for item in ordered:
            # --- dedup: same chunk id, or (normalized) identical content ------
            if item.chunk_id in seen_ids:
                deduplicated += 1
                continue
            content_key = _normalize_for_dedup(item.content)
            if content_key in seen_content:
                deduplicated += 1
                continue

            # --- budget: chunk count then character budget -------------------
            if len(sources) >= self.max_chunks:
                dropped += 1
                continue
            if used_characters + len(item.content) > self.max_characters:
                # A chunk that does not fit is dropped whole; a later, smaller
                # chunk may still fit, so we continue rather than break.
                dropped += 1
                continue

            rank = len(sources) + 1
            sources.append(
                ContextSource(
                    label=f"S{rank}",
                    rank=rank,
                    chunk_id=item.chunk_id,
                    document_id=item.document_id,
                    document_version_id=item.document_version_id,
                    content=item.content,
                    score=item.score,
                    document_title=item.document_title,
                    document_source_uri=item.document_source_uri,
                    section_title=item.section_title,
                    heading_path=item.heading_path,
                    chunk_index=item.chunk_index,
                )
            )
            seen_ids.add(item.chunk_id)
            seen_content.add(content_key)
            used_characters += len(item.content)

        context = AssembledContext(
            sources=sources,
            context_characters=used_characters,
            dropped_count=dropped,
            deduplicated_count=deduplicated,
        )
        logger.info(
            "context_assembled",
            retrieved_count=len(results),
            selected_context_count=len(sources),
            dropped_count=dropped,
            deduplicated_count=deduplicated,
            context_size=used_characters,
            max_context_chunks=self.max_chunks,
            max_context_characters=self.max_characters,
        )
        return context
