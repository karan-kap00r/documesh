"""Reciprocal Rank Fusion (Step 6).

A pure, dependency-free module so it can be unit-tested exhaustively without a
database, embeddings or an event loop.

Why rank fusion
---------------
Semantic and lexical retrieval produce scores on **unrelated scales**: cosine
similarity lives in ``[-1, 1]`` while ``ts_rank_cd`` is an unbounded,
corpus-dependent float. Adding or averaging them is meaningless — a single
lexical hit could dominate purely because its raw number is larger. RRF sidesteps
this entirely by fusing on **rank position**, which is comparable across any two
rankers.

Formula (Cormack, Clarke & Büttcher, 2009)::

    RRF(d) = Σ_over_lists  1 / (k + rank_list(d))

``rank`` is 1-based; ``k`` (default 60) dampens the influence of top ranks so a
document appearing high in *both* lists beats one that is only #1 in a single
list. The absolute RRF score is therefore small and not comparable to cosine
similarity — it is a fusion score only. Callers that need a stable ordering use
descending RRF, breaking ties by ascending ``chunk_id`` for determinism.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class RankedItem:
    """One candidate from one retriever.

    ``retriever`` is an opaque label (``"semantic"`` / ``"lexical"``) recorded
    only so the final result can report per-retriever ranks. ``payload`` is the
    caller's object (a repository match); RRF never inspects it.
    """

    chunk_id: int
    retriever: str
    payload: object


@dataclass
class FusedItem:
    """A fused result: one entry per chunk, with per-retriever ranks.

    ``semantic_rank`` / ``lexical_rank`` are 1-based positions in the original
    candidate lists, or ``None`` when the chunk did not appear in that list.
    """

    chunk_id: int
    score: float
    payload: object
    ranks: dict[str, int] = field(default_factory=dict)


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RankedItem]],
    *,
    k: int = 60,
    limit: int | None = None,
) -> list[FusedItem]:
    """Fuse several ranked candidate lists into one RRF-ordered list.

    Args:
        ranked_lists: One ordered list per retriever, best-first. Each list is
            assumed already deduplicated by ``chunk_id`` (a retriever must not
            return the same chunk twice). Empty lists are allowed.
        k: RRF dampening constant; must be >= 1. 60 is the standard default.
        limit: Optional cap on the number of fused results returned.

    Returns:
        Chunks ordered by descending RRF score, ties broken by ascending
        ``chunk_id``. Each chunk appears **exactly once**, even when it occurs in
        multiple lists — its score then sums the contributions of every list it
        appeared in.

    Raises:
        ValueError: if ``k < 1``.
    """
    if k < 1:
        raise ValueError("RRF k must be >= 1")

    scores: dict[int, float] = {}
    payloads: dict[int, object] = {}
    ranks: dict[int, dict[str, int]] = {}

    for ranked in ranked_lists:
        # Defensive: collapse duplicates within a single list (first occurrence
        # wins the rank) so a buggy retriever cannot double-count a chunk.
        seen_in_list: set[int] = set()
        for position, item in enumerate(ranked, start=1):
            if item.chunk_id in seen_in_list:
                continue
            seen_in_list.add(item.chunk_id)

            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (k + position)
            # First payload wins; identical chunk across retrievers carries the
            # same row, so any copy is equivalent for the caller.
            payloads.setdefault(item.chunk_id, item.payload)
            ranks.setdefault(item.chunk_id, {})[item.retriever] = position

    fused = [
        FusedItem(
            chunk_id=chunk_id,
            score=score,
            payload=payloads[chunk_id],
            ranks=ranks[chunk_id],
        )
        for chunk_id, score in scores.items()
    ]
    # Descending score, then ascending id for a stable, reproducible order.
    fused.sort(key=lambda item: (-item.score, item.chunk_id))

    if limit is not None:
        return fused[:limit]
    return fused


def to_ranked_list(
    items: Iterable[object], *, retriever: str, chunk_id_of: Callable[[object], int]
) -> list[RankedItem]:
    """Adapt an ordered sequence of matches into ``RankedItem``s.

    Kept tiny and generic so tests can build lists from plain tuples while the
    service adapts real repository matches.
    """
    return [
        RankedItem(chunk_id=chunk_id_of(item), retriever=retriever, payload=item)
        for item in items
    ]
