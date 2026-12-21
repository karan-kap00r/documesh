"""Unit tests for Reciprocal Rank Fusion (Step 6).

Pure, DB-free: pins the RRF formula, deduplication by chunk_id, ordering, the
``k`` constant's effect and the ``limit`` cap.
"""

from __future__ import annotations

import pytest

from app.search.fusion import RankedItem, reciprocal_rank_fusion, to_ranked_list


def _list(retriever: str, *chunk_ids: int) -> list[RankedItem]:
    return [RankedItem(chunk_id=cid, retriever=retriever, payload=cid) for cid in chunk_ids]


# --------------------------------------------------------------------- formula
def test_single_list_scores_are_one_over_k_plus_rank() -> None:
    fused = reciprocal_rank_fusion([_list("semantic", 10, 20, 30)], k=60)

    assert [f.chunk_id for f in fused] == [10, 20, 30]
    assert fused[0].score == pytest.approx(1 / 61)
    assert fused[1].score == pytest.approx(1 / 62)
    assert fused[2].score == pytest.approx(1 / 63)


def test_rrf_k_affects_scores_but_not_single_list_order() -> None:
    low_k = reciprocal_rank_fusion([_list("semantic", 1, 2, 3)], k=1)
    high_k = reciprocal_rank_fusion([_list("semantic", 1, 2, 3)], k=1000)

    assert [f.chunk_id for f in low_k] == [1, 2, 3]
    assert [f.chunk_id for f in high_k] == [1, 2, 3]
    # Smaller k gives larger absolute scores and a steeper drop-off.
    assert low_k[0].score > high_k[0].score
    assert (low_k[0].score - low_k[1].score) > (high_k[0].score - high_k[1].score)


def test_invalid_k_rejected() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([_list("semantic", 1)], k=0)


# ------------------------------------------------------------------ dedup/sum
def test_chunk_in_both_lists_is_merged_and_scores_sum() -> None:
    semantic = _list("semantic", 10, 20, 30)
    lexical = _list("lexical", 20, 40, 10)

    fused = reciprocal_rank_fusion([semantic, lexical], k=60)
    ids = [f.chunk_id for f in fused]

    # Exactly one entry per chunk across both lists.
    assert sorted(ids) == [10, 20, 30, 40]
    assert len(ids) == len(set(ids))

    by_id = {f.chunk_id: f for f in fused}
    # chunk 20: semantic rank 2 + lexical rank 1.
    assert by_id[20].score == pytest.approx(1 / 62 + 1 / 61)
    # chunk 10: semantic rank 1 + lexical rank 3.
    assert by_id[10].score == pytest.approx(1 / 61 + 1 / 63)
    # chunk 30: semantic only (rank 3).
    assert by_id[30].score == pytest.approx(1 / 63)
    # chunk 40: lexical only (rank 2).
    assert by_id[40].score == pytest.approx(1 / 62)


def test_overlap_beats_single_list_top_hit() -> None:
    """A chunk ranked moderately in BOTH lists can outrank a single-list #1."""
    semantic = _list("semantic", 1, 2, 3)
    lexical = _list("lexical", 3, 4, 5)

    fused = reciprocal_rank_fusion([semantic, lexical], k=60)
    # chunk 3 is semantic #3 + lexical #1 = 1/63 + 1/61, beating chunk 1's 1/61.
    assert fused[0].chunk_id == 3


def test_per_retriever_ranks_recorded() -> None:
    fused = reciprocal_rank_fusion(
        [_list("semantic", 10, 20), _list("lexical", 20)], k=60
    )
    by_id = {f.chunk_id: f for f in fused}

    assert by_id[20].ranks == {"semantic": 2, "lexical": 1}
    assert by_id[10].ranks == {"semantic": 1}


def test_duplicate_within_one_list_is_not_double_counted() -> None:
    # A buggy retriever returning the same chunk twice must not inflate the score.
    fused = reciprocal_rank_fusion([_list("semantic", 5, 5, 7)], k=60)
    by_id = {f.chunk_id: f for f in fused}
    assert by_id[5].score == pytest.approx(1 / 61)


# --------------------------------------------------------------------- ordering
def test_ties_break_by_chunk_id_for_determinism() -> None:
    fused = reciprocal_rank_fusion([_list("semantic", 9, 3, 7)], k=60)
    # all distinct ranks, but assert deterministic total ordering nonetheless
    assert [f.chunk_id for f in fused] == [9, 3, 7]

    # Two chunks that only ever appear at the same rank across separate lists
    # (equal score) must order by id.
    fused2 = reciprocal_rank_fusion(
        [_list("semantic", 8), _list("lexical", 2)], k=60
    )
    assert [f.chunk_id for f in fused2] == [2, 8]  # equal score → ascending id


# ------------------------------------------------------------------------ limit
def test_limit_caps_fused_results() -> None:
    fused = reciprocal_rank_fusion(
        [_list("semantic", 1, 2, 3, 4), _list("lexical", 5, 6, 7, 8)],
        k=60,
        limit=3,
    )
    assert len(fused) == 3


def test_empty_lists_return_empty() -> None:
    assert reciprocal_rank_fusion([[], []], k=60) == []
    assert reciprocal_rank_fusion([], k=60) == []


def test_one_empty_list_is_fine() -> None:
    fused = reciprocal_rank_fusion([_list("semantic", 1, 2), []], k=60)
    assert [f.chunk_id for f in fused] == [1, 2]


# ---------------------------------------------------------------- adapter helper
def test_to_ranked_list_adapter() -> None:
    ranked = to_ranked_list([10, 20, 30], retriever="semantic", chunk_id_of=lambda x: x)
    assert [(r.chunk_id, r.retriever) for r in ranked] == [
        (10, "semantic"),
        (20, "semantic"),
        (30, "semantic"),
    ]
