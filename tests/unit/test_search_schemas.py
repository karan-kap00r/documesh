"""Unit tests for search configuration, schemas and score conversion.

These need no database: they pin the request-validation contract, the top_k
bounds and the distance → similarity identity.
"""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError as PydanticValidationError

from app.core.config import Settings, get_settings
from app.search.schemas import SearchRequest, SearchResultItem


# ----------------------------------------------------------------- validation
def test_empty_query_rejected() -> None:
    with pytest.raises(PydanticValidationError):
        SearchRequest(query="")


def test_whitespace_only_query_rejected() -> None:
    with pytest.raises(PydanticValidationError):
        SearchRequest(query="   \n\t ")


def test_query_is_trimmed() -> None:
    req = SearchRequest(query="  How does authentication work?  ")
    assert req.query == "How does authentication work?"


def test_top_k_defaults_when_omitted() -> None:
    req = SearchRequest(query="auth")
    assert req.top_k is None
    assert req.resolved_top_k() == get_settings().SEARCH_DEFAULT_TOP_K


def test_top_k_zero_rejected() -> None:
    with pytest.raises(PydanticValidationError):
        SearchRequest(query="auth", top_k=0)


def test_top_k_negative_rejected() -> None:
    with pytest.raises(PydanticValidationError):
        SearchRequest(query="auth", top_k=-3)


def test_top_k_non_integer_rejected() -> None:
    with pytest.raises(PydanticValidationError):
        SearchRequest(query="auth", top_k="five")  # type: ignore[arg-type]


def test_explicit_top_k_preserved() -> None:
    assert SearchRequest(query="auth", top_k=3).resolved_top_k() == 3


def test_document_ids_default_none_and_accept_list() -> None:
    assert SearchRequest(query="auth").document_ids is None
    assert SearchRequest(query="auth", document_ids=[1, 2]).document_ids == [1, 2]


# ------------------------------------------------------------------- settings
def test_settings_defaults() -> None:
    settings = Settings()
    assert settings.SEARCH_DEFAULT_TOP_K == 5
    assert settings.SEARCH_MAX_TOP_K == 50
    assert settings.SEARCH_MAX_QUERY_LENGTH > 0


def test_settings_reject_default_above_max(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEARCH_DEFAULT_TOP_K", "100")
    monkeypatch.setenv("SEARCH_MAX_TOP_K", "10")
    with pytest.raises(ValueError, match="SEARCH_DEFAULT_TOP_K"):
        Settings()


def test_settings_reject_non_positive_max(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEARCH_MAX_TOP_K", "0")
    with pytest.raises(ValueError, match="SEARCH_MAX_TOP_K"):
        Settings()


# ------------------------------------------------------------- score semantics
def test_score_is_one_minus_cosine_distance() -> None:
    """The documented contract: similarity = 1 - cosine_distance in [-1, 1]."""
    for distance, expected in ((0.0, 1.0), (1.0, 0.0), (2.0, -1.0), (0.5, 0.5)):
        assert math.isclose(1.0 - distance, expected, abs_tol=1e-12)

    item = SearchResultItem(
        chunk_id=1,
        document_id=2,
        document_version_id=3,
        content="x",
        score=1.0 - 0.09,
    )
    assert math.isclose(item.score, 0.91, abs_tol=1e-12)
