"""Validation and embedding-service unit tests. No network, no database."""

from __future__ import annotations

import math

import pytest

from app.embeddings.base import (
    EmbeddingPermanentError,
    EmbeddingProvider,
    EmbeddingResponseError,
    EmbeddingTransientError,
)
from app.embeddings.fake import DeterministicFakeProvider
from app.embeddings.service import EmbeddingService
from app.embeddings.validator import validate_embeddings

# ------------------------------------------------------------------ validator


def test_accepts_correct_shape() -> None:
    out = validate_embeddings(
        [[0.1, 0.2], [0.3, 0.4]], expected_count=2, expected_dimension=2
    )
    assert out == [[0.1, 0.2], [0.3, 0.4]]


def test_rejects_non_list_payload() -> None:
    with pytest.raises(EmbeddingResponseError, match="list of vectors"):
        validate_embeddings({"data": []}, expected_count=1, expected_dimension=2)


def test_rejects_too_few_vectors() -> None:
    with pytest.raises(EmbeddingResponseError, match="Expected 3 vectors, got 2"):
        validate_embeddings([[0.1, 0.2]] * 2, expected_count=3, expected_dimension=2)


def test_rejects_too_many_vectors() -> None:
    with pytest.raises(EmbeddingResponseError, match="Expected 1 vectors, got 2"):
        validate_embeddings([[0.1, 0.2]] * 2, expected_count=1, expected_dimension=2)


def test_rejects_wrong_dimension() -> None:
    with pytest.raises(EmbeddingResponseError, match="dimension 3, expected 2"):
        validate_embeddings([[[1.0, 2.0, 3.0]]][0], expected_count=1, expected_dimension=2)


def test_rejects_non_numeric_component() -> None:
    with pytest.raises(EmbeddingResponseError, match="not numeric"):
        validate_embeddings([["a", 0.2]], expected_count=1, expected_dimension=2)


def test_rejects_bool_component() -> None:
    with pytest.raises(EmbeddingResponseError, match="not numeric"):
        validate_embeddings([[True, 0.2]], expected_count=1, expected_dimension=2)


def test_rejects_nan() -> None:
    with pytest.raises(EmbeddingResponseError, match="not finite"):
        validate_embeddings([[math.nan, 0.2]], expected_count=1, expected_dimension=2)


def test_rejects_infinity() -> None:
    with pytest.raises(EmbeddingResponseError, match="not finite"):
        validate_embeddings([[math.inf, 0.2]], expected_count=1, expected_dimension=2)


def test_accepts_integers_as_floats() -> None:
    out = validate_embeddings([[1, 2]], expected_count=1, expected_dimension=2)
    assert out == [[1.0, 2.0]]
    assert all(isinstance(v, float) for v in out[0])


# ------------------------------------------------------------ fake provider


async def test_fake_provider_is_deterministic() -> None:
    provider = DeterministicFakeProvider(dimension=16)
    a = await provider.embed(["hello"])
    b = await provider.embed(["hello"])
    assert a == b
    assert len(a[0]) == 16
    assert all(-1.0 <= v < 1.0 for v in a[0])


async def test_fake_provider_different_text_different_vector() -> None:
    provider = DeterministicFakeProvider(dimension=16)
    vectors = await provider.embed(["alpha", "beta"])
    assert vectors[0] != vectors[1]


# ----------------------------------------------------------- embedding service


class _CountingProvider(EmbeddingProvider):
    """Minimal provider that records batch sizes."""

    def __init__(self, dimension: int = 4) -> None:
        self.name = "counting"
        self.model = "counting-v1"
        self.dimension = dimension
        self.batch_sizes: list[int] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.batch_sizes.append(len(texts))
        return [[float(len(t))] * self.dimension for t in texts]


async def test_single_chunk() -> None:
    provider = _CountingProvider()
    service = EmbeddingService(provider, batch_size=32)
    out = await service.embed_texts(["abc"])
    assert len(out) == 1
    assert provider.batch_sizes == [1]


async def test_multiple_chunks_single_batch() -> None:
    provider = _CountingProvider()
    service = EmbeddingService(provider, batch_size=32)
    out = await service.embed_texts(["a", "bb", "ccc"])
    assert len(out) == 3
    assert provider.batch_sizes == [3]


async def test_batching_boundaries() -> None:
    provider = _CountingProvider()
    service = EmbeddingService(provider, batch_size=32)
    await service.embed_texts(["x"] * 100)
    # 32 + 32 + 32 + 4
    assert provider.batch_sizes == [32, 32, 32, 4]


async def test_exact_multiple_has_no_extra_batch() -> None:
    provider = _CountingProvider()
    service = EmbeddingService(provider, batch_size=10)
    await service.embed_texts(["x"] * 30)
    assert provider.batch_sizes == [10, 10, 10]


async def test_ordering_preserved_across_batches() -> None:
    provider = _CountingProvider()
    service = EmbeddingService(provider, batch_size=2)
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    out = await service.embed_texts(texts)
    # Vector[0] encodes len(text) for its own text → order is provable.
    assert [v[0] for v in out] == [float(len(t)) for t in texts]


async def test_empty_input_makes_no_provider_call() -> None:
    provider = _CountingProvider()
    service = EmbeddingService(provider, batch_size=8)
    assert await service.embed_texts([]) == []
    assert provider.batch_sizes == []


async def test_service_exposes_provenance() -> None:
    provider = _CountingProvider()
    service = EmbeddingService(provider, batch_size=8)
    assert service.provider_name == "counting"
    assert service.model == "counting-v1"
    assert service.dimension == 4


async def test_invalid_batch_size_rejected() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        EmbeddingService(_CountingProvider(), batch_size=0)


class _ShortProvider(_CountingProvider):
    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * self.dimension] * (len(texts) - 1)


async def test_short_response_is_an_error() -> None:
    service = EmbeddingService(_ShortProvider(), batch_size=8)
    with pytest.raises(EmbeddingResponseError):
        await service.embed_texts(["a", "b", "c"])


class _WrongDimProvider(_CountingProvider):
    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * (self.dimension + 1) for _ in texts]


async def test_wrong_dimension_is_an_error() -> None:
    service = EmbeddingService(_WrongDimProvider(), batch_size=8)
    with pytest.raises(EmbeddingResponseError, match="dimension"):
        await service.embed_texts(["a"])


class _TransientProvider(_CountingProvider):
    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise EmbeddingTransientError("rate limited")


class _PermanentProvider(_CountingProvider):
    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise EmbeddingPermanentError("bad key")


async def test_transient_error_propagates() -> None:
    service = EmbeddingService(_TransientProvider(), batch_size=8)
    with pytest.raises(EmbeddingTransientError):
        await service.embed_texts(["a"])


async def test_permanent_error_propagates() -> None:
    service = EmbeddingService(_PermanentProvider(), batch_size=8)
    with pytest.raises(EmbeddingPermanentError):
        await service.embed_texts(["a"])
