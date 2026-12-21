"""Validation of untrusted embedding provider responses.

Kept as pure functions so every rule is unit-testable without a provider,
database or event loop.

Rules enforced:
* exactly one vector per input text (no silent pairing of short output)
* every vector has the configured dimension
* every component is a finite float (rejects NaN, ±inf, non-numerics)
"""

from __future__ import annotations

import math
from typing import Any

from app.embeddings.base import EmbeddingResponseError


def validate_embeddings(
    vectors: Any,
    *,
    expected_count: int,
    expected_dimension: int,
) -> list[list[float]]:
    """Validate and coerce a provider response into ``list[list[float]]``.

    Raises :class:`EmbeddingResponseError` on any structural or numerical
    problem. Never truncates or pads: a mismatch is an error, not a repair.
    """
    if not isinstance(vectors, list):
        raise EmbeddingResponseError(
            f"Expected a list of vectors, got {type(vectors).__name__}."
        )

    if len(vectors) != expected_count:
        raise EmbeddingResponseError(
            f"Expected {expected_count} vectors, got {len(vectors)}."
        )

    validated: list[list[float]] = []
    for index, vector in enumerate(vectors):
        if not isinstance(vector, (list, tuple)):
            raise EmbeddingResponseError(
                f"Vector {index} is {type(vector).__name__}, expected a sequence."
            )
        if len(vector) != expected_dimension:
            raise EmbeddingResponseError(
                f"Vector {index} has dimension {len(vector)}, "
                f"expected {expected_dimension}."
            )

        coerced: list[float] = []
        for position, value in enumerate(vector):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EmbeddingResponseError(
                    f"Vector {index} component {position} is not numeric."
                )
            component = float(value)
            if not math.isfinite(component):
                raise EmbeddingResponseError(
                    f"Vector {index} component {position} is not finite "
                    f"({component!r})."
                )
            coerced.append(component)
        validated.append(coerced)

    return validated
