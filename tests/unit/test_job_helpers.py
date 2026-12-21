"""Pure unit tests for ingestion job helpers (no database, no event loop)."""

from __future__ import annotations

from app.core.exceptions import (
    ConflictError,
    NotFoundError,
    PayloadTooLargeError,
    ValidationError,
)
from app.ingestion.jobs.service import (
    FailureKind,
    backoff_seconds,
    classify_error,
)


def test_permanent_errors_are_not_retried() -> None:
    assert classify_error(ValidationError("x")) is FailureKind.PERMANENT
    assert classify_error(PayloadTooLargeError("x")) is FailureKind.PERMANENT
    assert classify_error(NotFoundError("x")) is FailureKind.PERMANENT


def test_contention_is_transient() -> None:
    assert classify_error(ConflictError("x")) is FailureKind.TRANSIENT


def test_unknown_errors_are_unexpected() -> None:
    assert classify_error(RuntimeError("x")) is FailureKind.UNEXPECTED
    assert classify_error(OSError("x")) is FailureKind.UNEXPECTED


def test_backoff_is_exponential_then_capped() -> None:
    values = [backoff_seconds(n, 5) for n in range(1, 10)]
    assert values[:4] == [5, 10, 20, 40]
    assert values == sorted(values), "backoff must never decrease"
    assert values[-1] <= 5 * 32, "backoff must be capped to avoid unbounded waits"


def test_backoff_with_zero_base_is_zero() -> None:
    assert backoff_seconds(5, 0) == 0
