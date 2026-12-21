"""Deterministic content hashing."""

from __future__ import annotations

import hashlib


def content_hash(normalized_content: str) -> str:
    """SHA-256 of the normalized content (stable across processes)."""
    return hashlib.sha256(normalized_content.encode("utf-8")).hexdigest()
