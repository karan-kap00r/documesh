"""Idempotency keys for ingestion requests.

A job is identified by *what it will produce*, not by when it was submitted:

    key = sha256(slug + "\\0" + sha256(normalized_content))

Consequences, all intentional:

* Submitting the same document twice → same key → one job row (deduplicated).
* Submitting changed content for the same slug → different content hash →
  different key → a new job that produces version 2. Correct.
* Submitting the same content under a different slug → different slug →
  different key → a separate document. Correct (slug *is* document identity).

The hash is computed from the *normalized* content, matching Step 2's
duplicate detection, so cosmetic differences (CRLF, trailing spaces) do not
create duplicate work.
"""

from __future__ import annotations

import hashlib

from app.ingestion.hashing import content_hash
from app.ingestion.normalizer import normalize_content


def idempotency_key(*, slug: str, content: str) -> str:
    """Deterministic key for (logical document, content)."""
    normalized = normalize_content(content)
    digest = content_hash(normalized)
    return hashlib.sha256(f"{slug.strip().lower()}\0{digest}".encode()).hexdigest()
