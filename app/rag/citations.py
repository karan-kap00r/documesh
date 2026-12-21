"""Citation extraction and validation (Step 10).

The LLM is untrusted: it may cite a source label it was never given (e.g. ``[S99]``
when only ``S1``–``S3`` were supplied). This module makes citation handling
deterministic and testable without a database or provider:

* :func:`extract_citations` — find every ``[Sn]`` reference, in order, deduped.
* :func:`validate_citations` — split references into *valid* (label was supplied)
  and *fabricated* (label was not supplied), and optionally strip the fabricated
  ones from the answer text.

This is **not** deep claim verification — only the guarantee that every citation
points at a source that actually existed in the request's context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

#: Matches ``[S1]``, ``[S12]`` etc. The label form is fixed by context assembly.
_CITATION_RE = re.compile(r"\[(S\d+)\]")


@dataclass(frozen=True, slots=True)
class CitationReport:
    """Outcome of validating an answer's citations against supplied sources."""

    #: All labels referenced, in first-appearance order (deduped).
    cited: list[str] = field(default_factory=list)
    #: Labels that exist in the supplied context.
    valid: list[str] = field(default_factory=list)
    #: Labels that were never supplied (fabricated).
    fabricated: list[str] = field(default_factory=list)
    #: The answer text with fabricated references removed (when stripping).
    sanitized_text: str = ""
    #: Fraction of supplied sources actually cited (0..1).
    coverage: float = 0.0

    @property
    def is_valid(self) -> bool:
        """True when no fabricated citation was found."""
        return not self.fabricated


def extract_citations(text: str) -> list[str]:
    """Return every distinct ``[Sn]`` label in ``text``, in first-seen order."""
    seen: dict[str, None] = {}
    for match in _CITATION_RE.finditer(text):
        seen.setdefault(match.group(1), None)
    return list(seen)


def validate_citations(
    text: str,
    supplied_labels: list[str],
    *,
    strip_fabricated: bool = True,
) -> CitationReport:
    """Validate the citations in ``text`` against ``supplied_labels``.

    Args:
        text: The model's answer.
        supplied_labels: The source labels actually provided to the model
            (e.g. ``["S1", "S2", "S3"]``).
        strip_fabricated: When True, remove ``[Sn]`` references whose label was not
            supplied from ``sanitized_text``. When False, ``sanitized_text`` equals
            ``text`` unchanged (the caller decides to reject instead).

    Returns:
        A :class:`CitationReport` with cited/valid/fabricated lists and a coverage
        ratio (cited valid labels ÷ supplied labels).
    """
    supplied = set(supplied_labels)
    cited = extract_citations(text)
    valid = [label for label in cited if label in supplied]
    fabricated = [label for label in cited if label not in supplied]

    if strip_fabricated and fabricated:
        bad = set(fabricated)
        sanitized = _CITATION_RE.sub(
            lambda m: "" if m.group(1) in bad else m.group(0), text
        )
        # Tidy doubled spaces left by removed references, keep newlines intact.
        sanitized = re.sub(r"[ \t]{2,}", " ", sanitized)
        sanitized = re.sub(r"[ \t]+\n", "\n", sanitized)
    else:
        sanitized = text

    coverage = (len(valid) / len(supplied)) if supplied else 0.0
    return CitationReport(
        cited=cited,
        valid=valid,
        fabricated=fabricated,
        sanitized_text=sanitized,
        coverage=coverage,
    )
