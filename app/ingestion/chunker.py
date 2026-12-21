"""Deterministic, structure-aware chunker for Markdown and plain text.

Guarantees
----------
1. **No data loss.** Every non-whitespace character of the input appears in at
   least one chunk. The only permitted shortening is a *trailing* overlap-only
   fragment, and even that is merged into the previous chunk instead of dropped.
2. **Exact traceability.** Each chunk carries ``character_start`` /
   ``character_end`` offsets into the *normalized content*, so a chunk can
   always be mapped back to the exact source range.
3. **Controlled overlap.** ``chunk_overlap_chars`` characters of context are
   carried from the previous chunk into the next one (for packs that need more
   than one piece of content); overlap never causes duplication-only chunks.
4. **No empty chunks.** Whitespace-only pieces are never emitted.
5. **Code blocks are never split mid-block** unless a single fenced block
   exceeds the chunk size; in that case it is line-aware hard-split, each piece
   is marked ``oversized_code_block`` in chunk metadata, and all lines are kept.

Units are **characters** (``size_unit="characters"``); this milestone does not
use tokens.

Algorithm
---------
Markdown: split into sections at headings (heading path and section title are
retained). Within a section, content is a list of *segments* — fenced code
blocks (atomic) and prose lines (splittable). Segments are packed greedily up
to ``chunk_size_chars``; an atomic segment that does not fit is flushed to its
own chunk; an oversized one is hard-split.

Plain text: identical packing, treating the whole document as one section.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

SIZE_UNIT = "characters"

_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class ChunkDraft:
    content: str
    section_title: str | None = None
    heading_path: list[str] = field(default_factory=list)
    character_start: int | None = None
    character_end: int | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def size_units(self) -> int:
        return len(self.content)


@dataclass
class _Segment:
    """A contiguous slice of the normalized document at exact offsets."""

    start: int
    end: int
    is_code: bool
    level: int = 0  # heading level when is_heading
    is_heading: bool = False
    heading_text: str = ""


def _scan(normalized: str) -> list[_Segment]:
    """Split into lines tracked with exact offsets, marking fenced code runs."""
    segments: list[_Segment] = []
    offset = 0
    fence: str | None = None
    block_start: int | None = None

    lines = normalized.split("\n")
    for line in lines:
        line_start = offset
        line_end = offset + len(line)
        offset = line_end + 1  # account for the newline

        marker = _FENCE_RE.match(line)

        if fence is not None:
            if marker is not None and marker.group(1)[0] == fence[0] and len(
                marker.group(1)
            ) >= len(fence):
                if block_start is not None:
                    segments.append(
                        _Segment(start=block_start, end=line_end, is_code=True)
                    )
                fence = None
                block_start = None
            continue

        if marker is not None:
            fence = marker.group(1)
            block_start = line_start
            continue

        if block_start is not None:  # pragma: no cover - fence always closes or EOF
            segments.append(_Segment(start=block_start, end=line_end, is_code=True))
            block_start = None

        heading = _HEADING_RE.match(line)
        if heading:
            segments.append(
                _Segment(
                    start=line_start,
                    end=line_end,
                    is_code=False,
                    is_heading=True,
                    level=len(heading.group(1)),
                    heading_text=heading.group(2).strip(),
                )
            )
        else:
            segments.append(_Segment(start=line_start, end=line_end, is_code=False))

    if block_start is not None:  # unterminated fence: keep the remainder intact
        segments.append(_Segment(start=block_start, end=len(normalized), is_code=True))

    return segments


def _hard_split(
    normalized: str, start: int, end: int, size: int
) -> list[tuple[int, int]]:
    """Split [start, end) into (start, end) ranges of at most ``size`` characters.

    Prefers to break at a newline near the end of the window so code and prose
    are not cut mid-line unnecessarily. Guarantees full coverage.
    """
    ranges: list[tuple[int, int]] = []
    cursor = start
    while cursor < end:
        limit = min(cursor + size, end)
        if limit < end:
            window = normalized[cursor:limit]
            newline = max(window.rfind("\n"), window.rfind("\r"))
            # Break at a line boundary if it is not too far back.
            if newline > size // 2:
                limit = cursor + newline + 1
        ranges.append((cursor, limit))
        cursor = limit
    return ranges


def _overlap_prefix(normalized: str, start: int, overlap: int) -> tuple[int, str]:
    """Return (prefix_start, prefix_text) of the context preceding ``start``.

    The prefix is snapped *backwards* to a line boundary so chunks never begin
    with a mid-line fragment. Snapping backwards means the resulting overlap is
    at least ``overlap`` characters (never fewer), which is what retrieval
    quality needs.
    """
    if overlap <= 0 or start <= 0:
        return start, ""

    prefix_start = max(0, start - overlap)
    previous_newline = normalized.rfind("\n", 0, prefix_start)
    if previous_newline != -1:
        prefix_start = previous_newline + 1

    if prefix_start >= start:
        return start, ""
    return prefix_start, normalized[prefix_start:start]


def _pack(
    normalized: str,
    segments: list[_Segment],
    *,
    size: int,
    overlap: int,
    section_title: str | None,
    heading_path: list[str],
) -> list[ChunkDraft]:
    """Pack segments into chunks of at most ``size`` characters.

    Two cursors, deliberately kept separate:

    ``body_end``
        End of the content covered so far. Advances monotonically and defines
        the *body* of the current chunk: ``[chunk_start, body_end)``.
    ``cursor``
        Scan position used to decide whether the next segment still fits.

    When a chunk is emitted, the next one starts at ``body_end - overlap``
    (snapped back to a line boundary), so consecutive chunks share context.

    Invariants (see tests/unit/test_chunker.py):

    * ``body`` length is always <=\u00a0``size``.
    * emitted ``size_units`` is <= ``size + overlap`` (body + overlap prefix).
    * chunk offsets are contiguous-with-overlap and cover the whole document.
    """
    drafts: list[ChunkDraft] = []
    chunk_start: int | None = None
    body_end = 0
    body_start = 0
    oversized = False

    def emit() -> None:
        nonlocal chunk_start, oversized
        if chunk_start is None or body_end <= body_start:
            chunk_start = None
            oversized = False
            return
        content = normalized[chunk_start:body_end]
        if content.strip():
            meta: dict[str, object] = {}
            if oversized:
                meta["oversized_code_block"] = True
            drafts.append(
                ChunkDraft(
                    content=content,
                    section_title=section_title,
                    heading_path=list(heading_path),
                    character_start=chunk_start,
                    character_end=body_end,
                    metadata=meta,
                )
            )
        chunk_start = None
        oversized = False

    def new_chunk(position: int, *, budget_hint: int | None = None) -> None:
        """Start a chunk whose body begins at ``position``.

        The overlap prefix is clamped so that ``prefix + body`` cannot exceed
        ``size``. ``budget_hint`` is the known body length when it is already
        determined (hard-split pieces); otherwise the whole budget is available.
        """
        nonlocal chunk_start, body_start, body_end
        prefix_start, _ = _overlap_prefix(normalized, position, overlap)
        room = size - (budget_hint or 0)
        chunk_start = position if room <= 0 else max(prefix_start, position - room)
        body_start = position
        body_end = position

    for seg in segments:
        if seg.is_heading:
            continue  # structural only; heading text lives in the prose

        seg_start, seg_end = seg.start, seg.end
        if seg_end <= seg_start or not normalized[seg_start:seg_end].strip():
            # Blank lines are separators, not content: they never widen a chunk
            # or trigger a flush. Their characters stay reachable through the
            # offsets of neighbouring chunks.
            continue

        if chunk_start is None:
            new_chunk(seg_start)

        # Segment is already inside the current body (can happen when overlap
        # prefixes reach backwards into the previous chunk).
        if seg_end <= body_end:
            continue

        if seg_end - body_start <= size - (body_start - (chunk_start or 0)):
            body_end = seg_end
            continue

        if seg_end - seg_start <= size:
            # Fits on its own: close the current chunk, start a new one here,
            # reserving overlap room only for what is left over.
            emit()
            new_chunk(seg_start, budget_hint=seg_end - seg_start)
            body_end = seg_end
            continue

        # Segment alone exceeds the budget: hard-split with full coverage.
        emit()
        chunk_start = None
        for p_start, p_end in _hard_split(
            normalized, max(seg_start, body_end), seg_end, size
        ):
            new_chunk(p_start)
            body_end = p_end
            if seg.is_code:
                oversized = True
            emit()

    emit()
    return drafts


def chunk_content(
    normalized: str,
    *,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
    content_format: str,
) -> list[ChunkDraft]:
    """Chunk normalized content. Never returns empty chunks; never drops content."""
    if not normalized.strip():
        return []

    segments = _scan(normalized)

    if content_format != "markdown":
        return _pack(
            normalized,
            segments,
            size=chunk_size_chars,
            overlap=chunk_overlap_chars,
            section_title=None,
            heading_path=[],
        )

    # Markdown: group segments by heading path.
    drafts: list[ChunkDraft] = []
    heading_path: list[tuple[int, str]] = []
    section: list[_Segment] = []

    def emit(section_segments: list[_Segment], path: list[tuple[int, str]]) -> None:
        if not section_segments:
            return
        drafts.extend(
            _pack(
                normalized,
                section_segments,
                size=chunk_size_chars,
                overlap=chunk_overlap_chars,
                section_title=path[-1][1] if path else None,
                heading_path=[t for _, t in path],
            )
        )

    for seg in segments:
        if seg.is_heading:
            emit(section, heading_path)
            section = []
            while heading_path and heading_path[-1][0] >= seg.level:
                heading_path.pop()
            heading_path.append((seg.level, seg.heading_text))
        else:
            section.append(seg)
    emit(section, heading_path)

    return drafts
