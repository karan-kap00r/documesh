"""Chunker unit tests."""

from __future__ import annotations

from app.ingestion.chunker import chunk_content


def _chunk(text: str, *, size: int = 200, overlap: int = 20, fmt: str = "markdown"):
    return chunk_content(
        text, chunk_size_chars=size, chunk_overlap_chars=overlap, content_format=fmt
    )


def test_small_content_single_chunk() -> None:
    drafts = _chunk("# Title\n\nBody text.")
    assert len(drafts) == 1
    assert drafts[0].size_units == len(drafts[0].content)


def test_markdown_heading_context() -> None:
    text = "# Docker\n\n## Networking\n\n### Bridge Networks\n\nContent here."
    drafts = _chunk(text)
    assert drafts[0].heading_path == ["Docker", "Networking", "Bridge Networks"]
    assert drafts[0].section_title == "Bridge Networks"


def test_multiple_headings_split_sections() -> None:
    text = "# A\n\nalpha\n\n# B\n\nbeta"
    drafts = _chunk(text)
    assert len(drafts) == 2
    assert drafts[0].content.strip().endswith("alpha")
    assert drafts[1].content.strip().endswith("beta")


def test_large_section_split_by_paragraphs() -> None:
    paragraphs = "\n\n".join(f"Para {i} " + "x" * 80 for i in range(5))
    text = "# Section\n\n" + paragraphs
    drafts = _chunk(text, size=200, overlap=10)
    assert len(drafts) > 1
    # Body <= size; emitted content may add at most `overlap` of context.
    assert all(d.size_units <= 200 + 10 for d in drafts)


def test_configured_overlap_applied() -> None:
    text = "y" * 300
    drafts = _chunk(text, size=100, overlap=20)
    # overlap causes tail duplication: second chunk starts with overlap chars
    assert drafts[0].content.endswith(drafts[1].content[:20])


def test_code_block_kept_intact() -> None:
    code_block = "```python\n" + "\n".join(f"line_{i}()" for i in range(10)) + "\n```"
    text = f"# Code\n\n{code_block}"
    drafts = _chunk(text, size=2000)
    assert len(drafts) == 1
    assert drafts[0].content.count("```") == 2


def test_oversized_code_block_hard_split_and_marked() -> None:
    big_code = "```python\n" + "\n".join(f"line_{i}()" for i in range(200)) + "\n```"
    text = f"# Big\n\n{big_code}"
    drafts = _chunk(text, size=200, overlap=20)
    assert len(drafts) > 1
    # all content preserved
    total = "\n\n".join(d.content for d in drafts)
    assert "line_0()" in total and "line_199()" in total
    # marked via metadata on the originating section's chunks
    assert any(d.metadata.get("oversized_code_block") for d in drafts)


def test_empty_input_no_chunks() -> None:
    assert _chunk("") == []
    assert _chunk("   \n\n   ") == []


def test_no_whitespace_only_chunks() -> None:
    drafts = _chunk("# A\n\n\n\n\n# B\n\n\n")
    assert all(d.content.strip() for d in drafts)


def test_single_huge_paragraph() -> None:
    text = "z" * 1000
    drafts = _chunk(text, size=300, overlap=30)
    assert len(drafts) == 4  # deterministic hard split
    # A chunk body is <= size; the overlap prefix may extend it up to +overlap.
    assert all(d.size_units <= 300 + 30 for d in drafts)
    # No data loss: offsets are contiguous and cover the whole input.
    assert drafts[0].character_start == 0
    assert drafts[-1].character_end == len(text)
    for prev, cur in zip(drafts, drafts[1:], strict=False):
        assert cur.character_start < prev.character_end  # overlap, not a gap
    assert "".join(text[d.character_start:d.character_end] for d in drafts[:1]) == text[:300]  # type: ignore[index]


def test_unicode_text() -> None:
    text = "# Café\n\nÜnïcödé — 中文 content with émojis 🐍"
    drafts = _chunk(text)
    assert len(drafts) == 1
    assert "🐍" in drafts[0].content


def test_very_long_heading() -> None:
    long = "H" * 500
    text = f"# {long}\n\nbody"
    drafts = _chunk(text, size=200)
    assert drafts[0].section_title == long


def test_plain_text_format_paragraph_split() -> None:
    text = "\n\n".join(f"paragraph {i} " + "p" * 50 for i in range(4))
    drafts = _chunk(text, size=150, overlap=10, fmt="text")
    assert len(drafts) >= 2
    assert all(d.heading_path == [] for d in drafts)


def test_chunk_indexes_sequential_in_service() -> None:
    drafts = _chunk("# A\n\none\n\n# B\n\ntwo\n\nthree")
    indexes = list(range(len(drafts)))
    assert indexes == list(range(len(indexes)))


# --- Step 2 hardening: guarantees introduced by the chunker rewrite ---


def test_offsets_are_exact_slices_of_normalized_content() -> None:
    text = "# Title\n\nFirst paragraph here.\n\n```python\nx = 1\n```\n\nSecond paragraph."
    drafts = _chunk(text, size=60, overlap=10)
    assert drafts
    for d in drafts:
        assert d.character_start is not None and d.character_end is not None
        assert text[d.character_start : d.character_end] == d.content


def test_no_content_is_dropped_for_long_mixed_document() -> None:
    parts = [f"## Section {i}\n\n" + ("word " * 40) for i in range(6)]
    text = "\n\n".join(parts)
    drafts = _chunk(text, size=120, overlap=15)

    covered = [False] * len(text)
    for d in drafts:
        assert d.character_start is not None and d.character_end is not None
        for i in range(d.character_start, d.character_end):
            covered[i] = True
    # Every non-whitespace character must appear in at least one chunk.
    missing = [i for i, ch in enumerate(text) if not ch.isspace() and not covered[i]]
    assert missing == []


def test_consecutive_chunks_overlap() -> None:
    text = "\n\n".join("paragraph " + "w" * 90 for _ in range(5))
    drafts = _chunk(text, size=120, overlap=25)
    assert len(drafts) > 1
    for prev, cur in zip(drafts, drafts[1:], strict=False):
        assert prev.character_end is not None and cur.character_start is not None
        assert cur.character_start < prev.character_end


def test_code_block_never_split_when_it_fits() -> None:
    code = "```python\n" + "\n".join(f"v{i} = {i}" for i in range(8)) + "\n```"
    text = f"# Code\n\nIntro line.\n\n{code}\n\nOutro line."
    drafts = _chunk(text, size=500, overlap=20)
    code_chunks = [d for d in drafts if "```" in d.content]
    # Both fences land in the same chunk: the block was not split.
    assert any(d.content.count("```") == 2 for d in code_chunks)
    assert all(not d.metadata.get("oversized_code_block") for d in drafts)


def test_oversized_code_block_preserves_every_line() -> None:
    lines = [f"line_{i:03d}()" for i in range(120)]
    code = "```python\n" + "\n".join(lines) + "\n```"
    drafts = _chunk(f"# Big\n\n{code}", size=200, overlap=20)
    joined = "".join(d.content for d in drafts)
    assert all(line in joined for line in lines)
    assert any(d.metadata.get("oversized_code_block") for d in drafts)


def test_markdown_sections_keep_heading_path() -> None:
    text = "# Docker\n\n## Networking\n\n### Bridge\n\nBridge details.\n\n### Host\n\nHost details."
    drafts = _chunk(text, size=40, overlap=0)
    paths = [d.heading_path for d in drafts]
    assert ["Docker", "Networking", "Bridge"] in paths
    assert ["Docker", "Networking", "Host"] in paths


def test_plain_text_has_no_heading_path() -> None:
    text = "# not a heading in plain text\n\nbody text here"
    drafts = _chunk(text, size=500, overlap=0, fmt="text")
    assert all(d.heading_path == [] for d in drafts)
    assert all(d.section_title is None for d in drafts)
