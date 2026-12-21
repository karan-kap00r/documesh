"""Normalizer unit tests."""

from __future__ import annotations

from app.ingestion.normalizer import normalize_content


def test_plain_prose_unchanged() -> None:
    text = "Hello world.\n\nSecond paragraph."
    assert normalize_content(text) == text


def test_crlf_normalized() -> None:
    assert normalize_content("a\r\nb") == "a\nb"


def test_cr_only_normalized() -> None:
    assert normalize_content("a\rb") == "a\nb"


def test_trailing_spaces_stripped_leading_preserved() -> None:
    result = normalize_content("code line   \n    indented = 1   ")
    assert result == "code line\n    indented = 1"


def test_excessive_blank_lines_collapsed() -> None:
    result = normalize_content("a\n\n\n\n\n\nb")
    assert result == "a\n\nb"


def test_leading_trailing_blank_lines_trimmed() -> None:
    assert normalize_content("\n\n\na\n\n\n") == "a"


def test_python_indentation_preserved() -> None:
    code = "def f():\n    if x:\n        return 1"
    assert normalize_content(code) == code


def test_yaml_block_preserved() -> None:
    yaml_text = "services:\n  postgres:\n    image: pgvector/pgvector:0.8.0-pg16"
    assert normalize_content(yaml_text) == yaml_text


def test_json_preserved() -> None:
    json_text = '{"a": [1, 2],\n "b": {"c": 3}}'
    assert normalize_content(json_text) == json_text


def test_dockerfile_structure_preserved() -> None:
    dockerfile = "FROM python:3.12-slim\nWORKDIR /app\nRUN pip install ."
    assert normalize_content(dockerfile) == dockerfile


def test_fenced_code_internal_formatting_preserved() -> None:
    text = "```python\nasync def main():\n    await foo()\n```\n"
    result = normalize_content(text)
    assert "    await foo()" in result


def test_markdown_headings_preserved() -> None:
    text = "# Title\n\n## Section\n\nBody."
    assert normalize_content(text) == text


def test_whitespace_only_becomes_empty() -> None:
    assert normalize_content("   \n\n  ") == ""


def test_fenced_code_block_trailing_spaces_preserved() -> None:
    text = "```\nkeep   \n    indent\n\n\nblank lines  \n```"
    assert normalize_content(text) == text


def test_fenced_code_block_blank_lines_preserved() -> None:
    text = "```yaml\nkey: 1\n\n\nkey2: 2\n```"
    assert normalize_content(text) == text


def test_prose_outside_fence_still_collapses() -> None:
    text = "before\n\n\n\n```\ncode\n```\n\n\n\nafter"
    result = normalize_content(text)
    assert result == "before\n\n```\ncode\n```\n\nafter"


def test_tilde_fence_preserved() -> None:
    text = "~~~\n  spaced   \n~~~"
    assert normalize_content(text) == text
