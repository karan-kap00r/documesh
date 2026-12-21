"""Conservative, fence-aware content normalization.

Technical documentation contains semantically meaningful whitespace
(Python indentation, YAML, Dockerfiles, JSON, shell scripts). Rules:

- CRLF/CR are normalized to LF (line endings are not content).
- Outside fenced code blocks: trailing spaces/tabs are stripped and runs of
  blank lines are collapsed to a single blank line.
- **Inside fenced code blocks nothing is altered** — not indentation, not
  trailing spaces, not blank lines. Code blocks are copied verbatim.
- Leading/trailing blank lines are trimmed at document boundaries only.

Leading indentation outside code blocks is never touched.
"""

from __future__ import annotations

import re

_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")


def _fence_marker(line: str) -> str | None:
    """Return the fence character run ('```' / '~~~~') if this line opens a fence."""
    match = _FENCE_RE.match(line)
    return match.group(1) if match else None


def normalize_content(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")

    out: list[str] = []
    fence: str | None = None
    blank_run = 0

    for line in text.split("\n"):
        marker = _fence_marker(line)

        if fence is not None:
            # Inside a code fence: preserve verbatim.
            out.append(line)
            if marker is not None and marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
            continue

        if marker is not None:
            # Opening fence: preserve verbatim, enter code mode.
            out.append(line)
            fence = marker
            blank_run = 0
            continue

        stripped = line.rstrip(" \t")
        if stripped == "":
            blank_run += 1
            if blank_run <= 1:
                out.append("")
        else:
            blank_run = 0
            out.append(stripped)

    # Trim blank lines at document boundaries (never inside a fence, which is
    # at least closed by the trailing fence line if present).
    while out and out[0].strip() == "":
        out.pop(0)
    while out and out[-1].strip() == "":
        out.pop()

    return "\n".join(out)
