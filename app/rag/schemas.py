"""Context assembly models (Step 8).

These are the deterministic, LLM-free structures produced between retrieval and
(not-yet-implemented) answer generation:

    SearchResultItem[]  →  AssembledContext  →  PromptPayload

Everything here is pure data with stable ordering and stable source labels, so the
same retrieval results always assemble into the same context and prompt.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ContextSource(BaseModel):
    """One chunk selected into the context window, with safe provenance.

    Deliberately excludes internal DB-only fields (raw vectors, embedding
    metadata, timestamps). ``label`` is the deterministic ``S1``/``S2``/… handle a
    future citation step will reference; it is assigned by the builder, not the
    retrieval layer, and reflects final context order (rank 1 → ``S1``).
    """

    label: str = Field(description="Deterministic source label, e.g. 'S1'.")
    rank: int = Field(description="1-based position in the assembled context.")
    chunk_id: int
    document_id: int
    document_version_id: int
    content: str
    #: Retrieval/rerank score for this chunk (higher is better). Retained for
    #: ordering/debugging but never rendered into the prompt text.
    score: float
    #: Optional safe provenance for citation / navigation.
    document_title: str | None = None
    document_source_uri: str | None = None
    section_title: str | None = None
    heading_path: list[str] | None = None
    chunk_index: int | None = None


class AssembledContext(BaseModel):
    """The bounded, deduplicated context built from reranked chunks."""

    sources: list[ContextSource]
    #: Character count of the concatenated source content (budget accounting).
    context_characters: int
    #: Number of candidates dropped by the budget (rank limit or char limit).
    dropped_count: int
    #: Number of candidates removed as duplicates (by id or content).
    deduplicated_count: int

    @property
    def is_empty(self) -> bool:
        return not self.sources


class PromptPayload(BaseModel):
    """A provider-neutral chat prompt ready for a future LLM call.

    ``messages`` is an OpenAI-style role/content list so it maps cleanly onto any
    chat completion API. ``system`` and ``user`` are also exposed separately for
    providers that prefer the two-field form. No provider-specific templating is
    baked in.
    """

    system: str
    user: str
    messages: list[dict[str, str]]
    #: The source labels included in this prompt, in order (for citation mapping).
    source_labels: list[str]
    #: Character length of the rendered context block (for budgeting/telemetry).
    context_characters: int
    #: Prompt template version identifier (reproducibility / evaluation).
    prompt_version: str = "v1"


class AnswerSource(BaseModel):
    """Provenance for one source supplied to the model (Step 9/10).

    These are the sources placed in the prompt's context. ``cited`` and
    ``citation_valid`` reflect whether the model's answer actually referenced
    this source and whether any fabricated references were found.
    """

    source_id: str = Field(description="Deterministic label, e.g. 'S1'.")
    chunk_id: int
    document_id: int
    document_version_id: int
    document_title: str | None = None
    section_title: str | None = None
    #: Whether the model's answer referenced this source.
    cited: bool = False


class AnswerResponse(BaseModel):
    """A grounded answer plus the context sources that were supplied to the model."""

    answer: str
    sources: list[AnswerSource]
    mode: str = "hybrid_rerank"
    provider: str
    model: str
    #: True when no usable context existed and the deterministic fallback was used
    #: (the LLM was not called).
    insufficient_context: bool = False
    #: Normalized token usage when the provider exposed it.
    usage: dict[str, int | None] | None = None
    #: Labels the answer referenced that were NOT in the supplied context, and
    #: were therefore stripped. Empty when the answer is fully valid.
    citation_violations: list[str] = Field(default_factory=list)
    #: Prompt template version used (reproducibility).
    prompt_version: str = "v1"
