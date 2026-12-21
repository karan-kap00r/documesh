"""RAG context service (Step 8): retrieval results → context → prompt.

Ties the pieces together without any LLM:

    (search results from hybrid_rerank)
        → ContextBuilder  → AssembledContext
        → PromptBuilder   → PromptPayload

This is intentionally a *service*, not a router, so the same flow can be reused by
a future answer endpoint. It performs **no** generation: it only assembles a
deterministic, ready-to-send structure.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import structlog

from app.core.config import get_settings
from app.llm.base import Message, TokenUsage
from app.llm.service import LLMService
from app.rag.citations import CitationReport, validate_citations
from app.rag.context_builder import ContextBuilder
from app.rag.prompt_builder import PromptBuilder
from app.rag.schemas import AssembledContext, ContextSource, PromptPayload
from app.search.schemas import SearchResultItem

logger = structlog.get_logger(__name__)


class RagContextResult:
    """Container for the assembled context and its prompt (plain, not a model)."""

    __slots__ = ("context", "prompt")

    def __init__(self, context: AssembledContext, prompt: PromptPayload) -> None:
        self.context = context
        self.prompt = prompt

    def to_dict(self) -> dict[str, Any]:
        return {
            "sources": [s.model_dump() for s in self.context.sources],
            "context": self.context.model_dump(),
            "prompt": self.prompt.model_dump(),
        }


class RagContextService:
    def __init__(
        self,
        *,
        context_builder: ContextBuilder | None = None,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:
        self.context_builder = context_builder or ContextBuilder()
        self.prompt_builder = prompt_builder or PromptBuilder()

    def build(
        self,
        query: str,
        results: list[SearchResultItem],
    ) -> RagContextResult:
        """Build bounded context and a prompt from already-reranked results.

        The caller supplies the reranked results (typically ``hybrid_rerank``
        output). No retrieval, embedding or LLM call happens here — this stage is
        pure, deterministic assembly, which keeps it easy to test and safe to run
        without credentials.
        """
        context = self.context_builder.build(results)
        prompt = self.prompt_builder.build(query, context)

        logger.info(
            "rag_context_completed",
            retrieved_count=len(results),
            selected_context_count=len(context.sources),
            dropped_count=context.dropped_count,
            deduplicated_count=context.deduplicated_count,
            context_size=context.context_characters,
        )
        return RagContextResult(context=context, prompt=prompt)


@dataclass(frozen=True, slots=True)
class RagAnswer:
    """Result of the full retrieve → rerank → context → prompt → LLM flow."""

    answer: str
    sources: list[ContextSource]
    provider: str
    model: str
    insufficient_context: bool
    usage: TokenUsage
    #: Citation validation outcome (valid vs fabricated ``[Sn]`` references).
    citations: CitationReport
    prompt_version: str = "v1"


@dataclass(frozen=True, slots=True)
class PreparedStream:
    """Context + prompt prepared for streaming, plus the citation outcome.

    Returned by :meth:`RagAnswerService.prepare_stream` so the SSE endpoint can
    emit the context sources *first* (a ``sources`` event) and only then stream
    the generated text. When ``insufficient_context`` is True, ``text`` holds the
    deterministic message and ``source_iter`` is ``None`` (no LLM call).
    """

    sources: list[ContextSource]
    provider: str
    model: str
    prompt_version: str
    insufficient_context: bool
    #: Async iterator of text chunks from the LLM, or None when the LLM is skipped.
    token_iter: AsyncIterator[str] | None
    #: Deterministic answer text when the LLM is skipped (insufficient context).
    fallback_text: str | None = None


class RagAnswerService:
    """Orchestrates the complete grounded-answer flow (Step 9).

    Responsibilities:
      1. (caller supplies) query validation + retrieval + rerank results
      2. assemble bounded context (ContextBuilder)
      3. build prompt (PromptBuilder)
      4. if there is **no usable context**, return a deterministic
         insufficient-context answer WITHOUT calling the LLM
      5. otherwise call the LLM service and return the grounded answer

    Retrieval itself is owned by :class:`HybridRerankSearchService`; this service
    never re-implements retrieval. It operates on application-level results only,
    so no DB transaction is held while the provider is generating.
    """

    def __init__(
        self,
        *,
        llm_service: LLMService,
        context_builder: ContextBuilder | None = None,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:
        self.llm = llm_service
        self.context_builder = context_builder or ContextBuilder()
        self.prompt_builder = prompt_builder or PromptBuilder()

    async def answer(
        self,
        query: str,
        results: list[SearchResultItem],
    ) -> RagAnswer:
        settings = get_settings()
        context = self.context_builder.build(results)
        prompt = self.prompt_builder.build(query, context)

        # --- insufficient context: never call the LLM, never fabricate. -------
        if context.is_empty:
            logger.info(
                "rag_insufficient_context",
                retrieved_count=len(results),
                context_chunk_count=0,
                insufficient_context=True,
            )
            return RagAnswer(
                answer=settings.LLM_INSUFFICIENT_CONTEXT_MESSAGE,
                sources=[],
                provider=self.llm.provider.name,
                model=self.llm.provider.model,
                insufficient_context=True,
                usage=TokenUsage(),
                citations=CitationReport(sanitized_text=settings.LLM_INSUFFICIENT_CONTEXT_MESSAGE),
                prompt_version=prompt.prompt_version,
            )

        # --- generation (no DB transaction held here) -------------------------
        messages = self._to_messages(prompt)
        generated = await self.llm.generate(messages)

        # --- citation validation: never trust fabricated [Sn] -----------------
        citations = validate_citations(
            generated.text,
            prompt.source_labels,
            strip_fabricated=settings.CITATION_STRIP_FABRICATED,
        )
        if not citations.is_valid and not settings.CITATION_STRIP_FABRICATED:
            # Reject rather than silently keep a citation to a nonexistent source.
            from app.llm.base import LLMResponseError

            raise LLMResponseError("Answer referenced sources that were not provided.")

        logger.info(
            "rag_answer_completed",
            retrieved_count=len(results),
            context_chunk_count=len(context.sources),
            llm_provider=generated.provider,
            llm_model=generated.model,
            output_length=len(generated.text),
            citation_count=len(citations.valid),
            citation_violations=len(citations.fabricated),
            insufficient_context=False,
        )
        return RagAnswer(
            answer=citations.sanitized_text,
            sources=context.sources,
            provider=generated.provider,
            model=generated.model,
            insufficient_context=False,
            usage=generated.usage,
            citations=citations,
            prompt_version=prompt.prompt_version,
        )

    def prepare_stream(
        self,
        query: str,
        results: list[SearchResultItem],
    ) -> PreparedStream:
        """Build context + prompt and prepare a token iterator (no LLM call yet).

        Splitting preparation from iteration lets the SSE endpoint send the source
        metadata event before the first token arrives, so the client can render
        provenance while text is still generating. When the context is empty the
        LLM is never touched and ``fallback_text`` is the deterministic message.
        """
        settings = get_settings()
        context = self.context_builder.build(results)
        prompt = self.prompt_builder.build(query, context)

        if context.is_empty:
            logger.info(
                "rag_insufficient_context",
                retrieved_count=len(results),
                context_chunk_count=0,
                insufficient_context=True,
                streamed=True,
            )
            return PreparedStream(
                sources=[],
                provider=self.llm.provider.name,
                model=self.llm.provider.model,
                prompt_version=prompt.prompt_version,
                insufficient_context=True,
                token_iter=None,
                fallback_text=settings.LLM_INSUFFICIENT_CONTEXT_MESSAGE,
            )

        messages = self._to_messages(prompt)
        return PreparedStream(
            sources=context.sources,
            provider=self.llm.provider.name,
            model=self.llm.provider.model,
            prompt_version=prompt.prompt_version,
            insufficient_context=False,
            token_iter=self.llm.stream(messages),
        )

    def finalize_stream(
        self,
        full_text: str,
        supplied_labels: list[str],
    ) -> CitationReport:
        """Validate citations on the *complete* streamed answer.

        Citation labels can straddle chunk boundaries (``[S`` then ``1]``), so
        validation only happens once the full text is known — never per chunk.
        """
        settings = get_settings()
        citations = validate_citations(
            full_text,
            supplied_labels,
            strip_fabricated=settings.CITATION_STRIP_FABRICATED,
        )
        logger.info(
            "rag_stream_finalized",
            output_length=len(full_text),
            citation_count=len(citations.valid),
            citation_violations=len(citations.fabricated),
        )
        return citations

    @staticmethod
    def _to_messages(prompt: PromptPayload) -> list[Message]:
        """Adapt the prompt payload into provider-neutral messages.

        Centralizing the conversion here keeps the LLM service independent of the
        prompt module (and avoids an import cycle between the two packages).
        """
        messages: list[Message] = []
        for raw in prompt.messages:
            role = raw.get("role")
            if role not in ("system", "user", "assistant"):
                continue
            messages.append(Message(role=role, content=raw["content"]))  # type: ignore[arg-type]
        return messages
