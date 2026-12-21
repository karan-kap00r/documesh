"""RAG package: context assembly + prompt construction (Step 8).

No LLM calls live here — this layer turns reranked chunks into a deterministic,
bounded context and a provider-neutral prompt ready for a future generation step.
"""

from app.rag.context_builder import ContextBuilder
from app.rag.prompt_builder import PromptBuilder
from app.rag.schemas import (
    AnswerResponse,
    AnswerSource,
    AssembledContext,
    ContextSource,
    PromptPayload,
)
from app.rag.service import RagAnswer, RagAnswerService, RagContextResult, RagContextService

__all__ = [
    "AnswerResponse",
    "AnswerSource",
    "AssembledContext",
    "ContextBuilder",
    "ContextSource",
    "PromptBuilder",
    "PromptPayload",
    "RagAnswer",
    "RagAnswerService",
    "RagContextResult",
    "RagContextService",
]
