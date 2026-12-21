"""Offline RAG evaluation driver (Step 10).

Runs a labeled query set through the real hybrid_rerank pipeline against the
configured database and prints retrieval + citation metrics.

    docker compose exec api python scripts/evaluate_rag.py queries.json --k 5
    docker compose exec api python scripts/evaluate_rag.py queries.json --answers

Query-set format (JSON list):

    [
      {"query": "How does JWT validation work?",
       "expected_document_ids": [1, 2],
       "expected_answer_terms": ["signature", "expiry"]}
    ]

``--answers`` additionally runs the full retrieve→answer flow (using the
configured LLM provider — ``fake`` by default) and scores citations. Without it
only retrieval is scored, so no LLM/key is needed.

With the default ``fake`` providers the numbers are a *regression signal* (did a
code change alter ranking?), not a measure of real-world accuracy.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import get_settings  # noqa: E402
from app.db.repositories import ChunkRepository  # noqa: E402
from app.db.session import create_engine, create_session_factory  # noqa: E402
from app.embeddings.factory import create_embedding_provider  # noqa: E402
from app.embeddings.service import EmbeddingService  # noqa: E402
from app.evaluation.metrics import (  # noqa: E402
    EvalQuery,
    format_answer_report,
    format_retrieval_report,
    score_answers,
    score_retrieval,
)
from app.llm.factory import create_llm_provider  # noqa: E402
from app.llm.service import LLMService  # noqa: E402
from app.rag.service import RagAnswerService  # noqa: E402
from app.rerankers.factory import create_reranker  # noqa: E402
from app.search.schemas import SearchRequest  # noqa: E402
from app.search.service import HYBRID_RERANK, build_search_service  # noqa: E402


def _load_queries(path: Path) -> list[EvalQuery]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalQuery(
            query=item["query"],
            expected_document_ids=set(item.get("expected_document_ids", [])),
            expected_answer_terms=tuple(item.get("expected_answer_terms", [])),
        )
        for item in raw
    ]


async def evaluate(
    queries: list[EvalQuery], *, k: int, with_answers: bool
) -> tuple[str, str | None]:
    settings = get_settings()
    engine = create_engine()
    factory = create_session_factory(engine)
    try:
        async with factory() as session:
            embedder = EmbeddingService(
                create_embedding_provider(settings),
                batch_size=settings.EMBEDDING_BATCH_SIZE,
            )
            reranker = create_reranker(settings)
            service = build_search_service(
                chunks=ChunkRepository(session),
                embedder=embedder,
                mode=HYBRID_RERANK,
                reranker=reranker,
            )

            ranked: dict[str, list[int]] = {}
            answers: dict[str, tuple[str, list[str]]] = {}
            rag = (
                RagAnswerService(llm_service=LLMService(create_llm_provider(settings)))
                if with_answers
                else None
            )

            for example in queries:
                response = await service.search(
                    SearchRequest(query=example.query, top_k=k, mode=HYBRID_RERANK)
                )
                ranked[example.query] = [r.document_id for r in response.results]
                if rag is not None:
                    result = await rag.answer(example.query, response.results)
                    labels = [s.label for s in result.sources]
                    answers[example.query] = (result.answer, labels)
    finally:
        await engine.dispose()

    retrieval_text = format_retrieval_report(
        score_retrieval(queries, ranked, k=k)
    )
    answer_text = None
    if with_answers:
        answer_text = format_answer_report(
            score_answers(
                queries,
                answers,
                strip_fabricated=settings.CITATION_STRIP_FABRICATED,
            )
        )
    return retrieval_text, answer_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval/citations.")
    parser.add_argument("queries", type=Path, help="path to a JSON query set")
    parser.add_argument("--k", type=int, default=5, help="top-k to score (default 5)")
    parser.add_argument(
        "--answers",
        action="store_true",
        help="also run the full answer flow and score citations (uses the LLM)",
    )
    args = parser.parse_args()

    queries = _load_queries(args.queries)
    retrieval_text, answer_text = asyncio.run(
        evaluate(queries, k=args.k, with_answers=args.answers)
    )
    print(retrieval_text)
    if answer_text is not None:
        print(answer_text)


if __name__ == "__main__":
    main()
