"""Seed a small set of sample technical documents.

Idempotent: re-running does not create duplicate versions because the
ingestion service treats identical normalized content as a duplicate.

Usage:
    docker compose exec api python scripts/seed_documents.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Make `app` importable when run as a script (`python scripts/seed_documents.py`).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import structlog  # noqa: E402

from app.db.session import create_engine, create_session_factory  # noqa: E402
from app.ingestion.service import IngestionService  # noqa: E402

logger = structlog.get_logger(__name__)

SAMPLES = [
    {
        "title": "Python Asyncio Tasks",
        "slug": "python-asyncio-tasks",
        "technology": "python",
        "document_type": "DOCUMENTATION",
        "source_type": "MANUAL",
        "source_uri": "https://docs.python.org/3/library/asyncio-task.html",
        "content_format": "markdown",
        "content": """# Coroutines and Tasks

## Creating Tasks

Tasks schedule coroutines to run concurrently on the event loop.

```python
import asyncio

async def main():
    task = asyncio.create_task(fetch_data())
    result = await task
```

## Awaiting Groups

Task groups provide structured concurrency with cancellation on error.
""",
    },
    {
        "title": "Docker Networking",
        "slug": "docker-networking",
        "technology": "docker",
        "document_type": "REFERENCE",
        "source_type": "MANUAL",
        "source_uri": "docs/docker/networking.md",
        "content_format": "markdown",
        "content": """# Docker Networking

## Bridge Networks

The default bridge network isolates containers by host. Containers on a
user-defined bridge resolve each other by service name.

```yaml
services:
  postgres:
    image: pgvector/pgvector:0.8.0-pg16
```

## Host Networking

Host mode removes network isolation between container and host.
""",
    },
    {
        "title": "Jenkins Pipeline Syntax",
        "slug": "jenkins-pipeline-syntax",
        "technology": "jenkins",
        "document_type": "GUIDE",
        "source_type": "MANUAL",
        "source_uri": None,
        "content_format": "markdown",
        "content": """# Jenkins Pipeline Syntax

## Declarative Pipelines

A declarative pipeline defines stages in a structured block.

```groovy
pipeline {
    stages {
        stage('Build') {
            steps { sh './gradlew build' }
        }
    }
}
```

## Post Conditions

Post blocks run cleanup regardless of build outcome.
""",
    },
]


async def main() -> None:
    engine = create_engine()
    session_factory = create_session_factory(engine)
    try:
        for sample in SAMPLES:
            async with session_factory() as session:
                service = IngestionService(session)
                result = await service.ingest(
                    title=sample["title"],
                    slug=sample["slug"],
                    technology=sample["technology"],
                    document_type=sample["document_type"],
                    source_type=sample["source_type"],
                    source_uri=sample["source_uri"],
                    content_format=sample["content_format"],
                    content=sample["content"],
                    metadata={},
                )
                logger.info(
                    "seed_document_processed",
                    slug=sample["slug"],
                    document_id=result.document.id,
                    duplicate=result.duplicate,
                    version_number=result.version.version_number if result.version else None,
                    chunk_count=result.chunk_count,
                )
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
