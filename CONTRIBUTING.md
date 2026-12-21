# Contributing to DocuMesh

Thanks for your interest. This document explains how to set up a development
environment and the expectations for changes.

## Development setup

Everything runs in Docker; Python, PostgreSQL and pgvector do not need to be on
the host.

```bash
git clone <your-fork-url> documesh
cd documesh
cp .env.example .env          # local defaults; no secrets required
docker compose up --build
```

The API applies migrations on start and the worker waits for the API to be
healthy, so a clean `up --build` yields a usable stack:

```bash
curl localhost:8000/health    # {"status":"ok",...}
curl localhost:8000/ready     # {"status":"ready",...}
```

## Before you open a pull request

Run the same gates as CI, inside the container:

```bash
docker compose exec api pytest -q
docker compose exec api ruff check app tests scripts
docker compose exec api mypy app
```

All three must pass. The suite uses deterministic `fake` providers — no API keys,
no network.

Optionally install the local hooks so these run on every commit:

```bash
pip install pre-commit
pre-commit install
```

## Guidelines

- **Keep layering intact.** Routers stay thin; orchestration lives in services;
  provider SDK/HTTP code lives only in its concrete provider class. Don't call a
  provider SDK from a router, repository or the search service.
- **No silent degradation.** Documented, observable fallbacks are fine; silent
  ones are not. Prefer failing fast on misconfiguration.
- **Determinism.** Tests and defaults must not depend on randomness, network or
  credentials.
- **One change, one concern.** Small, focused pull requests review faster.
- **Update the docs.** If you change behaviour or configuration, update the
  README and `GUIDE.md` in the same PR.

## Adding a provider

Providers are plain protocols:

- Embeddings → `app/embeddings/base.py`
- Reranking → `app/rerankers/base.py`
- LLM → `app/llm/base.py`

Implement the protocol, register it in the matching `factory.py`, and add tests
using a fake HTTP transport (see `tests/unit/test_llm.py` for the pattern).

## Reporting bugs

Open an issue with a minimal reproduction: the request, the response or error
code, and the relevant log lines (they are structured JSON). Never paste real API
keys or secrets into an issue.

## License

By contributing you agree that your contributions are licensed under the
[MIT License](LICENSE).
