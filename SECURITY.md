# Security Policy

## Supported versions

DocuMesh is under active development; only the latest `main` is supported with
security fixes.

## Reporting a vulnerability

Please **do not** open a public issue for security problems. Instead, report them
privately to the maintainer (see the repository's contact information) with:

- a description of the issue and its impact,
- steps to reproduce,
- affected version / commit.

You will get an acknowledgement, and we will coordinate a fix and disclosure
timeline.

## Handling secrets

This project is designed to run with **no secrets** for its defaults (the `fake`
embedding/rerank/LLM providers). Real provider keys are supplied only through the
environment:

- Never commit `.env`, `.env.production`, or any file containing real keys.
- Only `.env.example` and `.env.production.example` (placeholders) are tracked.
- CI runs secret scanning (`detect-secrets`); a baseline lives in
  `.secrets.baseline`.

If you believe a secret was committed, rotate it immediately and open a private
report.

## Production checklist

When deploying, the application enforces several safeguards at boot (see
`app/core/config.py`):

- `APP_ENV=production` disables `/docs` and `/redoc`.
- A default `POSTGRES_PASSWORD` is rejected.
- `CORS_ALLOW_ORIGINS` must be an explicit allowlist.
- Error responses never include provider/SQL/stack details; only safe,
  class-level messages are serialized.
- Retrieved document text is treated as untrusted data in the prompt (see the
  prompt-injection notes in the README).

Use `docker-compose.prod.yml` and `.env.production.example` as the starting point,
and keep the database port unexposed to the host.
