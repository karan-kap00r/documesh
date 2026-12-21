"""Request correlation ID middleware using contextvars (async-safe)."""

from __future__ import annotations

import re
import time
import uuid
from contextvars import ContextVar
from typing import Any

import structlog
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

request_id_var: ContextVar[str] = ContextVar("request_id", default="")

logger = structlog.get_logger(__name__)

# Reasonably strict: hex/hyphen uuid-ish tokens, 8-64 chars.
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9-]{8,64}$")


def get_request_id() -> str:
    return request_id_var.get()


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assigns a request ID per request, propagates it to logs and responses."""

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        incoming = request.headers.get("X-Request-ID", "")
        request_id = incoming if _REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex

        request.state.request_id = request_id
        token = request_id_var.set(request_id)
        structlog.contextvars.bind_contextvars(request_id=request_id)

        start = time.perf_counter()
        response: Response | None = None
        try:
            response = await call_next(request)
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.info(
                "http_request",
                method=request.method,
                path=request.url.path,
                status_code=None if response is None else getattr(response, "status_code", None),
                duration_ms=duration_ms,
            )
            structlog.contextvars.unbind_contextvars("request_id")

        if response is not None:
            response.headers["X-Request-ID"] = request_id
        request_id_var.reset(token)
        return response
