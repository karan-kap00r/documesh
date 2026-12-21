"""Request correlation ID middleware using contextvars (async-safe).

Pure ASGI implementation — does not use BaseHTTPMiddleware, so it:
  - never buffers the response body in memory,
  - does not interfere with StreamingResponse / SSE,
  - does not break BackgroundTasks.
"""

from __future__ import annotations

import re
import time
import uuid
from contextvars import ContextVar

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send

request_id_var: ContextVar[str] = ContextVar("request_id", default="")

logger = structlog.get_logger(__name__)

# Reasonably strict: hex/hyphen uuid-ish tokens, 8-64 chars.
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9-]{8,64}$")


def get_request_id() -> str:
    return request_id_var.get()


class RequestContextMiddleware:
    """Assigns a request ID per request, propagates it to logs and responses.

    Pure ASGI: wraps ``receive``/``send`` without buffering.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        # Extract or generate request ID.
        headers = dict(scope.get("headers", []))
        incoming = headers.get(b"x-request-id", b"").decode("latin-1")
        request_id = incoming if _REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex

        # Store in scope for Starlette's request.state compatibility.
        scope.setdefault("state", {})
        scope["state"]["request_id"] = request_id

        token = request_id_var.set(request_id)
        structlog.contextvars.bind_contextvars(request_id=request_id)

        start = time.perf_counter()
        status_code: int | None = None

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message.get("status")
                # Inject X-Request-ID into response headers.
                raw_headers: list[tuple[bytes, bytes]] = list(
                    message.get("headers", [])
                )
                raw_headers.append((b"x-request-id", request_id.encode("latin-1")))
                message = {**message, "headers": raw_headers}
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            if scope["type"] == "http":
                logger.info(
                    "http_request",
                    method=scope.get("method"),
                    path=scope.get("path"),
                    status_code=status_code,
                    duration_ms=duration_ms,
                )
            structlog.contextvars.unbind_contextvars("request_id")
            request_id_var.reset(token)
