"""ASGI middleware that rejects oversized request bodies early.

Checks the ``content-length`` header when present and returns 413 before reading
any bytes. For chunked-transfer requests (no content-length) the middleware
counts bytes as they arrive and aborts mid-stream once the limit is exceeded.

This prevents an attacker from forcing the server to buffer arbitrarily large
payloads into memory before the application-level validation runs.
"""

from __future__ import annotations

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class BodyLimitMiddleware:
    """Pure ASGI middleware — no BaseHTTPMiddleware, no response buffering."""

    def __init__(self, app: ASGIApp, *, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Fast path: if content-length header declares an oversized body, reject
        # immediately without reading a single byte.
        request = Request(scope)
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > self.max_bytes:
                    response = JSONResponse(
                        status_code=413,
                        content={
                            "error": {
                                "code": "REQUEST_TOO_LARGE",
                                "message": (
                                    f"Request body exceeds the {self.max_bytes} byte limit."
                                ),
                            }
                        },
                    )
                    await response(scope, receive, send)
                    return
            except ValueError:
                pass  # malformed content-length; let the framework handle it

        # Slow path: wrap `receive` to count bytes for chunked/streaming bodies.
        bytes_received = 0
        body_rejected = False

        async def counting_receive() -> Message:
            nonlocal bytes_received, body_rejected
            message = await receive()
            if message["type"] == "http.request":
                body = message.get("body", b"")
                bytes_received += len(body)
                if bytes_received > self.max_bytes:
                    body_rejected = True
                    # Return an empty body so the framework does not see partial
                    # data, and let the response below handle the rejection.
                    return {"type": "http.request", "body": b"", "more_body": False}
            return message

        # We cannot send 413 mid-stream once the app has started responding, so
        # the counting_receive trick only works for pre-response body reads.
        # In practice all document/query endpoints read the full body before
        # responding, so this covers the attack surface.
        async def guarded_send(message: Message) -> None:
            if body_rejected and message["type"] == "http.response.start":
                response = JSONResponse(
                    status_code=413,
                    content={
                        "error": {
                            "code": "REQUEST_TOO_LARGE",
                            "message": (
                                f"Request body exceeds the {self.max_bytes} byte limit."
                            ),
                        }
                    },
                )
                await response(scope, receive, send)
                return
            await send(message)

        await self.app(scope, counting_receive, guarded_send)
