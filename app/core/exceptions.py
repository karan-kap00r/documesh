"""Application error model and centralized exception handlers."""

from __future__ import annotations

from contextlib import suppress
from typing import Any

import structlog
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = structlog.get_logger(__name__)


class DocuMeshError(Exception):
    """Base class for all DocuMesh application errors."""

    code: str = "APPLICATION_ERROR"
    message: str = "An unexpected application error occurred."
    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR

    def __init__(self, message: str | None = None, *, code: str | None = None) -> None:
        if message is not None:
            self.message = message
        if code is not None:
            self.code = code
        super().__init__(self.message)


class DatabaseUnavailableError(DocuMeshError):
    code = "DATABASE_UNAVAILABLE"
    message = "Database is temporarily unavailable."
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE


class NotFoundError(DocuMeshError):
    code = "NOT_FOUND"
    message = "Resource not found."
    status_code = status.HTTP_404_NOT_FOUND


class ConflictError(DocuMeshError):
    code = "CONFLICT"
    message = "Request conflicts with current state."
    status_code = status.HTTP_409_CONFLICT


class ValidationError(DocuMeshError):
    code = "VALIDATION_ERROR"
    message = "Request validation failed."
    status_code = status.HTTP_422_UNPROCESSABLE_ENTITY


class PayloadTooLargeError(DocuMeshError):
    code = "DOCUMENT_TOO_LARGE"
    message = "Document content exceeds the configured size limit."
    status_code = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE


def _error_payload(request: Request, code: str, message: str) -> dict[str, Any]:
    request_id = getattr(request.state, "request_id", None)
    return {
        "error": {
            "code": code,
            "message": message,
            "request_id": request_id,
        }
    }


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "")


async def documesh_error_handler(request: Request, exc: DocuMeshError) -> JSONResponse:
    if exc.status_code >= 500:
        logger.exception("application_error", code=exc.code, request_id=_request_id(request))
    return JSONResponse(
        status_code=exc.status_code,
        content=_error_payload(request, exc.code, exc.message),
    )


async def http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return JSONResponse(
        status_code=exc.status_code,
        content=_error_payload(request, "HTTP_ERROR", detail),
    )


async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=_error_payload(request, "VALIDATION_ERROR", "Invalid request payload."),
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Log the real error server-side; never leak internals to the client."""
    with suppress(Exception):
        logger.exception("unhandled_exception", request_id=_request_id(request))
    payload = _error_payload(
        request, "INTERNAL_SERVER_ERROR", "An unexpected error occurred."
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=payload,
    )


def register_exception_handlers(app: FastAPI) -> None:
    # Starlette's typing expects handlers keyed by `type[Exception]` with a
    # loose callable signature; the runtime contract is satisfied by our
    # handlers, so narrowing here is a legitimate cast, not a suppression.
    handlers: dict[type[Exception], Any] = {
        DocuMeshError: documesh_error_handler,
        StarletteHTTPException: http_exception_handler,
        RequestValidationError: validation_exception_handler,
        Exception: unhandled_exception_handler,
    }
    for exc_class, handler in handlers.items():
        app.add_exception_handler(exc_class, handler)
