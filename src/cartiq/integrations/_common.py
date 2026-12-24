"""Error payloads shared by agent integrations."""

from typing import Any

from cartiq import CartIQError


def error_payload(exc: CartIQError) -> dict[str, Any]:
    """Preserve retry guidance and optional diagnostics for the calling agent."""
    error: dict[str, Any] = {
        "code": exc.code,
        "message": exc.message,
        "retry": exc.retry,
    }
    if exc.retry_after is not None:
        error["retry_after"] = exc.retry_after
    if exc.request_id is not None:
        error["request_id"] = exc.request_id
    return {"error": error}
