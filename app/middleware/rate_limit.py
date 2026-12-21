"""Rate-limiting setup using slowapi.

Rates are configured via settings and applied per-client IP. The limiter is
created once at import time and injected into individual route handlers via
decorators. A 429 response with Retry-After is returned when the limit is hit.
"""

from __future__ import annotations

from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
