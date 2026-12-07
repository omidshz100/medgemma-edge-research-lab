"""Private tunnel credential; never expose or log the header value."""

from __future__ import annotations

import hmac
import re
import stat
from pathlib import Path

from starlette.responses import JSONResponse

HEADER_PATTERN = re.compile(rb"Bearer [A-Za-z0-9_-]{43,}")


def read_tunnel_header(path: Path) -> bytes:
    """The file contains the complete Authorization header, not an API key."""
    with path.open("rb") as handle:
        import os

        mode = os.fstat(handle.fileno()).st_mode
        if not stat.S_ISREG(mode) or stat.S_IMODE(mode) & 0o077:
            raise ValueError("Tunnel credential must be a private regular file (mode 600).")
        value = handle.read(4096)
    if not HEADER_PATTERN.fullmatch(value):
        raise ValueError("Invalid tunnel credential file; generate a new private bearer header.")
    return value


class StaticBearerMiddleware:
    """Authenticate all HTTP routes except the existing non-sensitive health check."""

    def __init__(self, app, authorization: bytes):
        if not HEADER_PATTERN.fullmatch(authorization):
            raise ValueError("Invalid tunnel credential.")
        self.app = app
        self.authorization = authorization

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and not (scope["path"] == "/health" and scope["method"] == "GET"):
            values = [value for key, value in scope["headers"] if key.lower() == b"authorization"]
            if len(values) != 1 or not hmac.compare_digest(values[0], self.authorization):
                response = JSONResponse({"error": "invalid_token"}, status_code=401, headers={"WWW-Authenticate": "Bearer"})
                await response(scope, receive, send)
                return
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        await self.app(scope, receive, send)
