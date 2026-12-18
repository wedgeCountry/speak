"""Authentication and resource guards for the voice companion's /v1 interface.

When SPEAK_API_KEY is set, every /v1 route (HTTP and WebSocket) requires
"Authorization: Bearer <key>" (constant-time compare). Without a key, only
loopback peers are allowed and main refuses to bind a non-loopback host,
unless SPEAK_ALLOW_NO_API_KEY is enabled. /health stays open as a
dependency-free liveness probe.
"""

from __future__ import annotations

import hmac
import time
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException, Request, WebSocket
from starlette.datastructures import Headers
from starlette.requests import HTTPConnection

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "testclient"})


def is_loopback(client_host: str | None) -> bool:
    return client_host in LOOPBACK_HOSTS


def check_auth(
    headers: Headers, client_host: str | None, api_key: str | None, allow_no_key: bool = False
) -> None:
    """Raise HTTPException unless the request is authorized.

    Key configured: a matching bearer token is required (401 otherwise).
    No key: only loopback peers are allowed (403 otherwise), unless
    allow_no_key is set (SPEAK_ALLOW_NO_API_KEY).
    """
    if api_key:
        auth = headers.get("authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        if not token or not hmac.compare_digest(token, api_key):
            raise HTTPException(status_code=401, detail="invalid or missing API key")
    elif not allow_no_key and not is_loopback(client_host):
        raise HTTPException(status_code=403, detail="loopback-only without SPEAK_API_KEY")


def http_auth_dependency(api_key: str | None, allow_no_key: bool = False):
    """FastAPI dependency factory for HTTP routes."""

    def _check(request: Request) -> None:
        check_auth(
            request.headers,
            request.client.host if request.client else None,
            api_key,
            allow_no_key,
        )

    return _check


async def ws_auth_or_close(ws: WebSocket, api_key: str | None, allow_no_key: bool = False) -> bool:
    """Authorize a WebSocket before accept(). Returns False (and closes the
    handshake with 4401/4403) when unauthorized."""
    conn = HTTPConnection(ws.scope)
    client = ws.scope.get("client")
    client_host = client[0] if client else None
    try:
        check_auth(conn.headers, client_host, api_key, allow_no_key)
    except HTTPException as e:
        await ws.close(code=4401 if e.status_code == 401 else 4403)
        return False
    return True


class WsGuard:
    """Per-connection resource limits for WebSocket sessions: max duration,
    max frame size and max total bytes. check_frame() returns a violation
    reason (or None); expired becomes True past the deadline.

    Set max_seconds <= 0 for no time limit, max_bytes <= 0 for no byte limit."""

    def __init__(
        self,
        max_seconds: float,
        max_frame_bytes: int,
        max_bytes: int,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.max_frame_bytes = max_frame_bytes
        self.max_bytes = max_bytes
        self._clock = clock
        self._deadline = clock() + max_seconds if max_seconds > 0 else None
        self.received = 0

    def check_frame(self, msg: dict[str, Any]) -> str | None:
        data = msg.get("bytes")
        if data is None:
            data = msg.get("text")
        size = len(data) if isinstance(data, (bytes, str)) else 0
        if size > self.max_frame_bytes:
            return "frame too large"
        self.received += size
        if self.max_bytes > 0 and self.received > self.max_bytes:
            return "session too large"
        return None

    @property
    def expired(self) -> bool:
        return self._deadline is not None and self._clock() > self._deadline
