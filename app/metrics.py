"""Tiny in-process metrics + per-session correlation ids for observability."""

from __future__ import annotations

import threading
import uuid


def new_session_id() -> str:
    return uuid.uuid4().hex[:12]


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, int] = {}

    def incr(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + amount

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counters)
