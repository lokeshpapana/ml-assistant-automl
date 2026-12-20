"""Small process-local usage guard for the unauthenticated workspace chat."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone

from backend.config import settings


class LLMRateLimitExceeded(Exception):
    def __init__(self, retry_after: int):
        self.retry_after = max(1, int(retry_after))
        super().__init__("LLM request limit reached")


class LLMUsageGuard:
    """Bound per-session/IP chat load; use shared storage for multi-worker deployments."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._daily: dict[tuple[str, str], int] = defaultdict(int)

    @staticmethod
    def key(client_host: str | None, session_id: str | None, project_id: str | None) -> str:
        # Prefer the connection address so an anonymous caller cannot reset its
        # allowance simply by inventing another session/project ID.
        identity = client_host or "|".join((session_id or "", project_id or "", "anonymous"))
        return hashlib.sha256(identity.encode("utf-8", errors="replace")).hexdigest()[:32]

    def check(self, identity: str, now: float | None = None) -> None:
        instant = time.time() if now is None else now
        window = max(1, int(settings.llm_rate_limit_window_seconds))
        per_window = max(1, int(settings.llm_rate_limit_requests))
        daily_limit = max(1, int(settings.llm_rate_limit_daily))
        day_key = datetime.fromtimestamp(instant, timezone.utc).date().isoformat()
        cutoff = instant - window
        with self._lock:
            events = self._events[identity]
            while events and events[0] <= cutoff:
                events.popleft()
            if self._daily[(identity, day_key)] >= daily_limit:
                raise LLMRateLimitExceeded(60)
            if len(events) >= per_window:
                raise LLMRateLimitExceeded(max(1, int(events[0] + window - instant)))
            events.append(instant)
            self._daily[(identity, day_key)] += 1

            # Keep memory bounded by dropping expired windows and older days.
            if len(self._events) > 10_000:
                for old_key, old_events in list(self._events.items()):
                    while old_events and old_events[0] <= cutoff:
                        old_events.popleft()
                    if not old_events:
                        self._events.pop(old_key, None)
            if len(self._daily) > 20_000:
                for old_key in list(self._daily):
                    if old_key[1] != day_key:
                        self._daily.pop(old_key, None)


llm_usage_guard = LLMUsageGuard()
