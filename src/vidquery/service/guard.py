"""Abuse and cost guardrails: per-IP token buckets and a durable daily cap on agent calls."""

from __future__ import annotations

import datetime as dt
import json
import logging
import threading
import time
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass
class _Bucket:
    tokens: float
    updated: float


class RateLimiter:
    """Token bucket per (key, client). ``per_minute`` requests refill evenly; bursts up to
    ``burst`` (default: the per-minute rate). In memory, so per instance (max 2 instances)."""

    def __init__(
        self, per_minute: int, burst: int | None = None, max_clients: int = 10_000
    ) -> None:
        self.rate = per_minute / 60.0
        self.capacity = float(burst if burst is not None else per_minute)
        self.max_clients = max_clients
        self._buckets: dict[str, _Bucket] = {}
        self._lock = threading.Lock()

    def check(self, client: str, now: float | None = None) -> float:
        """0.0 if allowed (and a token is taken), else seconds until the next token."""
        now = time.monotonic() if now is None else now
        with self._lock:
            b = self._buckets.get(client)
            if b is None:
                if len(self._buckets) >= self.max_clients:
                    self._buckets.clear()  # crude bound on memory; buckets refill anyway
                b = self._buckets[client] = _Bucket(self.capacity, now)
            b.tokens = min(self.capacity, b.tokens + (now - b.updated) * self.rate)
            b.updated = now
            if b.tokens >= 1.0:
                b.tokens -= 1.0
                return 0.0
            return (1.0 - b.tokens) / self.rate if self.rate > 0 else 3600.0


def client_ip(forwarded_for: str | None, peer: str | None) -> str:
    """Cloud Run's front end appends the caller to X-Forwarded-For; take the first entry."""
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    return peer or "unknown"


class DailyCap:
    """At most ``cap`` agent calls per UTC day across instances and restarts.

    With ``uri`` (gs://bucket/prefix) the count lives in a small GCS object updated with
    generation preconditions (compare-and-swap); without it the count is per process.
    """

    def __init__(self, cap: int, uri: str | None = None) -> None:
        self.cap = cap
        self.uri = uri
        self._local: dict[str, int] = {}
        self._lock = threading.Lock()

    @staticmethod
    def today() -> str:
        return dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")

    def take(self) -> tuple[bool, int]:
        """Try to use one call. Returns (allowed, calls used today including this one)."""
        day = self.today()
        if not self.uri:
            with self._lock:
                used = self._local.get(day, 0)
                if used >= self.cap:
                    return False, used
                self._local = {day: used + 1}
                return True, used + 1
        return self._take_gcs(day)

    def _take_gcs(self, day: str, attempts: int = 8) -> tuple[bool, int]:
        from google.api_core import exceptions as gexc

        from vidquery.service import storage

        bucket_name, prefix = storage.split_gcs(self.uri or "")
        blob = storage._client().bucket(bucket_name).blob(f"{prefix}/agent-calls-{day}.json")
        for _ in range(attempts):
            try:
                blob.reload()
                gen = blob.generation
                used = int(json.loads(blob.download_as_bytes(if_generation_match=gen))["count"])
            except gexc.NotFound:
                gen, used = 0, 0
            if used >= self.cap:
                return False, used
            try:
                blob.upload_from_string(
                    json.dumps({"day": day, "count": used + 1}),
                    content_type="application/json",
                    if_generation_match=gen,
                )
                return True, used + 1
            except gexc.PreconditionFailed:
                continue  # someone else counted at the same time; retry
        log.warning("daily cap counter contended; refusing to be safe")
        return False, self.cap
