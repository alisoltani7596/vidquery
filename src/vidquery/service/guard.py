"""Abuse and cost guardrails: per-IP token buckets and a durable daily cap on agent calls."""

from __future__ import annotations

import datetime as dt
import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

log = logging.getLogger(__name__)
T = TypeVar("T")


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


class JsonState:
    """Small JSON documents updated atomically, shared across instances and restarts.

    With ``uri`` (gs://bucket/prefix) each document is a GCS object updated with generation
    preconditions (compare-and-swap); without it documents live in this process only.
    """

    def __init__(self, uri: str | None = None, attempts: int = 8) -> None:
        self.uri = uri
        self.attempts = attempts
        self._local: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def _blob(self, name: str) -> Any:
        from vidquery.service import storage

        bucket_name, prefix = storage.split_gcs(self.uri or "")
        return storage._client().bucket(bucket_name).blob(f"{prefix}/{name}")

    def read(self, name: str) -> dict[str, Any]:
        if not self.uri:
            with self._lock:
                return dict(self._local.get(name, {}))
        from google.api_core import exceptions as gexc

        try:
            data: dict[str, Any] = json.loads(self._blob(name).download_as_bytes())
            return data
        except gexc.NotFound:
            return {}

    def update(
        self, name: str, fn: Callable[[dict[str, Any]], tuple[dict[str, Any] | None, T]]
    ) -> T:
        """Apply ``fn(doc) -> (new_doc or None to skip the write, result)`` atomically."""
        if not self.uri:
            with self._lock:
                new, result = fn(dict(self._local.get(name, {})))
                if new is not None:
                    self._local[name] = new
                return result
        from google.api_core import exceptions as gexc

        blob = self._blob(name)
        for _ in range(self.attempts):
            try:
                blob.reload()
                gen = blob.generation
                doc = json.loads(blob.download_as_bytes(if_generation_match=gen))
            except gexc.NotFound:
                gen, doc = 0, {}
            new, result = fn(doc)
            if new is None:
                return result
            try:
                blob.upload_from_string(
                    json.dumps(new), content_type="application/json", if_generation_match=gen
                )
                return result
            except gexc.PreconditionFailed:
                continue  # another instance wrote in between; retry on the new version
        raise RuntimeError(f"state document {name} is contended")


class DailyCap:
    """At most ``cap`` agent calls per UTC day across instances and restarts."""

    def __init__(self, cap: int, uri: str | None = None, state: JsonState | None = None) -> None:
        self.cap = cap
        self.state = state or JsonState(uri)

    @staticmethod
    def today() -> str:
        return dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")

    def take(self) -> tuple[bool, int]:
        """Try to use one call. Returns (allowed, calls used today including this one)."""
        day = self.today()

        def step(doc: dict[str, Any]) -> tuple[dict[str, Any] | None, tuple[bool, int]]:
            used = int(doc.get("count", 0))
            if used >= self.cap:
                return None, (False, used)
            return {"day": day, "count": used + 1}, (True, used + 1)

        try:
            return self.state.update(f"agent-calls-{day}.json", step)
        except RuntimeError:
            log.warning("daily cap counter contended; refusing to be safe")
            return False, self.cap


class LlmBudget:
    """Caps what the llm service can cost, from the api's side, without waiting for billing data.

    Every llm call is recorded as an interval. With instance-based billing (the GPU service) an
    instance is billed from its start-up until it is shut down, up to ``idle_tail_s`` after the
    last request, so the billed time is the union of [start - startup_s (if cold), end + tail]
    over calls. The month's estimate is kept in a shared JSON document; once it reaches
    ``monthly_usd`` the agent is refused until the month rolls over. ``daily_wakes`` limits how
    many times a day a sleeping service may be woken up (each wake costs start-up + idle tail).

    Whether a call wakes the service is judged by ``warm_s``, how long Cloud Run keeps an idle
    instance (about 15 minutes), not by the billed tail: with request-based billing (the CPU
    llm) nothing is billed between requests, yet calls a few seconds apart reach a warm instance.
    """

    def __init__(
        self,
        monthly_usd: float,
        cost_per_hour: float,
        idle_tail_s: float,
        startup_s: float,
        daily_wakes: int,
        state: JsonState,
        clock: Callable[[], float] = time.time,
        warm_s: float = 900.0,
    ) -> None:
        self.monthly_usd = monthly_usd
        self.warm_s = max(warm_s, idle_tail_s)
        self.cost_per_s = cost_per_hour / 3600.0
        self.idle_tail_s = idle_tail_s
        self.startup_s = startup_s
        self.daily_wakes = daily_wakes
        self.state = state
        self.clock = clock

    def _names(self, now: float) -> tuple[str, str]:
        t = dt.datetime.fromtimestamp(now, dt.UTC)
        return f"llm-usage-{t:%Y-%m}.json", t.strftime("%Y-%m-%d")

    def status(self) -> dict[str, Any]:
        now = self.clock()
        name, day = self._names(now)
        doc = self.state.read(name)
        billed = float(doc.get("billed_s", 0.0))
        warm_until = float(doc.get("warm_until", 0.0))
        return {
            "spent_usd": round(billed * self.cost_per_s, 2),
            "budget_usd": self.monthly_usd,
            "billed_hours": round(billed / 3600, 2),
            "asleep": now >= warm_until,
            "wakes_today": int(doc.get("cold_starts", {}).get(day, 0)),
            "daily_wakes": self.daily_wakes,
        }

    def admit(self) -> tuple[bool, str | None]:
        st = self.status()
        if st["spent_usd"] >= self.monthly_usd:
            return False, (
                f"The language model's budget for this month (${self.monthly_usd:.0f}) is used "
                "up, so the agent is paused until the 1st. Search still works."
            )
        if st["asleep"] and st["wakes_today"] >= self.daily_wakes:
            return False, (
                "The language model is asleep and today's wake-ups are used up (each one costs a "
                "GPU start-up). Search still works; the agent is back tomorrow (UTC)."
            )
        return True, None

    def record(self, start: float, end: float) -> None:
        name, day = self._names(start)
        tail = self.idle_tail_s

        def step(doc: dict[str, Any]) -> tuple[dict[str, Any], None]:
            billed = float(doc.get("billed_s", 0.0))
            until = float(doc.get("billed_until", 0.0))
            warm_until = float(doc.get("warm_until", until))
            # "cold_starts" replaced "wakes", which counted every call in cpu mode (tail 0).
            wakes = dict(doc.get("cold_starts", {}))
            if start >= warm_until:  # the service was (estimated) asleep: a cold start
                billed += self.startup_s + (end - start) + tail
                wakes[day] = int(wakes.get(day, 0)) + 1
            else:  # billed time is the union of [start, end + tail] over calls
                billed += max(0.0, end + tail - max(start, until))
            doc = {
                "billed_s": billed,
                "billed_until": max(until, end + tail),
                "warm_until": max(warm_until, end + self.warm_s),
                "cold_starts": wakes,
            }
            return doc, None

        try:
            self.state.update(name, step)
        except RuntimeError:
            log.warning("llm usage document contended; one call was not recorded")
