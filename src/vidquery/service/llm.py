"""OpenAI-compatible chat client for the llm service (vLLM on an L4, or llama.cpp on CPU).

The llm Cloud Run service is private: requests carry a Google ID token for its URL, minted from
the api's service account on the metadata server. Scale-to-zero means the first call after an
idle period waits for a cold start; the client retries Cloud Run's 429/503 while an instance
starts and reports whether the call was cold.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

log = logging.getLogger(__name__)

IDLE_COLD_AFTER_S = 15 * 60  # Cloud Run keeps an idle instance for up to ~15 minutes
COLD_LATENCY_S = 20.0


@dataclass
class ChatMeta:
    latency_s: float
    cold: bool
    attempts: int
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        auth: str = "none",
        timeout_s: float = 120.0,
        client: httpx.Client | None = None,
        disable_thinking: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.auth = auth
        self.timeout_s = timeout_s
        self.disable_thinking = disable_thinking
        self.client = client or httpx.Client(timeout=httpx.Timeout(timeout_s, connect=10.0))
        self._token: tuple[str, float] | None = None
        self._lock = threading.Lock()
        self.last_ok: float | None = None
        # Called with (start, end) wall-clock times after every successful call (cost guard).
        self.on_call: Callable[[float, float], None] | None = None

    # ------------------------------------------------------------------ auth
    def _audience(self) -> str:
        root = self.base_url
        return root[: -len("/v1")] if root.endswith("/v1") else root

    def _headers(self) -> dict[str, str]:
        if self.auth != "google-id-token":
            return {}
        with self._lock:
            if self._token is None or time.time() > self._token[1]:
                import google.auth.transport.requests
                import google.oauth2.id_token

                req = google.auth.transport.requests.Request()
                token = google.oauth2.id_token.fetch_id_token(req, self._audience())
                self._token = (token, time.time() + 45 * 60)
            return {"Authorization": f"Bearer {self._token[0]}"}

    # ------------------------------------------------------------------ state
    def probably_cold(self) -> bool:
        """True when no call succeeded within Cloud Run's idle window (the GPU likely scaled to
        zero). Cheap: it never wakes the service."""
        return self.last_ok is None or time.time() - self.last_ok > IDLE_COLD_AFTER_S

    # ------------------------------------------------------------------ calls
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        extra: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], ChatMeta]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice or "auto"
        if self.disable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if extra:
            body.update(extra)
        expected_cold = self.probably_cold()
        wall_start = time.time()
        t0 = time.perf_counter()
        deadline = t0 + self.timeout_s
        attempts = 0
        last_error = ""
        while True:
            attempts += 1
            try:
                resp = self.client.post(
                    f"{self.base_url}/chat/completions",
                    json=body,
                    headers=self._headers(),
                    timeout=max(5.0, deadline - time.perf_counter()),
                )
                if resp.status_code in (429, 502, 503, 504) and time.perf_counter() < deadline:
                    last_error = f"HTTP {resp.status_code}"
                    time.sleep(min(5.0, 1.0 * attempts))
                    continue
                resp.raise_for_status()
                data: dict[str, Any] = resp.json()
                break
            except httpx.TimeoutException as exc:
                raise LLMError(f"llm timed out after {self.timeout_s:.0f} s") from exc
            except httpx.HTTPStatusError as exc:
                raise LLMError(f"llm returned HTTP {exc.response.status_code}") from exc
            except httpx.HTTPError as exc:
                if time.perf_counter() < deadline:
                    last_error = str(exc)
                    time.sleep(min(5.0, 1.0 * attempts))
                    continue
                raise LLMError(f"llm unreachable: {exc}") from exc
        latency = time.perf_counter() - t0
        self.last_ok = time.time()
        if self.on_call is not None:
            try:
                self.on_call(wall_start, self.last_ok)
            except Exception:  # the guard must never break a successful call
                log.exception("recording llm usage failed")
        usage = data.get("usage") or {}
        meta = ChatMeta(
            latency_s=round(latency, 3),
            cold=expected_cold and (latency > COLD_LATENCY_S or attempts > 1),
            attempts=attempts,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )
        if last_error:
            log.info("llm call needed %d attempts (%s)", attempts, last_error)
        return data, meta
