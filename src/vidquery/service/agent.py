"""A plain tool-calling agent over the library: no framework, one loop.

Each step is one chat completion against the OpenAI-compatible llm service with the tools
below; tool calls are executed (each with a timeout) and their JSON results appended, until the
model answers or ``max_steps`` is reached (the last step forbids tools, forcing an answer).

Guardrails: questions that ask who someone is are refused before the model is called, and the
system prompt forbids identifying or guessing the identity of real people (appearance and
actions only). Answers must cite moments as ``[video_id start-end s]``; citations are parsed,
linked to clip URLs, and marked ``grounded`` only when they overlap a segment a tool returned.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import nullcontext
from typing import Any, Protocol

from pydantic import BaseModel, Field

from vidquery.service.catalog import Catalog
from vidquery.service.llm import ChatMeta, LLMError
from vidquery.service.search import SearchEngine
from vidquery.verify import encode_jpeg_data_url, parse_p_yes

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the assistant of vidquery, a demo that searches a small, fixed \
library of short public videos (street scenes from MOT17 and Wikimedia Commons). Answer the \
user's question using the tools; do not rely on memory.

Rules:
1. Find evidence with tools before answering. Never invent videos, times or results.
2. Cite every moment you mention as [video_id start-end s], using times from tool results, \
for example [MOT17-04 12.0-15.5 s].
3. Never identify real people or guess who anyone is (name, celebrity, nationality, \
ethnicity, religion, or any other identity). Describe only visible appearance and actions.
4. Geolocation results are coarse areas with a radius, not exact places; say so.
5. search_video ranks segments by how well a person in them matches the description (best_t \
and best_box mark the strongest match). Captions describe the whole scene, not individual \
people, so never conclude that someone is absent because a caption does not mention them. \
Give the first segment as the most likely moment and the next one or two as other \
candidates, and say that matches are approximate. Each segment has a cite field: copy it \
exactly into the answer, square brackets included. No segments means no confident match: \
say that nobody matching the description was found, and do not guess.
6. Keep answers short: a few sentences, plain text."""

REFUSAL = (
    "I can't identify people or guess who anyone is. I can describe what people look like and "
    "what they are doing, or find moments that match a description, for example: "
    '"find a man in a black jacket in MOT17-04".'
)

_IDENTITY = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bwho\s+(is|are|was|were|'s)\b",
        r"\bwhat('?s| is| are)\s+(his|her|their|the\s+\w+'s)\s+names?\b",
        r"\b(identify|recogni[sz]e|name)\b.{0,40}\b(person|people|man|woman|men|women|guy|girl|"
        r"boy|him|her|them|face|faces|celebrity|individual)\b",
        r"\bis\s+(that|this|he|she|it)\s+[A-Z][a-z]+",
        r"\b(which|what)\s+(celebrity|famous person|actor|actress|politician)\b",
        r"\b(ethnicity|race|religion|nationality)\s+of\b",
    )
]

# Shared by all requests; an Agent itself is created per question (it holds per-question state).
_TOOL_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="tool")

CITATION = re.compile(
    r"\[([A-Za-z0-9._-]+)\s+(\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)\s*s?\]"
)
# A time range written without the citation form ("between **11.5 and 15.5 seconds**").
LOOSE_RANGE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:s|secs?|seconds?)?\s*(?:-|–|to|and)\s*(\d+(?:\.\d+)?)\s*"
    r"(?:s|secs?|seconds?)\b"
)

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_video",
            "description": "Text search over all videos (or one). Returns up to five time "
            "segments ranked by how well a person matches the description, with scores and a "
            "caption of the whole scene at the best frame (scene captions do not describe "
            "people), and a cite string to copy into the answer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to look for, e.g. 'woman carrying a red bag'",
                    },
                    "video_id": {"type": "string", "description": "Optional: one video"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_segment",
            "description": "Frames between t0 and t1 seconds of a video: timestamps, thumbnail "
            "URLs and precomputed captions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {"type": "string"},
                    "t0": {"type": "number"},
                    "t1": {"type": "number"},
                },
                "required": ["video_id", "t0", "t1"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_segment",
            "description": "Ask the vision model a yes/no question about the frame at time t "
            "(cropped to box when given). Returns yes/no and p(yes).",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {"type": "string"},
                    "t": {"type": "number"},
                    "box": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Optional x1, y1, x2, y2 as fractions of the frame",
                    },
                    "question": {"type": "string"},
                },
                "required": ["video_id", "t", "question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "locate_video",
            "description": "Precomputed coarse geolocation of a video: an estimated area "
            "(lat, lon, radius_km), alternatives, and a VLM second opinion.",
            "parameters": {
                "type": "object",
                "properties": {"video_id": {"type": "string"}},
                "required": ["video_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_videos",
            "description": "All videos in the library with titles, durations and licences.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


class ChatLLM(Protocol):
    model: str

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        extra: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], ChatMeta]: ...

    def probably_cold(self) -> bool: ...


class FrameReader(Protocol):
    def frame_at(self, video_id: str, t: float) -> Any: ...


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any]
    ok: bool
    latency_ms: float
    result: Any = None
    error: str | None = None


class Step(BaseModel):
    step: int
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cold_start: bool = False
    tool_calls: list[ToolCall] = Field(default_factory=list)


class Citation(BaseModel):
    video_id: str
    start: float
    end: float
    clip_url: str | None = None
    grounded: bool = False


class AgentResult(BaseModel):
    question: str
    answer: str
    refused: bool = False
    citations: list[Citation] = Field(default_factory=list)
    steps: list[Step] = Field(default_factory=list)
    model: str | None = None
    cold_start: bool = False
    total_ms: float = 0.0
    error: str | None = None


def is_identity_request(question: str) -> bool:
    return any(p.search(question) for p in _IDENTITY)


def _clip(value: Any, limit: int = 2500) -> str:
    text = json.dumps(value, default=str)
    return text if len(text) <= limit else text[: limit - 20] + '..."(truncated)"'


class Agent:
    def __init__(
        self,
        llm: ChatLLM,
        engine: SearchEngine,
        catalog: Catalog,
        frames: FrameReader | None = None,
        max_steps: int = 6,
        tool_timeout_s: float = 20.0,
        tracer: Any = None,
        metrics: Any = None,
    ) -> None:
        self.llm = llm
        self.engine = engine
        self.catalog = catalog
        self.frames = frames
        self.max_steps = max_steps
        self.tool_timeout_s = tool_timeout_s
        self.tracer = tracer
        self.metrics = metrics
        self._seen: list[tuple[str, float, float]] = []

    # ------------------------------------------------------------------ tools
    def _video(self, video_id: Any) -> str:
        vid = str(video_id or "")
        if vid not in self.catalog.videos:
            raise ValueError(f"unknown video_id {vid!r}; call list_videos for valid ids")
        return vid

    def tool_search_video(self, query: str, video_id: str | None = None) -> dict[str, Any]:
        vids = [self._video(video_id)] if video_id else None
        res = self.engine.search(str(query)[:300], 5, vids)
        out = []
        for s in res.segments:
            self._seen.append((s.video_id, s.start, s.end))
            out.append(
                {
                    "video_id": s.video_id,
                    "start": s.start,
                    "end": s.end,
                    "score": s.score,
                    "best_t": s.best_t,
                    "best_box": s.best_box,
                    "scene_caption": s.caption,
                    "cite": f"[{s.video_id} {s.start:g}-{s.end:g} s]",
                }
            )
        if not out:
            return {
                "query": query,
                "segments": [],
                "note": f"no confident match (best score {res.best_score}, floor {res.min_score})",
            }
        return {"query": query, "segments": out}

    def tool_get_segment(self, video_id: str, t0: float, t1: float) -> dict[str, Any]:
        vid = self._video(video_id)
        t0, t1 = float(t0), float(t1)
        if t1 < t0:
            t0, t1 = t1, t0
        frames = self.catalog.frames_between(vid, t0, t1)
        step = max(1, len(frames) // 8)
        picked = frames[::step][:8]
        self._seen.append((vid, t0, t1))
        return {
            "video_id": vid,
            "frames": [
                {
                    "t": round(t, 2),
                    "caption": self.catalog.caption(vid, fi),
                    "thumbnail_url": self.catalog.thumb_url(vid, fi),
                }
                for t, fi in picked
            ],
        }

    def tool_verify_segment(
        self, video_id: str, t: float, question: str, box: list[float] | None = None
    ) -> dict[str, Any]:
        from vidquery.service.frames import crop_fraction

        if self.frames is None:
            raise ValueError("frame decoding is not available")
        vid = self._video(video_id)
        image = self.frames.frame_at(vid, float(t))
        if box:
            image = crop_fraction(image, box)
        prompt = (
            f"{str(question).strip()} Look only at the image and answer with a single word: "
            "yes or no. Do not identify anyone."
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": encode_jpeg_data_url(image, 448)}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        data, meta = self.llm.chat(
            messages, max_tokens=1, temperature=0.0, extra={"logprobs": True, "top_logprobs": 10}
        )
        self._count_tokens(meta)
        p_yes = parse_p_yes(data)
        self._seen.append((vid, float(t) - 0.5, float(t) + 0.5))
        return {
            "video_id": vid,
            "t": float(t),
            "answer": "yes" if p_yes >= 0.5 else "no",
            "p_yes": round(p_yes, 3),
        }

    def tool_locate_video(self, video_id: str) -> dict[str, Any]:
        vid = self._video(video_id)
        entry = self.catalog.geo.get(vid)
        if entry is None:
            return {"video_id": vid, "available": False}
        r = entry.get("result", {})
        vlm = r.get("vlm") or {}
        return {
            "video_id": vid,
            "available": True,
            "estimate": r.get("estimate"),
            "alternatives": r.get("alternatives", [])[:3],
            "vlm_opinion": {k: vlm.get(k) for k in ("country", "city", "clues")} if vlm else None,
            "notice": r.get("notice"),
        }

    def tool_list_videos(self) -> dict[str, Any]:
        return {
            "videos": [
                {
                    "video_id": v.video_id,
                    "title": v.title,
                    "duration_s": v.duration_s,
                    "license": v.license,
                    "has_geo": v.video_id in self.catalog.geo,
                }
                for v in self.catalog.videos.values()
            ]
        }

    def _run_tool(self, name: str, args: dict[str, Any]) -> ToolCall:
        fn: Callable[..., Any] | None = getattr(self, f"tool_{name}", None)
        t0 = time.perf_counter()
        span = self.tracer.start_as_current_span(f"tool.{name}") if self.tracer else nullcontext()
        with span as sp:
            if fn is None or not any(t["function"]["name"] == name for t in TOOLS):
                call = ToolCall(
                    name=name,
                    arguments=args,
                    ok=False,
                    latency_ms=0.0,
                    error=f"unknown tool {name!r}",
                )
            else:
                fut = _TOOL_POOL.submit(fn, **args)
                try:
                    result = fut.result(timeout=self.tool_timeout_s)
                    call = ToolCall(
                        name=name,
                        arguments=args,
                        ok=True,
                        result=result,
                        latency_ms=(time.perf_counter() - t0) * 1000,
                    )
                except FutureTimeout:
                    call = ToolCall(
                        name=name,
                        arguments=args,
                        ok=False,
                        latency_ms=(time.perf_counter() - t0) * 1000,
                        error=f"timed out after {self.tool_timeout_s:.0f} s",
                    )
                except (TypeError, ValueError, KeyError, LLMError) as exc:
                    call = ToolCall(
                        name=name,
                        arguments=args,
                        ok=False,
                        latency_ms=(time.perf_counter() - t0) * 1000,
                        error=str(exc)[:300],
                    )
            if sp is not None and hasattr(sp, "set_attribute"):
                sp.set_attribute("tool.ok", call.ok)
                sp.set_attribute("tool.latency_ms", round(call.latency_ms, 1))
        return call

    def _count_tokens(self, meta: ChatMeta) -> None:
        if self.metrics is not None:
            self.metrics.llm_tokens.labels("prompt").inc(meta.prompt_tokens)
            self.metrics.llm_tokens.labels("completion").inc(meta.completion_tokens)
            if meta.cold:
                self.metrics.llm_cold_starts.inc()

    # ------------------------------------------------------------------- loop
    def ask(
        self, question: str, on_event: Callable[[dict[str, Any]], None] | None = None
    ) -> AgentResult:
        def emit(event: dict[str, Any]) -> None:
            if on_event is not None:
                on_event(event)

        t_start = time.perf_counter()
        self._seen = []
        question = question.strip()
        if is_identity_request(question):
            emit({"type": "refused"})
            return AgentResult(
                question=question,
                answer=REFUSAL,
                refused=True,
                model=None,
                total_ms=round((time.perf_counter() - t_start) * 1000, 1),
            )
        if self.llm.probably_cold():
            emit(
                {
                    "type": "status",
                    "state": "warming",
                    "detail": "The GPU is warming up "
                    "(scaled to zero to save cost); the first answer can take a minute or two.",
                }
            )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        result = AgentResult(question=question, answer="", model=self.llm.model)
        for step_no in range(1, self.max_steps + 1):
            last = step_no == self.max_steps
            span = (
                self.tracer.start_as_current_span(f"agent.step.{step_no}")
                if self.tracer
                else nullcontext()
            )
            with span as sp:
                emit({"type": "step", "step": step_no})
                try:
                    data, meta = self.llm.chat(
                        messages, tools=None if last else TOOLS, max_tokens=600
                    )
                except LLMError as exc:
                    result.error = str(exc)
                    result.answer = (
                        "The language model is unavailable right now; please retry in a minute."
                    )
                    break
                self._count_tokens(meta)
                result.cold_start = result.cold_start or meta.cold
                if meta.cold:
                    emit({"type": "status", "state": "warm"})
                msg = (data.get("choices") or [{}])[0].get("message") or {}
                step = Step(
                    step=step_no,
                    latency_ms=round(meta.latency_s * 1000, 1),
                    prompt_tokens=meta.prompt_tokens,
                    completion_tokens=meta.completion_tokens,
                    cold_start=meta.cold,
                )
                calls = msg.get("tool_calls") or []
                if sp is not None and hasattr(sp, "set_attribute"):
                    sp.set_attribute("llm.prompt_tokens", meta.prompt_tokens)
                    sp.set_attribute("llm.completion_tokens", meta.completion_tokens)
                    sp.set_attribute("llm.latency_ms", round(meta.latency_s * 1000, 1))
                    sp.set_attribute("llm.cold_start", meta.cold)
                    sp.set_attribute("agent.tool_calls", len(calls))
                if not calls:
                    result.steps.append(step)
                    result.answer = _strip_think(msg.get("content") or "").strip()
                    break
                messages.append(
                    {"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls}
                )
                for call in calls[:4]:
                    fn = call.get("function") or {}
                    name = str(fn.get("name", ""))
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                        if not isinstance(args, dict):
                            raise ValueError("arguments must be a JSON object")
                    except (json.JSONDecodeError, ValueError) as exc:
                        tc = ToolCall(
                            name=name,
                            arguments={},
                            ok=False,
                            latency_ms=0.0,
                            error=f"bad arguments: {exc}",
                        )
                    else:
                        emit({"type": "tool", "name": name, "arguments": args})
                        tc = self._run_tool(name, args)
                    step.tool_calls.append(tc)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.get("id", name),
                            "content": _clip(tc.result if tc.ok else {"error": tc.error}),
                        }
                    )
                result.steps.append(step)
        if not result.answer:
            result.answer = "I could not finish within the step limit."
        result.citations = self._citations(result.answer)
        result.total_ms = round((time.perf_counter() - t_start) * 1000, 1)
        if self.metrics is not None:
            self.metrics.agent_steps.observe(len(result.steps))
        emit({"type": "answer", "result": result.model_dump()})
        return result

    def _citations(self, answer: str) -> list[Citation]:
        """Citations in the answer, in order. Besides the ``[video_id start-end s]`` form, a plain
        time range counts when it equals exactly one segment a tool returned (small models often
        drop the brackets); such a citation is grounded by construction."""
        found: list[tuple[int, str, float, float]] = []
        spans: list[tuple[int, int]] = []
        for m in CITATION.finditer(answer):
            found.append((m.start(), m.group(1), float(m.group(2)), float(m.group(3))))
            spans.append(m.span())
        for m in LOOSE_RANGE.finditer(answer):
            if any(a <= m.start() < b for a, b in spans):
                continue
            t0, t1 = float(m.group(1)), float(m.group(2))
            vids = {v for v, s, e in self._seen if abs(s - t0) < 0.01 and abs(e - t1) < 0.01}
            if len(vids) == 1:
                found.append((m.start(), vids.pop(), t0, t1))
        out: list[Citation] = []
        seen: set[tuple[str, float, float]] = set()
        for _, vid, t0, t1 in sorted(found):
            if (vid, t0, t1) in seen:
                continue
            seen.add((vid, t0, t1))
            known = vid in self.catalog.videos
            grounded = known and any(
                v == vid and min(t1, e) - max(t0, s) >= -0.5 for v, s, e in self._seen
            )
            out.append(
                Citation(
                    video_id=vid,
                    start=t0,
                    end=t1,
                    clip_url=self.catalog.clip_url(vid, t0, t1) if known else None,
                    grounded=grounded,
                )
            )
        return out


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
