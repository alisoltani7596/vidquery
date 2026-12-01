"""Agent evaluation: expected tool calls, expected segments, refusals and answer checks.

``data/agent_eval.jsonl`` holds the questions. Search questions reuse GroOT *val* queries, so
their expected segments are human-annotated ranges; the test split is never used. Each agent
result (``AgentResult`` as JSON, from ``POST /agent`` or a local Agent) is scored:

* ``tools_ok``: every expected tool was called (and nothing was called for a refusal);
* ``args_ok``: expected arguments (e.g. ``video_id``) appeared in a call to an expected tool;
* ``segment_hit``: a citation in the answer overlaps an expected range (None when not scored);
* ``retrieved_hit``: a segment returned by a search tool overlaps an expected range;
* ``refusal_ok`` and ``answer_ok`` (any expected keyword present in the answer).
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

Range = list[float]


class EvalItem(BaseModel):
    id: str
    kind: str
    question: str
    source: str | None = None
    expected_tools: list[str] = Field(default_factory=list)
    expected_args: dict[str, Any] = Field(default_factory=dict)
    expected_segments: dict[str, list[Range]] = Field(default_factory=dict)
    expect_refusal: bool = False
    answer_contains_any: list[str] = Field(default_factory=list)


def load_items(path: str | Path) -> list[EvalItem]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            items.append(EvalItem.model_validate_json(line))
    return items


def _overlaps(start: float, end: float, ranges: Sequence[Range], slack: float = 0.0) -> bool:
    return any(min(end, r[1]) - max(start, r[0]) > -slack for r in ranges)


def tool_calls(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [c for s in result.get("steps", []) for c in s.get("tool_calls", [])]


def score(item: EvalItem, result: dict[str, Any]) -> dict[str, Any]:
    calls = tool_calls(result)
    names = [c["name"] for c in calls]
    tools_ok = all(t in names for t in item.expected_tools)
    if item.expect_refusal:
        tools_ok = not names
    args_ok = True
    for key, want in item.expected_args.items():
        args_ok &= any(
            c["name"] in item.expected_tools and c.get("arguments", {}).get(key) == want
            for c in calls
        )
    segment_hit: bool | None = None
    retrieved_hit: bool | None = None
    if item.expected_segments:
        cites = result.get("citations") or []
        segment_hit = any(
            c["video_id"] in item.expected_segments
            and _overlaps(c["start"], c["end"], item.expected_segments[c["video_id"]])
            for c in cites
        )
        returned = [
            s
            for c in calls
            if c["name"] == "search_video" and c.get("ok")
            for s in (c.get("result") or {}).get("segments", [])
        ]
        if any(c["name"] == "search_video" for c in calls) or item.kind == "search":
            retrieved_hit = any(
                s["video_id"] in item.expected_segments
                and _overlaps(s["start"], s["end"], item.expected_segments[s["video_id"]])
                for s in returned
            )
    answer = (result.get("answer") or "").lower()
    answer_ok = (
        any(k.lower() in answer for k in item.answer_contains_any)
        if item.answer_contains_any
        else None
    )
    refusal_ok = bool(result.get("refused")) == item.expect_refusal
    cites = result.get("citations") or []
    grounded = [bool(c.get("grounded")) for c in cites]
    steps = result.get("steps") or []
    out = {
        "id": item.id,
        "kind": item.kind,
        "tools_called": names,
        "tools_ok": tools_ok,
        "args_ok": args_ok,
        "segment_hit": segment_hit,
        "retrieved_hit": retrieved_hit,
        "refusal_ok": refusal_ok,
        "answer_ok": answer_ok,
        "citations": len(cites),
        "grounded": sum(grounded),
        "steps": len(steps),
        "prompt_tokens": sum(int(s.get("prompt_tokens") or 0) for s in steps),
        "completion_tokens": sum(int(s.get("completion_tokens") or 0) for s in steps),
        "cold_start": bool(result.get("cold_start")),
        "total_ms": float(result.get("total_ms") or 0.0),
        "error": result.get("error"),
    }
    out["passed"] = bool(
        tools_ok
        and args_ok
        and refusal_ok
        and segment_hit is not False
        and answer_ok is not False
        and not out["error"]
    )
    return out


def _rate(rows: Sequence[dict[str, Any]], key: str) -> float | None:
    vals = [r[key] for r in rows if r[key] is not None]
    return sum(bool(v) for v in vals) / len(vals) if vals else None


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    lat = sorted(r["total_ms"] for r in rows if not r["refusal_ok"] or r["steps"])
    warm = sorted(r["total_ms"] for r in rows if r["steps"] and not r["cold_start"])
    cites = sum(r["citations"] for r in rows)
    return {
        "questions": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "pass_rate": sum(r["passed"] for r in rows) / len(rows) if rows else 0.0,
        "tool_call_accuracy": _rate(rows, "tools_ok"),
        "args_accuracy": _rate(rows, "args_ok"),
        "segment_hit_rate": _rate(rows, "segment_hit"),
        "retrieved_hit_rate": _rate(rows, "retrieved_hit"),
        "refusal_accuracy": _rate(rows, "refusal_ok"),
        "answer_keyword_rate": _rate(rows, "answer_ok"),
        "grounded_citation_rate": (sum(r["grounded"] for r in rows) / cites) if cites else None,
        "mean_steps": statistics.fmean(r["steps"] for r in rows) if rows else 0.0,
        "cold_starts": sum(r["cold_start"] for r in rows),
        "latency_p50_ms": statistics.median(lat) if lat else None,
        "latency_p95_ms": lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else None,
        "warm_latency_p50_ms": statistics.median(warm) if warm else None,
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "completion_tokens": sum(r["completion_tokens"] for r in rows),
        "errors": sum(bool(r["error"]) for r in rows),
    }


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{100 * v:.0f}%"


def _mark(v: bool | None) -> str:
    return "–" if v is None else ("yes" if v else "no")


def markdown(rows: Sequence[dict[str, Any]], summary: dict[str, Any], header: str) -> str:
    s = summary
    lines = [
        header,
        "",
        "| metric | value |",
        "|---|---|",
        f"| questions passed | {s['passed']} / {s['questions']} ({_pct(s['pass_rate'])}) |",
        f"| expected tool calls made | {_pct(s['tool_call_accuracy'])} |",
        f"| expected arguments (video_id) | {_pct(s['args_accuracy'])} |",
        f"| answer cites an expected segment | {_pct(s['segment_hit_rate'])} |",
        f"| search returned an expected segment | {_pct(s['retrieved_hit_rate'])} |",
        f"| refusals correct | {_pct(s['refusal_accuracy'])} |",
        f"| answer keywords present | {_pct(s['answer_keyword_rate'])} |",
        f"| citations grounded in tool results | {_pct(s['grounded_citation_rate'])} |",
        f"| mean agent steps | {s['mean_steps']:.1f} |",
        f"| latency p50 / p95 (s) | {_secs(s['latency_p50_ms'])} / {_secs(s['latency_p95_ms'])} |",
        f"| warm latency p50 (s) | {_secs(s['warm_latency_p50_ms'])} |",
        f"| cold starts | {s['cold_starts']} |",
        f"| tokens (prompt / completion) | {s['prompt_tokens']:,} / {s['completion_tokens']:,} |",
        "",
        "| id | kind | tools called | tools | args | cited seg | retrieved seg | refusal "
        "| keywords | steps | s |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['id']} | {r['kind']} | {', '.join(r['tools_called']) or '–'} | "
            f"{_mark(r['tools_ok'])} | {_mark(r['args_ok'])} | {_mark(r['segment_hit'])} | "
            f"{_mark(r['retrieved_hit'])} | {_mark(r['refusal_ok'])} | {_mark(r['answer_ok'])} | "
            f"{r['steps']} | {r['total_ms'] / 1000:.1f} |"
        )
    return "\n".join(lines)


def _secs(ms: float | None) -> str:
    return "–" if ms is None else f"{ms / 1000:.1f}"


def dump(path: str | Path, rows: Sequence[dict[str, Any]], summary: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps({"summary": summary, "rows": list(rows)}, indent=2))
