"""The tool-calling agent with a scripted fake LLM (OpenAI chat format, no network)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("prometheus_client")
pytest.importorskip("opentelemetry")
pytest.importorskip("polars")
pytest.importorskip("pyarrow")

from fastapi.testclient import TestClient

from service_bundle import make_bundle
from vidquery.config import Settings
from vidquery.service.agent import REFUSAL, Agent, is_identity_request
from vidquery.service.app import Components, build_components, create_app
from vidquery.service.llm import ChatMeta, LLMError
from vidquery.service.settings import ServiceSettings

Reply = Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], dict[str, Any]]


def tool_call(name: str, args: dict[str, Any], i: int = 0) -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call_{i}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    }


def answer(text: str) -> dict[str, Any]:
    return {
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 150, "completion_tokens": 30},
    }


class FakeLLM:
    """Plays a script of replies; verification calls (max_tokens=1) answer 'yes'."""

    model = "fake-qwen"

    def __init__(self, script: list[dict[str, Any] | Reply], cold: bool = False) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.cold = cold

    def probably_cold(self) -> bool:
        return self.cold

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        extra: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], ChatMeta]:
        self.calls.append({"messages": messages, "tools": tools, "max_tokens": max_tokens})
        if max_tokens == 1:
            return answer("Yes"), ChatMeta(0.01, False, 1, 50, 1)
        if not self.script:
            raise AssertionError("script exhausted")
        item = self.script.pop(0)
        reply = item(messages, tools) if callable(item) else item
        cold, self.cold = self.cold, False
        return reply, ChatMeta(0.05, cold, 1, 100, 20)


@pytest.fixture(scope="module")
def comps(tmp_path_factory: pytest.TempPathFactory) -> Components:
    root = tmp_path_factory.mktemp("agentbundle")
    tiny = Settings.model_validate(
        {
            "device": "cpu",
            "artifacts_dir": str(root / "artifacts"),
            "detector": {"model": "tiny"},
            "encoder": {"model": "tiny"},
        }
    )
    bundle = make_bundle(root / "library", tiny)
    s = ServiceSettings.model_validate(
        {"library_uri": str(bundle), "log_json": False, "threads": 1, "cache_dir": str(root / "c")}
    )
    return build_components(s)


def agent_for(comps: Components, llm: Any, **kw: Any) -> Agent:
    return Agent(llm, comps.engine, comps.catalog, comps.frames, **kw)


def test_search_then_grounded_answer(comps: Components) -> None:
    llm = FakeLLM(
        [
            tool_call("search_video", {"query": "red jacket"}),
            answer("A person in a red jacket appears in [vid-a 2.0-3.5 s]."),
        ]
    )
    res = agent_for(comps, llm).ask("When does someone in a red jacket appear?")
    assert not res.refused and res.error is None
    assert [len(s.tool_calls) for s in res.steps] == [1, 0]
    call = res.steps[0].tool_calls[0]
    assert call.ok and call.name == "search_video"
    assert call.result["segments"][0]["video_id"] == "vid-a"
    assert res.citations and res.citations[0].grounded
    assert res.citations[0].clip_url == "/media/videos/vid-a.mp4#t=2.00,3.50"
    # The tool result went back to the model as a tool message.
    second = llm.calls[1]["messages"]
    assert second[-1]["role"] == "tool" and "vid-a" in second[-1]["content"]
    assert llm.calls[0]["tools"] and {t["function"]["name"] for t in llm.calls[0]["tools"]} == {
        "search_video",
        "get_segment",
        "verify_segment",
        "locate_video",
        "list_videos",
    }


def test_plain_time_ranges_matching_a_returned_segment_become_citations(
    comps: Components,
) -> None:
    def reply(messages: list[dict[str, Any]], tools: Any) -> dict[str, Any]:
        segs = json.loads(messages[-1]["content"])["segments"]
        first = segs[0]
        assert first["cite"] == f"[{first['video_id']} {first['start']:g}-{first['end']:g} s]"
        assert "scene_caption" in first and "caption" not in first
        # Bold, no brackets, "and" instead of a dash: still the first segment's exact times.
        return answer(
            f"Someone in red appears between **{first['start']} and {first['end']} seconds**, "
            "and again at 0.0-0.1 s."
        )

    llm = FakeLLM([tool_call("search_video", {"query": "red jacket"}), reply])
    res = agent_for(comps, llm).ask("When does someone in a red jacket appear?")
    seg = res.steps[0].tool_calls[0].result["segments"][0]
    # The unmatched range (no returned segment has those times) is not turned into a citation.
    assert [(c.video_id, c.start, c.end, c.grounded) for c in res.citations] == [
        (seg["video_id"], seg["start"], seg["end"], True)
    ]


def test_ungrounded_and_unknown_citations(comps: Components) -> None:
    llm = FakeLLM([answer("See [vid-b 0.0-1.0 s] and [nope 1-2 s].")])
    res = agent_for(comps, llm).ask("Show me something")
    assert [(c.video_id, c.grounded) for c in res.citations] == [("vid-b", False), ("nope", False)]
    assert res.citations[1].clip_url is None


def test_identity_questions_are_refused_without_the_llm(comps: Components) -> None:
    llm = FakeLLM([])
    for q in (
        "Who is the man in the red jacket?",
        "Can you identify the woman at 3 s?",
        "what's his name",
        "Which celebrity is in MOT17-04?",
        "Is that Taylor at 10s?",
    ):
        res = agent_for(comps, llm).ask(q)
        assert res.refused and res.answer == REFUSAL, q
    assert llm.calls == []
    assert not is_identity_request("find a man in a black jacket")
    assert not is_identity_request("where was tokyo-shibuya filmed?")


def test_other_tools_and_step_limit(comps: Components) -> None:
    llm = FakeLLM(
        [
            tool_call("list_videos", {}, 0),
            tool_call("locate_video", {"video_id": "vid-a"}, 1),
            tool_call("get_segment", {"video_id": "vid-b", "t0": 5.0, "t1": 6.0}, 2),
            tool_call(
                "verify_segment",
                {
                    "video_id": "vid-a",
                    "t": 2.5,
                    "question": "Is there a person?",
                    "box": [0.1, 0.2, 0.3, 0.9],
                },
                3,
            ),
            tool_call("no_such_tool", {}, 4),
            lambda msgs, tools: answer(f"Forced answer (tools offered: {tools is not None})."),
        ]
    )
    res = agent_for(comps, llm, max_steps=6).ask("Tell me everything")
    names = [c.name for s in res.steps for c in s.tool_calls]
    assert names == ["list_videos", "locate_video", "get_segment", "verify_segment", "no_such_tool"]
    calls = {c.name: c for s in res.steps for c in s.tool_calls}
    assert len(calls["list_videos"].result["videos"]) == 2
    assert calls["locate_video"].result["estimate"]["radius_km"] == 31.0
    assert [f["t"] for f in calls["get_segment"].result["frames"]] == [5.0, 5.5, 6.0]
    assert calls["verify_segment"].result["answer"] == "yes"
    assert not calls["no_such_tool"].ok and "unknown tool" in (calls["no_such_tool"].error or "")
    assert res.answer == "Forced answer (tools offered: False)."  # last step forbids tools
    assert len(res.steps) == 6


def test_bad_arguments_timeouts_and_llm_errors(comps: Components) -> None:
    bad = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {"id": "x", "function": {"name": "search_video", "arguments": "{oops"}}
                    ],
                }
            }
        ]
    }
    llm = FakeLLM([bad, tool_call("locate_video", {"video_id": "missing"}), answer("Done.")])
    res = agent_for(comps, llm).ask("q")
    errors = [c.error for s in res.steps for c in s.tool_calls]
    assert "bad arguments" in (errors[0] or "") and "unknown video_id" in (errors[1] or "")
    assert res.answer == "Done."

    agent = agent_for(comps, FakeLLM([tool_call("list_videos", {}), answer("ok")]),
                      tool_timeout_s=0.05)  # fmt: skip
    agent.tool_list_videos = lambda: time.sleep(0.5) or {}  # type: ignore[method-assign]
    res = agent.ask("slow")
    assert "timed out" in (res.steps[0].tool_calls[0].error or "")

    class Down(FakeLLM):
        def chat(self, *a: Any, **k: Any) -> tuple[dict[str, Any], ChatMeta]:
            raise LLMError("llm unreachable")

    res = agent_for(comps, Down([])).ask("anything")
    assert res.error == "llm unreachable" and "unavailable" in res.answer


def test_agent_endpoints(comps: Components, tmp_path: Path) -> None:
    script = [tool_call("search_video", {"query": "blue shirt"}), answer("[vid-b 5.0-6.0 s]")]
    fake = FakeLLM(script * 3, cold=True)
    comps.llm = fake
    s = ServiceSettings.model_validate(
        {
            "library_uri": comps.catalog.library_uri,
            "log_json": False,
            "agent_daily_cap": 2,
            "rate_limit_agent_per_min": 60,
            "rate_limit_agent_burst": 10,
        }
    )
    with TestClient(create_app(s, comps)) as c:
        st = c.get("/agent/status").json()
        assert st["configured"] and st["probably_cold"] and st["model"] == "fake-qwen"
        r = c.post("/agent", json={"question": "Where is the blue shirt?"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["cold_start"] and body["citations"][0]["grounded"]
        with c.stream("POST", "/agent/stream", json={"question": "blue shirt?"}) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            events = [
                json.loads(line[6:]) for line in resp.iter_lines() if line.startswith("data: ")
            ]
        types = [e["type"] for e in events]
        assert types[0] == "step" and "tool" in types and types[-1] == "answer"
        assert events[-1]["result"]["citations"][0]["video_id"] == "vid-b"
        # The daily cap (2) is used up by the two questions above.
        r = c.post("/agent", json={"question": "again"})
        assert r.status_code == 429 and "daily limit" in r.json()["detail"]
        assert c.post("/agent", json={"question": ""}).status_code == 422
        m = c.get("/metrics").text
        assert "vq_agent_steps_count" in m and "vq_llm_cold_starts_total 1.0" in m
    comps.llm = None
    with TestClient(create_app(s, comps)) as c:
        assert c.post("/agent", json={"question": "x"}).status_code == 503


def test_llm_budget_blocks_the_agent(comps: Components) -> None:
    comps.llm = FakeLLM([answer("unused")])
    s = ServiceSettings.model_validate(
        {"library_uri": comps.catalog.library_uri, "log_json": False, "llm_budget_usd": 0.0}
    )
    with TestClient(create_app(s, comps)) as c:
        r = c.post("/agent", json={"question": "anything"})
        assert r.status_code == 429 and "budget for this month" in r.json()["detail"]
        assert c.get("/agent/status").json()["budget"]["budget_usd"] == 0.0
        assert c.get("/search", params={"q": "red jacket"}).status_code == 200  # search still works
    comps.llm = None
