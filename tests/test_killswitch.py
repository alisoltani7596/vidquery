"""The budget kill switch (infra/functions/killswitch): decision and the Cloud Run API calls."""

from __future__ import annotations

import base64
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("google.auth")

MAIN = Path(__file__).resolve().parents[1] / "infra" / "functions" / "killswitch" / "main.py"


@pytest.fixture(scope="module")
def ks() -> types.ModuleType:
    ff = types.ModuleType("functions_framework")
    ff.cloud_event = lambda fn: fn  # type: ignore[attr-defined]
    sys.modules.setdefault("functions_framework", ff)
    spec = importlib.util.spec_from_file_location("killswitch_main", MAIN)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Resp:
    def __init__(self, status: int, body: dict[str, Any]) -> None:
        self.status_code = status
        self._body = body

    def json(self) -> dict[str, Any]:
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class Session:
    def __init__(self, scaling: dict[str, Any] | None, status: int = 200) -> None:
        self.scaling = scaling
        self.status = status
        self.patches: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    def get(self, url: str, timeout: float) -> Resp:
        return Resp(self.status, {"scaling": self.scaling} if self.scaling is not None else {})

    def patch(self, url: str, params: dict[str, Any], json: dict[str, Any], timeout: float) -> Resp:
        self.patches.append((url, params, json))
        return Resp(200, {"name": "operations/1"})


def test_decide(ks: types.ModuleType) -> None:
    assert not ks.decide({"costAmount": 9.99, "budgetAmount": 20})
    assert ks.decide({"costAmount": 20.0, "budgetAmount": 20})
    assert ks.decide({"costAmount": 25.5, "budgetAmount": 20.0, "alertThresholdExceeded": 1.0})
    assert not ks.decide({"costAmount": 5})  # no budget amount: never act


def test_stop_service(ks: types.ModuleType) -> None:
    name = "projects/p/locations/us-central1/services/vidquery-llm"
    s = Session({"scalingMode": "AUTOMATIC"})
    assert ks.stop_service(s, name)["status"] == "stopped"
    url, params, body = s.patches[0]
    assert url.endswith(name) and params == {"updateMask": "scaling"}
    assert body == {"scaling": {"scalingMode": "MANUAL", "manualInstanceCount": 0}}
    done = Session({"scalingMode": "MANUAL", "manualInstanceCount": 0})
    assert ks.stop_service(done, name)["status"] == "already-stopped" and not done.patches
    assert ks.stop_service(Session(None, status=404), name)["status"] == "absent"


def test_handler_ignores_spend_under_budget(
    ks: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    called: list[str] = []
    monkeypatch.setattr(ks, "stop_service", lambda *a: called.append("stop") or {})
    data = base64.b64encode(json.dumps({"costAmount": 10, "budgetAmount": 20}).encode())
    event = types.SimpleNamespace(data={"message": {"data": data}})
    ks.on_budget(event)
    assert called == []
