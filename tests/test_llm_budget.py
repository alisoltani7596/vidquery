"""LlmBudget: the api-side estimate of what the llm service costs, and its refusals."""

from __future__ import annotations

import datetime as dt

import pytest

from vidquery.service.guard import DailyCap, JsonState, LlmBudget

T0 = dt.datetime(2026, 12, 1, 10, 0, tzinfo=dt.UTC).timestamp()


class Clock:
    def __init__(self, t: float) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def gpu_budget(clock: Clock, monthly: float = 12.0, wakes: int = 2) -> LlmBudget:
    # 1.05 $/h instance-based; 15 min idle tail; 3 min start-up.
    return LlmBudget(monthly, 1.05, 900.0, 180.0, wakes, JsonState(), clock)


def test_cold_and_warm_calls() -> None:
    clock = Clock(T0)
    b = gpu_budget(clock)
    assert b.admit() == (True, None) and b.status()["asleep"]
    b.record(T0, T0 + 60)  # cold: 180 s start-up + 60 s + 900 s tail
    clock.t = T0 + 120
    st = b.status()
    assert not st["asleep"] and st["wakes_today"] == 1
    assert st["billed_hours"] == pytest.approx((180 + 60 + 900) / 3600, abs=0.01)
    b.record(T0 + 300, T0 + 330)  # warm: extends the tail by 270 s only
    assert b.status()["billed_hours"] == pytest.approx((180 + 60 + 900 + 270) / 3600, abs=0.01)
    assert b.status()["spent_usd"] == pytest.approx((180 + 60 + 900 + 270) / 3600 * 1.05, abs=0.01)


def test_daily_wakes_and_monthly_cap() -> None:
    clock = Clock(T0)
    b = gpu_budget(clock, wakes=2)
    for i in range(2):  # two separate sessions, each after the previous tail ran out
        start = T0 + i * 3600
        b.record(start, start + 30)
    clock.t = T0 + 3 * 3600  # asleep again, both wake-ups used
    ok, why = b.admit()
    assert not ok and "wake-ups are used up" in (why or "")
    clock.t = T0 + 3600 + 60  # still within the second session's tail: allowed
    assert b.admit() == (True, None)

    clock = Clock(T0)
    b = gpu_budget(clock, monthly=1.0, wakes=100)
    b.record(T0, T0 + 3600)  # one hour of use + start-up + tail > $1
    clock.t = T0 + 10_000
    ok, why = b.admit()
    assert not ok and "budget for this month" in (why or "")
    clock.t = dt.datetime(2027, 1, 1, 0, 1, tzinfo=dt.UTC).timestamp()  # new month, new document
    assert b.admit() == (True, None)


def test_request_billing_has_no_tail() -> None:
    clock = Clock(T0)
    cpu = LlmBudget(5.0, 0.76, 0.0, 30.0, 50, JsonState(), clock)
    cpu.record(T0, T0 + 50)
    cpu.record(T0 + 1000, T0 + 1040)
    assert cpu.status()["billed_hours"] == pytest.approx((30 + 50 + 30 + 40) / 3600, abs=0.01)


def test_calls_inside_the_warm_window_are_not_wake_ups() -> None:
    # Request-based billing has no tail, but Cloud Run keeps the instance for ~15 min: the
    # several llm calls of one agent question are one cold start, billed for their own time.
    clock = Clock(T0)
    cpu = LlmBudget(5.0, 0.76, 0.0, 45.0, 1, JsonState(), clock)
    for i in range(6):
        start = T0 + i * 20
        cpu.record(start, start + 10)
    clock.t = T0 + 200
    st = cpu.status()
    assert st["wakes_today"] == 1 and not st["asleep"]
    assert st["billed_hours"] == pytest.approx((45 + 6 * 10) / 3600, abs=0.001)
    clock.t = T0 + 100 + 10 + 900  # warm window over: asleep, and the one wake-up is used
    ok, why = cpu.admit()
    assert not ok and "wake-ups are used up" in (why or "")


def test_daily_cap_on_shared_state() -> None:
    state = JsonState()
    a, b = DailyCap(3, state=state), DailyCap(3, state=state)  # two api instances
    assert [a.take()[0], b.take()[0], a.take()[0], b.take()[0]] == [True, True, True, False]
