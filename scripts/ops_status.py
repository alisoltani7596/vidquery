#!/usr/bin/env python
"""Report whether the live demo's observability and cost guardrails are in place and working.

Reads the GCP APIs with the caller's gcloud credentials and prints a markdown table:
uptime-check pass rate, data in the log-based metrics, recent traces, alert policies and their
notification channels, the dashboard, the budget and its thresholds, the kill-switch function,
and the llm's service-level scaling (manual 0 means the kill switch has fired).

    python scripts/ops_status.py --project vidquery-demo --region us-central1

Only names, counts and settings are printed (the repository's Action logs are public): no
email addresses, IPs or queries.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
from collections.abc import Callable
from typing import Any

import httpx

MON = "https://monitoring.googleapis.com/v3"
DASH = "https://monitoring.googleapis.com/v1"  # dashboards are only in v1
TRACE = "https://cloudtrace.googleapis.com/v1"
RUN = "https://run.googleapis.com/v2"
FUNCS = "https://cloudfunctions.googleapis.com/v2"
BUDGETS = "https://billingbudgets.googleapis.com/v1"
BILLING = "https://cloudbilling.googleapis.com/v1"
LOG_METRICS = ["search_latency", "agent_questions", "agent_steps", "llm_cold_starts"]


def token() -> str:
    out = subprocess.run(
        ["gcloud", "auth", "print-access-token"], check=True, capture_output=True, text=True
    )
    return out.stdout.strip()


def window(hours: float) -> dict[str, str]:
    end = dt.datetime.now(dt.UTC)
    start = end - dt.timedelta(hours=hours)
    return {
        "interval.startTime": start.isoformat().replace("+00:00", "Z"),
        "interval.endTime": end.isoformat().replace("+00:00", "Z"),
    }


def series(c: httpx.Client, project: str, metric_filter: str, hours: float) -> list[Any]:
    params = {"filter": metric_filter, **window(hours), "view": "FULL"}
    r = c.get(f"{MON}/projects/{project}/timeSeries", params=params)
    r.raise_for_status()
    return list(r.json().get("timeSeries", []))


def point_values(ts: list[Any]) -> list[Any]:
    vals = []
    for s in ts:
        for p in s.get("points", []):
            v = p["value"]
            vals.append(next(iter(v.values())))
    return vals


def check_uptime(c: httpx.Client, project: str) -> str:
    ts = series(c, project, 'metric.type="monitoring.googleapis.com/uptime_check/check_passed"', 24)
    vals = point_values(ts)
    if not vals:
        return "no uptime results in 24 h"
    passed = sum(1 for v in vals if v is True)
    return f"{passed}/{len(vals)} checks passed in 24 h"


def check_log_metrics(c: httpx.Client, project: str) -> str:
    out = []
    for m in LOG_METRICS:
        f = f'metric.type="logging.googleapis.com/user/vidquery/{m}"'
        n = len(point_values(series(c, project, f, 24)))
        out.append(f"{m}: {n} points")
    return ", ".join(out) + " (24 h)"


def check_traces(c: httpx.Client, project: str) -> str:
    params: dict[str, str | int] = {
        "startTime": window(24)["interval.startTime"],
        "pageSize": 100,
        "view": "MINIMAL",
    }
    r = c.get(f"{TRACE}/projects/{project}/traces", params=params)
    r.raise_for_status()
    n = len(r.json().get("traces", []))
    return f"{n}{'+' if n == 100 else ''} traces in 24 h"


def check_alerts(c: httpx.Client, project: str) -> str:
    r = c.get(f"{MON}/projects/{project}/alertPolicies")
    r.raise_for_status()
    pols = r.json().get("alertPolicies", [])
    enabled = [p for p in pols if p.get("enabled")]
    with_channel = [p for p in enabled if p.get("notificationChannels")]
    names = "; ".join(sorted(p["displayName"] for p in enabled))
    return f"{len(enabled)} enabled, {len(with_channel)} with a notification channel: {names}"


def check_channels(c: httpx.Client, project: str) -> str:
    r = c.get(f"{MON}/projects/{project}/notificationChannels")
    r.raise_for_status()
    chans = r.json().get("notificationChannels", [])
    kinds = [f"{ch['type']} ({ch.get('verificationStatus', 'n/a').lower()})" for ch in chans]
    return ", ".join(kinds) or "none (budget emails still go to billing admins)"


def check_dashboard(c: httpx.Client, project: str) -> str:
    r = c.get(f"{DASH}/projects/{project}/dashboards")
    r.raise_for_status()
    dashes = r.json().get("dashboards", [])
    mine = [d for d in dashes if d.get("displayName") == "vidquery demo"]
    if not mine:
        return "missing"
    tiles = len(mine[0].get("mosaicLayout", {}).get("tiles", []))
    return f"'vidquery demo', {tiles} tiles"


def check_budget(c: httpx.Client, project: str) -> str:
    r = c.get(f"{BILLING}/projects/{project}/billingInfo")
    r.raise_for_status()
    account = r.json().get("billingAccountName")
    if not account:
        return "project has no billing account"
    r = c.get(f"{BUDGETS}/{account}/budgets")
    r.raise_for_status()
    for b in r.json().get("budgets", []):
        if b.get("displayName") != "vidquery-demo monthly":
            continue
        amt = b["amount"]["specifiedAmount"]
        th = ", ".join(f"{t['thresholdPercent']:.0%}" for t in b.get("thresholdRules", []))
        credits = b.get("budgetFilter", {}).get("creditTypesTreatment", "?")
        topic = "Pub/Sub" if b.get("notificationsRule", {}).get("pubsubTopic") else "no Pub/Sub"
        return f"{amt.get('units')} {amt.get('currencyCode')}/month, at {th}, {credits}, {topic}"
    return "missing"


def check_killswitch(c: httpx.Client, project: str, region: str) -> str:
    r = c.get(f"{FUNCS}/projects/{project}/locations/{region}/functions/vidquery-killswitch")
    if r.status_code == 404:
        return "missing"
    r.raise_for_status()
    f = r.json()
    trig = f.get("eventTrigger", {}).get("pubsubTopic", "").rsplit("/", 1)[-1]
    return f"{f.get('state')}, trigger topic {trig}"


def check_llm_scaling(c: httpx.Client, project: str, region: str) -> str:
    r = c.get(f"{RUN}/projects/{project}/locations/{region}/services/vidquery-llm")
    if r.status_code == 404:
        return "llm not deployed"
    r.raise_for_status()
    sc = r.json().get("scaling", {})
    mode = sc.get("scalingMode", "AUTOMATIC")
    if mode == "MANUAL":
        return f"MANUAL, {sc.get('manualInstanceCount', 0)} instances (kill switch fired?)"
    return "AUTOMATIC (kill switch not fired)"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", default=os.environ.get("GCP_PROJECT", ""))
    p.add_argument("--region", default="us-central1")
    args = p.parse_args()
    if not args.project:
        p.error("--project (or GCP_PROJECT) is required")
    pr, rg = args.project, args.region
    checks: list[tuple[str, Callable[[httpx.Client], str]]] = [
        ("uptime check", lambda c: check_uptime(c, pr)),
        ("log-based metrics", lambda c: check_log_metrics(c, pr)),
        ("traces (OpenTelemetry)", lambda c: check_traces(c, pr)),
        ("alert policies", lambda c: check_alerts(c, pr)),
        ("notification channels", lambda c: check_channels(c, pr)),
        ("dashboard", lambda c: check_dashboard(c, pr)),
        ("budget", lambda c: check_budget(c, pr)),
        ("kill switch", lambda c: check_killswitch(c, pr, rg)),
        ("llm scaling", lambda c: check_llm_scaling(c, pr, rg)),
    ]
    print("| check | status |\n|---|---|")
    failed = 0
    with httpx.Client(headers={"Authorization": f"Bearer {token()}"}, timeout=60) as c:
        for name, fn in checks:
            try:
                status = fn(c)
            except httpx.HTTPStatusError as e:
                failed += 1
                status = f"error: HTTP {e.response.status_code} from {e.request.url.host}"
            print(f"| {name} | {status} |")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
