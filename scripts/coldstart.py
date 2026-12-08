#!/usr/bin/env python
"""Measure the api's cold start on Cloud Run.

A deploy leaves a warm instance behind (Cloud Run starts one to check the new revision), so a
new revision does not give a cold start. Instead each run stops every instance by switching the
service to manual scaling with 0 instances (the same call the budget kill switch makes), switches
back to automatic scaling, and times the first /health and /search. /health's uptime tells
whether that request really started a fresh process (an uptime check can sneak in first); the
instance's own startup report (model load, vector store, warm-up) comes from /health too.

Right after the switch back, some of Google's front ends still hold the old setting for a few
seconds and answer 500 without forwarding the request (seen on the first live run: the 500s are
absent from the service's request log). The probe waits SETTLE_S before the first request and
retries such 500s, reporting how many it needed.

    python scripts/coldstart.py --project vidquery-demo --region us-central1 --runs 3

Needs gcloud credentials allowed to update the service. The api is unavailable for a few
seconds during each run.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import time
from typing import Any

import httpx

RUN_API = "https://run.googleapis.com/v2"
SETTLE_S = 30


def access_token() -> str:
    out = subprocess.run(
        ["gcloud", "auth", "print-access-token"], check=True, capture_output=True, text=True
    )
    return out.stdout.strip()


def wait_operation(client: httpx.Client, op: dict[str, Any], timeout_s: float = 300) -> None:
    deadline = time.monotonic() + timeout_s
    while not op.get("done"):
        if time.monotonic() > deadline:
            raise TimeoutError(f"operation {op.get('name')} not done after {timeout_s}s")
        time.sleep(2)
        op = client.get(f"{RUN_API}/{op['name']}").raise_for_status().json()
    if "error" in op:
        raise RuntimeError(f"operation failed: {op['error']}")


def set_scaling(client: httpx.Client, service: str, scaling: dict[str, Any]) -> None:
    r = client.patch(
        f"{RUN_API}/{service}", params={"updateMask": "scaling"}, json={"scaling": scaling}
    )
    wait_operation(client, r.raise_for_status().json())


def service_url(client: httpx.Client, service: str) -> str:
    return str(client.get(f"{RUN_API}/{service}").raise_for_status().json()["uri"])


def get_retrying(http: httpx.Client, url: str, **kw: Any) -> tuple[httpx.Response, int]:
    """GET, retrying 5xx answers that never reached the service (see the module docstring)."""
    for attempt in range(4):
        r = http.get(url, **kw)
        if r.status_code < 500 or attempt == 3:
            return r.raise_for_status(), attempt
        time.sleep(5)
    raise AssertionError("unreachable")


def one_run(gcp: httpx.Client, http: httpx.Client, service: str, url: str) -> dict[str, Any]:
    set_scaling(gcp, service, {"scalingMode": "MANUAL", "manualInstanceCount": 0})
    try:
        time.sleep(15)  # let the stopped instances go away
    finally:
        set_scaling(gcp, service, {"scalingMode": "AUTOMATIC"})
    # The scaling change reaches Google's front ends over a few seconds; until then some of them
    # answer 500 without forwarding the request (nothing in the service's request log).
    time.sleep(SETTLE_S)
    t0 = time.perf_counter()
    health_r, health_retries = get_retrying(http, f"{url}/health")
    t_health = time.perf_counter() - t0
    health = health_r.json()
    t0 = time.perf_counter()
    search, search_retries = get_retrying(
        http, f"{url}/search", params={"q": "a man in a white sweater"}
    )
    t_search = time.perf_counter() - t0
    return {
        "first_health_s": round(t_health, 2),
        "first_search_s": round(t_search, 2),
        "search_timings_ms": search.json().get("timings_ms"),
        "retries": health_retries + search_retries,
        # A fresh process has been up for less time than this request took.
        "cold": health["uptime_s"] <= t_health + 2,
        "uptime_s": health["uptime_s"],
        "startup": health["startup"],
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", default=os.environ.get("GCP_PROJECT", ""))
    p.add_argument("--region", default="us-central1")
    p.add_argument("--service", default="vidquery-api")
    p.add_argument("--runs", type=int, default=3)
    args = p.parse_args()
    if not args.project:
        p.error("--project (or GCP_PROJECT) is required")
    service = f"projects/{args.project}/locations/{args.region}/services/{args.service}"
    headers = {"Authorization": f"Bearer {access_token()}"}
    runs = []
    with httpx.Client(headers=headers, timeout=60) as gcp, httpx.Client(timeout=300) as http:
        url = service_url(gcp, service)
        for _ in range(args.runs):
            run = one_run(gcp, http, service, url)
            runs.append(run)
            print(json.dumps(run), flush=True)
    cold = [r for r in runs if r["cold"]]
    summary: dict[str, Any] = {"runs": len(runs), "cold_runs": len(cold)}
    if cold:
        summary["cold_first_health_s_median"] = statistics.median(r["first_health_s"] for r in cold)
        summary["cold_first_search_s_median"] = statistics.median(r["first_search_s"] for r in cold)
        summary["ready_after_process_start_s_median"] = statistics.median(
            r["startup"]["ready_after_process_start_s"] for r in cold
        )
    print(json.dumps(summary))
    return 0 if cold else 1


if __name__ == "__main__":
    raise SystemExit(main())
