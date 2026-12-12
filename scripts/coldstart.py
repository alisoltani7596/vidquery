#!/usr/bin/env python
"""Measure the api's cold start on Cloud Run.

A deploy leaves a warm instance behind (Cloud Run starts one to check the new revision), so a
new revision does not give a cold start. Instead each run stops every instance by switching the
service to manual scaling with 0 instances (the same call the budget kill switch makes), then
switches back to automatic scaling and times /health from that switch, with no wait in between:
Cloud Run may start an instance as soon as the switch lands, before any request, so a pause
there measures a warm instance. first_health_s is the cold start as a visitor sees it, from the
moment the service is back until it answers. /health's uptime tells whether the answering
process started after the switch was requested (an uptime check can sneak in first); the
instance's own startup report (model load, vector store, warm-up) comes from /health too. The
first /search is timed after that.

Right after the switch back, some of Google's front ends still hold the old setting for a few
seconds and answer 5xx without forwarding the request (absent from the service's request log).
The probe retries those every RETRY_S, for up to RETRY_FOR_S, and counts them; the retries are
part of first_health_s.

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
RETRY_S = 2.0
RETRY_FOR_S = 180.0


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
    """GET, retrying 5xx answers and dropped connections while the scaling change propagates
    (see the module docstring). Returns the response and the number of retries."""
    deadline = time.monotonic() + RETRY_FOR_S
    retries = 0
    while True:
        try:
            r = http.get(url, **kw)
        except (httpx.ConnectError, httpx.RemoteProtocolError):
            if time.monotonic() > deadline:
                raise
        else:
            if r.status_code < 500 or time.monotonic() > deadline:
                return r.raise_for_status(), retries
        retries += 1
        time.sleep(RETRY_S)


def one_run(gcp: httpx.Client, http: httpx.Client, service: str, url: str) -> dict[str, Any]:
    set_scaling(gcp, service, {"scalingMode": "MANUAL", "manualInstanceCount": 0})
    try:
        time.sleep(15)  # let the stopped instances go away
    finally:
        t_request = time.perf_counter()
        set_scaling(gcp, service, {"scalingMode": "AUTOMATIC"})
    # No pause here: the clock starts as soon as the switch back is done.
    t_switched = time.perf_counter()
    health_r, health_retries = get_retrying(http, f"{url}/health")
    t_answered = time.perf_counter()
    t_health = t_answered - t_switched
    health = health_r.json()
    t0 = time.perf_counter()
    search, search_retries = get_retrying(
        http, f"{url}/search", params={"q": "a man in a white sweater"}
    )
    t_search = time.perf_counter() - t0
    return {
        "switch_s": round(t_switched - t_request, 2),
        "first_health_s": round(t_health, 2),
        "first_search_s": round(t_search, 2),
        "search_timings_ms": search.json().get("timings_ms"),
        "retries": health_retries + search_retries,
        # The answering process started after the switch back was requested.
        "cold": health["uptime_s"] <= t_answered - t_request + 1,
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
