#!/usr/bin/env python
"""Measure the api's cold start on Cloud Run.

Forces a fresh instance by rolling out a new revision (an env var change, same image), then
times the first /health and the first /search, and reads the instance's own startup report
(model download, load, warm-up) from /health.

    python scripts/coldstart.py --service vidquery-api --region us-central1 --runs 3
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time

import httpx


def roll(service: str, region: str, i: int) -> str:
    subprocess.run(
        [
            "gcloud",
            "run",
            "services",
            "update",
            service,
            "--region",
            region,
            "--quiet",
            f"--update-env-vars=VQ_COLDSTART_PROBE={int(time.time())}-{i}",
        ],
        check=True,
        capture_output=True,
    )
    url = subprocess.run(
        [
            "gcloud",
            "run",
            "services",
            "describe",
            service,
            "--region",
            region,
            "--format=value(status.url)",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return url


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--service", default="vidquery-api")
    p.add_argument("--region", default="us-central1")
    p.add_argument("--runs", type=int, default=3)
    args = p.parse_args()
    runs = []
    with httpx.Client(timeout=300) as client:
        for i in range(args.runs):
            url = roll(args.service, args.region, i)
            t0 = time.perf_counter()
            health = client.get(f"{url}/health")
            t_health = time.perf_counter() - t0
            health.raise_for_status()
            t0 = time.perf_counter()
            client.get(f"{url}/search", params={"q": "a man in a white sweater"}).raise_for_status()
            t_search = time.perf_counter() - t0
            startup = health.json()["startup"]
            run = {
                "first_health_s": round(t_health, 2),
                "first_search_s": round(t_search, 2),
                "startup": startup,
            }
            runs.append(run)
            print(json.dumps(run), flush=True)
    firsts = [r["first_health_s"] for r in runs]
    print(json.dumps({"cold_start_s_median": statistics.median(firsts), "runs": len(runs)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
