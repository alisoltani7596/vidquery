"""Warm-path load test for /search (Locust).

    locust -f scripts/loadtest/locustfile.py --host https://<api> --headless \
        -u 1 -r 1 -t 4m --csv results/loadtest

One user at 0.4 requests/s stays under the api's per-IP limit (30/min), so the numbers are
latency, not throttling. Queries are GroOT val-split descriptions plus a few generic ones.
"""

from __future__ import annotations

import random

from locust import HttpUser, constant_throughput, task

QUERIES = [
    "a man in a white sweater",
    "man with black hoodie with brown pants and red backpack",
    "woman wearing pink shirt and black pants",
    "woman carrying a red bag",
    "man wearing green striped shirt",
    "woman walking down the street carrying two bags",
    "man standing and using phone",
    "woman wearing all black and holding a green bag",
    "a person riding a bicycle",
    "people crossing the street",
    "a man in a black suit",
    "a child holding hands with an adult",
]


class SearchUser(HttpUser):
    wait_time = constant_throughput(0.4)

    def on_start(self) -> None:
        self.client.get("/health", name="/health (warm-up)")

    @task
    def search(self) -> None:
        q = random.choice(QUERIES)
        with self.client.get(
            "/search", params={"q": q, "k": 10}, name="/search", catch_response=True
        ) as resp:
            if resp.status_code == 429:
                resp.failure("rate limited")
            elif resp.status_code == 200 and not resp.json().get("segments"):
                resp.failure("no segments")
