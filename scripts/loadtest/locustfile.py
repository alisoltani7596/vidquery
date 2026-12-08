"""Warm-path load test for /search (Locust).

    locust -f scripts/loadtest/locustfile.py --host https://<api> --headless \
        -u 1 -r 1 -t 4m --csv results/loadtest

One user at 0.4 requests/s stays under the api's per-IP limit (30/min), so the numbers are
latency, not throttling. Half the requests repeat a fixed list (GroOT val-split descriptions plus
a few generic ones), which the api answers from its per-instance query-embedding cache after the
first time: "/search (repeat)". The other half are descriptions composed from parts, each sent
once, so the text encoder runs every time: "/search (new text)".
"""

from __future__ import annotations

import itertools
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


PEOPLE = ["a man", "a woman", "a person", "a boy", "a girl", "an old man", "a young woman"]
WEARING = [
    "in a red jacket",
    "wearing a blue shirt",
    "in a grey coat",
    "with a yellow backpack",
    "wearing white sneakers",
    "in a striped sweater",
    "with a black umbrella",
    "carrying a brown bag",
]
DOING = ["walking", "standing still", "crossing the road", "talking on the phone", "waiting"]


def fresh_queries(seed: int = 0) -> list[str]:
    """280 distinct descriptions, shuffled by ``seed`` (a run sends each at most once)."""
    combos = [f"{p} {w} {d}" for p, w, d in itertools.product(PEOPLE, WEARING, DOING)]
    random.Random(seed).shuffle(combos)
    return combos


class SearchUser(HttpUser):
    wait_time = constant_throughput(0.4)

    def on_start(self) -> None:
        self.client.get("/health", name="/health (warm-up)")
        self.fresh = iter(fresh_queries(random.randrange(1 << 30)))

    @task
    def repeat(self) -> None:
        self._search(random.choice(QUERIES), "/search (repeat)")

    @task
    def new_text(self) -> None:
        self._search(next(self.fresh, random.choice(QUERIES)), "/search (new text)")

    def _search(self, q: str, name: str) -> None:
        with self.client.get(
            "/search", params={"q": q, "k": 10}, name=name, catch_response=True
        ) as resp:
            if resp.status_code == 429:
                resp.failure("rate limited")
            elif resp.status_code == 200 and not resp.json().get("segments"):
                resp.failure("no segments")
