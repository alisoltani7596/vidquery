#!/usr/bin/env python
"""Run the agent eval (data/agent_eval.jsonl) against a live api and write results.

    python scripts/agent_eval.py --url https://vidquery-api-xxxx.run.app \
        --md results/agent-eval.md --json results/agent-eval.json

Questions are sent one at a time to POST /agent; 429s (per-IP limit) are waited out using
Retry-After. The CI version of this eval runs the same scoring with a mocked LLM
(tests/test_agent_eval.py).
"""

from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path
from typing import Any

import httpx

from vidquery.service.agent_eval import dump, load_items, markdown, score, summarize


def ask(client: httpx.Client, url: str, question: str, max_wait_s: float = 600) -> dict[str, Any]:
    deadline = time.monotonic() + max_wait_s
    dropped = 0
    while True:
        try:
            r = client.post(f"{url}/agent", json={"question": question})
        except (httpx.RemoteProtocolError, httpx.ConnectError):
            # A pooled keep-alive connection closed by a proxy on the way: retry once. The api
            # may then count the question twice against its daily cap, which is harmless here.
            dropped += 1
            if dropped > 1:
                raise
            time.sleep(5)
            continue
        if r.status_code == 429 and time.monotonic() < deadline:
            if "Retry-After" not in r.headers:  # a cap or budget refusal, not the rate limit
                raise SystemExit(f"agent refused: {r.json().get('detail', r.text)}")
            time.sleep(float(r.headers.get("Retry-After", "15")) + 1)
            continue
        r.raise_for_status()
        data: dict[str, Any] = r.json()
        return data


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--url", required=True, help="api base URL")
    p.add_argument("--items", default="data/agent_eval.jsonl")
    p.add_argument("--md", default="results/agent-eval.md")
    p.add_argument("--json", default="results/agent-eval.json")
    p.add_argument("--only", nargs="*", help="Question ids to run")
    args = p.parse_args()

    url = args.url.rstrip("/")
    items = [i for i in load_items(args.items) if not args.only or i.id in args.only]
    with httpx.Client(timeout=httpx.Timeout(300.0, connect=15.0)) as client:
        status = client.get(f"{url}/agent/status").json()
        health = client.get(f"{url}/health").json()
        rows = []
        for item in items:
            result = ask(client, url, item.question)
            row = score(item, result)
            row["answer"] = result.get("answer")
            rows.append(row)
            print(
                f"{item.id}: passed={row['passed']} tools={row['tools_called']} "
                f"{row['total_ms'] / 1000:.1f}s",
                flush=True,
            )
    summary = summarize(rows)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M UTC")
    header = (
        f"# Agent eval ({stamp})\n\n{len(items)} questions from `{args.items}` against the live "
        f"api; model `{status.get('model')}`, store `{health['startup']['store']['backend']}`. "
        "Search questions use GroOT val-split queries (the test split is not used)."
    )
    md = markdown(rows, summary, header)
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text(md + "\n")
    if args.json:
        dump(args.json, rows, summary)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
