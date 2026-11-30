#!/usr/bin/env python
"""Check a running vLLM server for the verifier: the yes/no request returns logprobs, uses one
token and no thinking tokens, a free-text request does not think either, and p(yes) separates an
obvious yes from an obvious no. Prints OK/FAIL lines and the median single-request latency.

    python scripts/vlm_check.py --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3.5-4B
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vidquery.config import VerifierConfig
from vidquery.verify import VLMVerifier, parse_p_yes


def _image() -> np.ndarray:
    img = np.full((384, 384, 3), 255, np.uint8)
    cv2.circle(img, (192, 192), 120, (0, 0, 255), -1)  # BGR red disc on white
    return img


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    verifier = VLMVerifier(VerifierConfig(base_url=args.base_url, model=args.model))
    img = _image()
    results: dict[str, Any] = {"model": args.model}
    failures = []

    def check(name: str, ok: bool, detail: str) -> None:
        print(f"{'OK  ' if ok else 'FAIL'}  {name}: {detail}", flush=True)
        results[name] = {"ok": ok, "detail": detail}
        if not ok:
            failures.append(name)

    check("health", verifier.health(), args.base_url)
    resp = verifier.client.post(
        "/chat/completions", json=verifier.build_request("a red circle", img)
    ).json()
    choice = resp["choices"][0]
    content = (choice.get("message") or {}).get("content") or ""
    reasoning = (choice.get("message") or {}).get("reasoning_content") or ""
    top = ((choice.get("logprobs") or {}).get("content") or [{}])[0].get("top_logprobs") or []
    check("logprobs", bool(top), f"{len(top)} top logprobs, first {[t['token'] for t in top[:4]]}")
    tokens = resp.get("usage", {}).get("completion_tokens")
    check("one token", tokens == 1, f"completion_tokens={tokens}, answer {content!r}")
    check("no thinking (yes/no)", "<think>" not in content and not reasoning, repr(content[:40]))
    p_yes = parse_p_yes(resp)
    p_no_case = verifier.score_image("a blue square", img)
    check("p(yes) separates", p_yes > 0.5 > p_no_case, f"red circle {p_yes:.3f}, blue square "
          f"{p_no_case:.3f}")  # fmt: skip

    body = verifier.build_request("a red circle", img)
    body["messages"][0]["content"][1]["text"] = "Describe the image in one sentence."
    body.update(max_tokens=64, logprobs=False)
    body.pop("top_logprobs")
    free = verifier.client.post("/chat/completions", json=body).json()["choices"][0]["message"]
    text = free.get("content") or ""
    check("no thinking (free text)", "<think>" not in text and not free.get("reasoning_content"),
          repr(text[:80]))  # fmt: skip

    times = []
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        verifier.score_image("a red circle", img)
        times.append((time.perf_counter() - t0) * 1000)
    results["latency_ms_median"] = statistics.median(times)
    print(f"single request latency: median {statistics.median(times):.1f} ms over {len(times)}")
    if args.out:
        args.out.write_text(json.dumps(results, indent=1))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
