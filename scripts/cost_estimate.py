#!/usr/bin/env python
"""Monthly cost estimate for the GCP demo, from catalog list prices and stated usage.

    python scripts/cost_estimate.py --api-cpu 2 --api-memory-gib 4 --questions-per-day 10

Prices are the Cloud Billing Catalog list prices for us-central1 (scripts/gcp_prices.py,
pulled 2026-12-01). Free tiers are applied once per billing account, as Google does: Cloud Run
180,000 vCPU-s, 360,000 GiB-s and 2M requests (request-based billing); Cloud Storage 5 GiB of
US regional Standard storage and 100 GiB of egress; Artifact Registry 0.5 GiB; logging 50 GiB;
uptime checks 1M; Trace 2.5M spans. Prints a markdown table for both llm modes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

# Catalog list prices, us-central1, USD (2026-12-01).
RUN_REQ_CPU = 0.000024  # Services CPU (Request-based billing), per vCPU-second
RUN_REQ_MEM = 0.0000025  # Services Memory (Request-based billing), per GiB-second
RUN_INST_CPU = 0.000018  # Services CPU (Instance-based billing), per vCPU-second
RUN_INST_MEM = 0.000002  # Services Memory (Instance-based billing), per GiB-second
L4_NO_ZR = 0.0001867  # NVIDIA L4 GPU with no zonal redundancy, per second
GCS_STD = 0.02  # Standard Storage US Regional, per GiB-month after 5 GiB
AR_STORAGE = 0.10  # Artifact Registry Storage, per GiB-month after 0.5 GiB
FREE_VCPU_S, FREE_GIB_S = 180_000, 360_000


@dataclass
class Usage:
    searches_per_day: float = 100
    questions_per_day: float = 10
    other_requests_per_day: float = 100  # page loads, /videos, /locate, maps
    uptime_checks_per_day: float = 3 * 4 * 24  # 3 regions every 15 min
    api_cold_starts_per_day: float = 5
    api_startup_s: float = 40  # GCS download + ONNX load, billed
    search_s: float = 0.4
    other_s: float = 0.1
    agent_cpu_s: float = 60  # api request open while the llm works (CPU fallback)
    agent_gpu_s: float = 15  # same, warm GPU
    llm_cpu_active_s: float = 60  # llama.cpp busy time per question
    llm_cpu_cold_starts_per_day: float = 2
    llm_cpu_startup_s: float = 45
    gpu_sessions_per_day: float = 1  # wake-ups of the L4 service
    gpu_session_s: float = 3 * 60 + 5 * 60 + 15 * 60  # start-up + use + idle tail


def estimate(
    u: Usage, api_cpu: float, api_mem: float, mode: str, days: float = 30.4
) -> dict[str, float]:
    agent_s = u.agent_gpu_s if mode == "gpu" else u.agent_cpu_s
    api_s = days * (
        u.uptime_checks_per_day * 0.1
        + u.searches_per_day * u.search_s
        + u.other_requests_per_day * u.other_s
        + u.questions_per_day * agent_s
        + u.api_cold_starts_per_day * u.api_startup_s
    )
    vcpu_s = api_s * api_cpu
    gib_s = api_s * api_mem
    out: dict[str, float] = {}
    llm = 0.0
    if mode == "cpu":
        llm_s = days * (
            u.questions_per_day * u.llm_cpu_active_s
            + u.llm_cpu_cold_starts_per_day * u.llm_cpu_startup_s
        )
        vcpu_s += llm_s * 8
        gib_s += llm_s * 8
    elif mode == "gpu":
        hours = days * u.gpu_sessions_per_day * u.gpu_session_s / 3600
        llm = hours * 3600 * (L4_NO_ZR + 4 * RUN_INST_CPU + 16 * RUN_INST_MEM)
        out["gpu_hours"] = hours
    out["run_request_based_list"] = vcpu_s * RUN_REQ_CPU + gib_s * RUN_REQ_MEM
    out["run_request_based"] = (
        max(0.0, vcpu_s - FREE_VCPU_S) * RUN_REQ_CPU + max(0.0, gib_s - FREE_GIB_S) * RUN_REQ_MEM
    )
    out["llm_gpu"] = llm
    storage_gib = 2.74 + 1.5 + 0.05 + 0.1 + (1.95 if mode == "cpu" else 9.3 if mode == "gpu" else 0)
    out["gcs"] = max(0.0, storage_gib - 5) * GCS_STD
    out["artifact_registry"] = max(0.0, 1.2 + (0.15 if mode == "cpu" else 0) - 0.5) * AR_STORAGE
    out["other"] = 0.0  # logging, monitoring, uptime, trace, pub/sub, function, egress: free tiers
    out["total"] = out["run_request_based"] + llm + out["gcs"] + out["artifact_registry"]
    out["total_without_free_tier"] = (
        out["run_request_based_list"] + llm + out["gcs"] + out["artifact_registry"]
    )
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--api-cpu", type=float, default=2)
    p.add_argument("--api-memory-gib", type=float, default=4)
    p.add_argument("--questions-per-day", type=float, default=10)
    p.add_argument("--searches-per-day", type=float, default=100)
    p.add_argument("--gpu-sessions-per-day", type=float, default=1)
    args = p.parse_args()
    u = Usage(
        searches_per_day=args.searches_per_day,
        questions_per_day=args.questions_per_day,
        gpu_sessions_per_day=args.gpu_sessions_per_day,
    )
    rows = {m: estimate(u, args.api_cpu, args.api_memory_gib, m) for m in ("cpu", "gpu")}
    print("| item | llm on CPU (llama.cpp) | llm on L4 (vLLM) |\n|---|---|---|")
    for key, label in [
        ("run_request_based", "Cloud Run request-based (api + CPU llm), after free tier"),
        ("llm_gpu", "Cloud Run L4 instance time (GPU + 4 vCPU + 16 GiB)"),
        ("gcs", "Cloud Storage"),
        ("artifact_registry", "Artifact Registry"),
        ("other", "Logging, monitoring, uptime, trace, Pub/Sub, function, egress"),
        ("total", "**Total**"),
        ("total_without_free_tier", "Total without the Cloud Run free tier"),
    ]:
        print(f"| {label} | ${rows['cpu'][key]:.2f} | ${rows['gpu'][key]:.2f} |")
    print(f"\nGPU hours/month: {rows['gpu']['gpu_hours']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
