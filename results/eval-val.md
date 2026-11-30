# Val tuning (GroOT queries)

2026-11-30, job 7406422. 69 queries; search restricted to MOT17-02, MOT17-04, MOT17-05, MOT17-09, MOT17-10, MOT17-11, MOT17-13.

Chosen: `{"query": {"top_k": 100, "merge_gap_s": 3.0, "max_segment_s": null}, "search_videos": ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09", "MOT17-10", "MOT17-11", "MOT17-13"], "objective": "mean R@1/5/10 over tIoU 0.3 and 0.5 on val; ties: SegHit@10 at 0.3", "verifier": {"mode": "rerank", "alpha": 0.5, "enabled": true, "model": "Qwen/Qwen3.5-4B"}}`

Top 10 retrieval settings:

| top_k | merge_gap_s | max_segment_s | objective | R@1@0.3 | R@5@0.3 | R@10@0.3 | R@1@0.5 | SegHit@10@0.3 |
|---|---|---|---|---|---|---|---|---|
| 100 | 3.000 | – | 0.360 | 0.275 | 0.522 | 0.594 | 0.145 | 0.506 |
| 500 | 1.000 | – | 0.357 | 0.246 | 0.464 | 0.551 | 0.145 | 0.506 |
| 100 | 2.000 | – | 0.353 | 0.275 | 0.507 | 0.580 | 0.145 | 0.518 |
| 500 | 1.500 | – | 0.353 | 0.232 | 0.464 | 0.551 | 0.159 | 0.494 |
| 1000 | 1.000 | – | 0.353 | 0.246 | 0.449 | 0.536 | 0.145 | 0.494 |
| 1000 | 1.500 | – | 0.353 | 0.232 | 0.464 | 0.551 | 0.159 | 0.494 |
| 200 | 2.000 | – | 0.348 | 0.246 | 0.478 | 0.594 | 0.145 | 0.506 |
| 300 | 1.500 | 16.000 | 0.348 | 0.246 | 0.493 | 0.594 | 0.130 | 0.529 |
| 100 | 3.000 | 16.000 | 0.345 | 0.261 | 0.536 | 0.609 | 0.101 | 0.518 |
| 300 | 1.500 | – | 0.345 | 0.232 | 0.464 | 0.551 | 0.159 | 0.494 |

Verifier sweep (cached p(yes), best retrieval setting):

| mode | alpha | threshold | objective | R@1@0.3 | R@5@0.3 | R@10@0.3 |
|---|---|---|---|---|---|---|
| rerank | 0.250 | – | 0.365 | 0.275 | 0.522 | 0.594 |
| rerank | 0.500 | – | 0.372 | 0.290 | 0.536 | 0.594 |
| rerank | 0.700 | – | 0.365 | 0.261 | 0.536 | 0.594 |
| rerank | 0.850 | – | 0.362 | 0.246 | 0.536 | 0.594 |
| rerank | 1.000 | – | 0.348 | 0.188 | 0.536 | 0.594 |
| filter | – | 0.100 | 0.343 | 0.188 | 0.536 | 0.580 |
| filter | – | 0.200 | 0.343 | 0.188 | 0.536 | 0.580 |
| filter | – | 0.300 | 0.324 | 0.188 | 0.493 | 0.536 |
| filter | – | 0.500 | 0.316 | 0.188 | 0.478 | 0.507 |
| filter | – | 0.700 | 0.300 | 0.188 | 0.435 | 0.449 |

Verifier latency per query: p50 206 ms, p95 332 ms (622 images).

vLLM GPU memory: Qwen/Qwen3.5-2B 35955 MiB in use at gpu-memory-utilization 0.45 (weights 4.25 GiB, KV cache 29.53 GiB), Qwen/Qwen3.5-4B 36005 MiB in use at gpu-memory-utilization 0.45 (weights 8.61 GiB, KV cache 25.17 GiB).
