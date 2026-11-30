# Retrieval eval: GroOT queries, MOT17 test split

2026-11-30, job 7406422. 97 queries; search restricted to MOT17-02, MOT17-04, MOT17-05, MOT17-09, MOT17-10, MOT17-11, MOT17-13.

Settings frozen on val (eval-params.yaml): `{"top_k": 100, "merge_gap_s": 3.0, "max_segment_s": null}`
Verifier: `{"mode": "rerank", "alpha": 0.5, "enabled": true, "model": "Qwen/Qwen3.5-4B"}`

| setting | tIoU | R@1 | R@5 | R@10 | SegHit@10 | MRR | p50 ms |
|---|---|---|---|---|---|---|---|
| embedding only | 0.3 | 0.247 | 0.505 | 0.557 | 0.391 | 0.348 | 10.8 |
| embedding only | 0.5 | 0.227 | 0.433 | 0.464 | 0.326 | 0.306 | 10.8 |
| with VLM verifier | 0.3 | 0.299 | 0.515 | 0.557 | 0.391 | 0.393 | 201.7 |
| with VLM verifier | 0.5 | 0.278 | 0.443 | 0.464 | 0.326 | 0.348 | 201.7 |

Verifier latency: p50 190 ms and p95 254 ms per query; 21.1 ms per image on average (868 images, concurrent requests).

vLLM GPU memory: Qwen/Qwen3.5-2B 35955 MiB in use at gpu-memory-utilization 0.45 (weights 4.25 GiB, KV cache 29.53 GiB), Qwen/Qwen3.5-4B 36005 MiB in use at gpu-memory-utilization 0.45 (weights 8.61 GiB, KV cache 25.17 GiB).
