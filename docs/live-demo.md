# Live demo on GCP

**<https://vidquery-api-cpzdhif7ta-uc.a.run.app>**

The demo searches a fixed library: 7 MOT17 street videos and 4 Wikimedia Commons videos, 5,190 frame and person-crop vectors in all. You can:

* type a description and get matching moments, with person boxes drawn over the clip;
* ask the agent a question in chat and get an answer with clickable citations;
* see a coarse guess of where each video was filmed on a map.

Both services scale to zero. When no api instance is running, the first search waits for a cold start of about 40–50 s. When the llm has been idle for 15 minutes, the next agent answer takes 1–2.5 minutes while it loads.

```mermaid
flowchart LR
    B[Browser] -- "search · agent · locate" --> API
    B -- "mp4s, thumbnails" --> MEDIA[(media bucket<br/>public read)]
    subgraph GCP["GCP, us-central1"]
        API["api · Cloud Run<br/>FastAPI + UI · 2 vCPU / 6 GiB · 0-2 instances<br/>SigLIP 2 text tower, FP16 ONNX on CPU<br/>LanceDB, copied from GCS at start"]
        LLM["llm · Cloud Run, private · 0-1 instance<br/>llama.cpp, Qwen3.5-2B Q4_K_M, 8 vCPU<br/>(or vLLM on an L4)"]
        LIB[(library bucket, private<br/>Lance table · text encoder<br/>captions · GGUF weights)]
        API -- "OpenAI API + ID token" --> LLM
        LIB -- "FUSE mount" --> API
        LIB -- "FUSE mount" --> LLM
        BUD["budget, 20/month<br/>alerts at 50 / 90 / 100%"] --> PS[Pub/Sub] --> KS[kill-switch function]
        KS -. "scaling → 0" .-> LLM
        API --> OBS["Logging · Trace · Monitoring<br/>dashboard · uptime check · alerts"]
    end
    GH["GitHub Actions<br/>CI → deploy → smoke test"] -- "WIF, no keys" --> TF["Terraform<br/>state in GCS"] --> GCP
```

* **Search.** `GET /search` encodes the text with the SigLIP 2 text tower and runs a LanceDB vector search. The text tower is FP16 ONNX on onnxruntime's CPU provider; FP16 keeps 0.999 of FP32's top-10 hits, while dynamic INT8 keeps only 0.70 ([`results/text-encoder.md`](../results/text-encoder.md)). Hits are merged into time segments the same way as the offline pipeline. Hits under a cosine floor of 0.095 are dropped, so a description of someone who is not there returns nothing. Each segment's box follows the person of its best crop through the segment. Both settings were tuned on val queries against MOT17 ground truth ([`results/search-tuning.md`](../results/search-tuning.md)).
* **Agent.** `POST /agent` (streamed as `/agent/stream`) is a plain tool loop of at most 6 steps. It has 5 tools: `search_video`, `get_segment`, `verify_segment` (a yes/no VLM check on one frame), `locate_video` and `list_videos`. Answers cite moments as `[video_id start-end s]` and are checked against what the tools returned. Questions that ask who someone is are refused before the model sees them.
* **Ops.**
  * Infrastructure is Terraform, with state in GCS.
  * GitHub Actions deploys through Workload Identity Federation, then smoke-tests the service.
  * Logs are JSON with OpenTelemetry traces. Log-based metrics feed a dashboard, an uptime check and four alert policies (down, 5xx, p95 > 5 s, llm up for over an hour).
  * The runbook is [`docs/runbook.md`](runbook.md).

Measured on the live service (2026-12-08 to 2026-12-12):

| | |
|---|---|
| api cold start (scaled to zero → first `/health` answered) | 41–51 s, median 41 s, over 3 forced cold starts (2026-12-12); the first `/search` followed within 2 s. The server is ready 32–42 s after its process starts; loading the FP16 text encoder takes 26–27 s of that |
| warm `/search`, text not seen before (encoder runs) | p50 750 ms, p95 980 ms (52 requests, 0 failures) |
| warm `/search`, repeated text (per-instance embedding cache) | p50 130 ms, p95 860 ms (44 requests, 0 failures) |
| agent answer, warm llm | p50 14.5 s, p95 69.5 s (the slowest question makes 9 tool calls) |
| agent eval, 20 questions | 12 / 20 passed. Search returned an expected segment for every search question, but answers cited one in only 7 of 13 cases ([`results/agent-eval.md`](../results/agent-eval.md)) |

Cold starts come from `scripts/coldstart.py`, which holds the service at zero instances for 15 s, switches it back to automatic scaling and times the first request from that switch; a run counts only if the instance started after it. The load test (`scripts/loadtest/locustfile.py`) runs 4 minutes under the per-IP limit. Both run in the **Ops checks** workflow.

**Cost.** List prices for us-central1 from the Cloud Billing Catalog API, with usage assumed at 100 searches and 10 agent questions a day (`scripts/cost_estimate.py`):

| per month | llm on CPU (live) | llm on an L4 |
|---|---|---|
| Cloud Run, after the free tier | $0.99 | $12.20 (11.7 GPU-hours) |
| Storage and registry | $0.11 | $0.24 |
| Logging, monitoring, trace, Pub/Sub | $0.00 | $0.00 |
| **Total** | **$1.10** | **$12.44** |
| Total without the Cloud Run free tier | $6.24 | $13.26 |

**Guardrails.**
* A budget of 20 per month, in the billing account's currency (CAD), alerts at 50%, 90% and 100%. At 100% a Pub/Sub-triggered function scales the llm to zero; search keeps working.
* `/search`: 30 requests per minute per IP.
* `/agent`: 4 per minute per IP (burst 2), 200 per day in total (a counter in GCS), at most 6 steps, at most 2 llm cold starts per day.
* Request bodies are capped at 16 KB. The api runs at most 2 instances and the llm at most 1.

The demo shows public footage of real people. It describes what people look like and do, refuses to say who they are, and keeps locations coarse (25 km at the finest, see [Responsible use](geolocation.md#responsible-use)). MOT17 content is CC BY-NC-SA 3.0, and each Commons video keeps its own licence, credited in the page footer.
