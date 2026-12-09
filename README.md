# vidquery

**Text-to-video person search with VLM verification.** Ask for *"man in a blue shirt walking
left"* and get back time segments with bounding boxes. vidquery samples frames, detects people
with YOLO, embeds full frames and person crops with SigLIP 2, and searches them with FAISS. Hits
are merged into time segments, and an optional small VLM served by vLLM re-checks the top
results with a yes/no question. It is built as a deployment exercise. The detector and image
encoder run interchangeably on PyTorch, ONNX Runtime and TensorRT (FP32/FP16/INT8), with export
scripts, a numerical parity checker, a benchmark harness and a retrieval evaluation. It ships as a
FastAPI service, a CLI, Docker images and Slurm/Apptainer jobs for an H100 cluster, and it runs
live on Cloud Run with an agent on top (see [Live demo](#live-demo)).

A second feature answers *"where was this filmed?"* with a deliberately coarse estimate: GeoCLIP
on sampled frames, aggregated into an area with a confidence radius and alternatives, plus an
optional VLM second opinion and a Leaflet map (see [Where was this filmed?](#where-was-this-filmed)).

## Live demo

**<https://vidquery-api-cpzdhif7ta-uc.a.run.app>**

The demo searches a fixed library: 7 MOT17 street videos and 4 Wikimedia Commons videos, 5,190 frame and person-crop vectors in all. You can:

* type a description and get matching moments, with person boxes drawn over the clip;
* ask the agent a question in chat and get an answer with clickable citations;
* see a coarse guess of where each video was filmed on a map.

Both services scale to zero. When no api instance is running, the first search waits for a cold start of about 45–55 s. When the llm has been idle for 15 minutes, the next agent answer takes 1–2.5 minutes while it loads.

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

* **Search.** `GET /search` encodes the text with the SigLIP 2 text tower and runs a LanceDB vector search. The text tower is FP16 ONNX on onnxruntime's CPU provider; FP16 keeps 0.999 of FP32's top-10 hits, while dynamic INT8 keeps only 0.70 ([`results/text-encoder.md`](results/text-encoder.md)). Hits are merged into time segments with boxes, the same way as the offline pipeline.
* **Agent.** `POST /agent` (streamed as `/agent/stream`) is a plain tool loop of at most 6 steps. It has 5 tools: `search_video`, `get_segment`, `verify_segment` (a yes/no VLM check on one frame), `locate_video` and `list_videos`. Answers cite moments as `[video_id start-end s]` and are checked against what the tools returned. Questions that ask who someone is are refused before the model sees them.
* **Ops.**
  * Infrastructure is Terraform, with state in GCS.
  * GitHub Actions deploys through Workload Identity Federation, then smoke-tests the service.
  * Logs are JSON with OpenTelemetry traces. Log-based metrics feed a dashboard, an uptime check and four alert policies (down, 5xx, p95 > 5 s, llm up for over an hour).
  * The runbook is [`docs/runbook.md`](docs/runbook.md).

Measured on the live service (2026-12-08 and 2026-12-09):

| | |
|---|---|
| api cold start (scaled to zero → first `/search` answered) | 46–56 s, median 56 s, over 3 forced cold starts. The server is ready 29–38 s after its process starts; loading the FP16 text encoder takes 24 s of that |
| warm `/search`, text not seen before (encoder runs) | p50 750 ms, p95 980 ms (52 requests, 0 failures) |
| warm `/search`, repeated text (per-instance embedding cache) | p50 130 ms, p95 860 ms (44 requests, 0 failures) |
| agent answer, warm llm | p50 14.5 s, p95 69.5 s (the slowest question makes 9 tool calls) |
| agent eval, 20 questions | 12 / 20 passed. Search returned an expected segment for every search question, but answers cited one in only 7 of 13 cases ([`results/agent-eval.md`](results/agent-eval.md)) |

Cold starts come from `scripts/coldstart.py`, which scales the service to zero, waits, then times the first request; a run counts only if the instance started after that request. The load test (`scripts/loadtest/locustfile.py`) runs 4 minutes under the per-IP limit. Both run in the **Ops checks** workflow.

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

The demo shows public footage of real people. It describes what people look like and do, refuses to say who they are, and keeps locations coarse (25 km at the finest, see [Responsible use](#responsible-use)). MOT17 content is CC BY-NC-SA 3.0, and each Commons video keeps its own licence, credited in the page footer.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        V[Video / image sequence] --> S[Frame sampler<br/>2 fps]
        S --> D[Person detector<br/>YOLO26-S]
        S --> F[Full frames]
        D --> C[Person crops]
        F --> E[SigLIP 2 image encoder]
        C --> E
    end
    subgraph Backends["Backends (one interface)"]
        PT[PyTorch]
        ORT[ONNX Runtime]
        TRT[TensorRT FP32/FP16/INT8]
    end
    D -.-> Backends
    E -.-> Backends
    E --> I[(FAISS index<br/>frames + crops<br/>+ metadata)]
    Q[Text query] --> T[SigLIP 2 text encoder] --> K[Top-k search]
    I --> K --> M[Merge hits into<br/>time segments + boxes]
    M --> R{Verify?}
    R -- no --> O[Segments with<br/>timestamps + boxes]
    R -- yes --> VLM[VLM yes/no on top crops<br/>Qwen3.5 via vLLM<br/>OpenAI-compatible HTTP] --> RR[Re-rank] --> O
    O --> API[FastAPI /query · CLI · demo GIF/mp4]
```

| Stage | Default | Notes |
|---|---|---|
| Detector | `yolo26s.pt` (Ultralytics YOLO26-S, NMS-free head) | dense-head models (YOLO11/v8) also supported |
| Image/text encoder | `google/siglip2-so400m-patch16-384` | FixRes SigLIP 2: static shapes, so it builds cleanly in TensorRT |
| Index | FAISS `IndexFlatIP` over L2-normalised vectors | frames and crops in two indexes sharing one id space |
| Verifier | `Qwen/Qwen3.5-4B` on vLLM ≥ 0.17 (`Qwen3.5-2B` for low memory) | p(yes) read from first-token logprobs, thinking disabled |

## Quickstart

### 1. Weight-free demo (CPU, about a minute)

Deterministic "colour" models stand in for the detector and encoder, so the whole pipeline runs
without downloading anything:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[cpu,dev]"

python scripts/make_synthetic_data.py --out data/synthetic
vidquery ingest data/synthetic/synthetic.mp4 -c configs/mock.yaml
vidquery query "a person in blue walking left" -c configs/mock.yaml
vidquery demo "a person in red" -c configs/mock.yaml --out results/demo.gif
python scripts/eval_retrieval.py -c configs/mock.yaml --queries data/synthetic/queries.jsonl
```

### 2. Real models

```bash
pip install -e ".[cpu,yolo]"        # or ".[gpu,yolo]" inside the TensorRT container
vidquery ingest path/to/video.mp4    # configs/default.yaml values; weights download on first use
vidquery query "man in a blue shirt walking left" -k 5
vidquery demo "woman with a stroller" --out results/stroller.mp4
```

Switch backends from the config or the command line:

```bash
vidquery export onnx                                   # detector, image + text encoders
vidquery export trt --precisions fp32 fp16             # needs TensorRT + a GPU
vidquery parity --backends onnxruntime tensorrt:fp32 tensorrt:fp16
vidquery ingest video.mp4 --set detector.backend=tensorrt --set encoder.backend=tensorrt \
    --set detector.precision=fp16 --set encoder.precision=fp16
```

### 3. API

```bash
vidquery serve                     # http://localhost:8080/docs
curl -X POST localhost:8080/ingest -H 'content-type: application/json' \
     -d '{"video_path": "/data/videos/cam1.mp4", "background": true}'
curl -X POST localhost:8080/query -H 'content-type: application/json' \
     -d '{"text": "man in a blue shirt walking left", "max_segments": 5, "verify": true}'
curl localhost:8080/health
```

`/query` returns segments (`video_id`, `start`, `end`, `score`, `retrieval_score`,
`verifier_score`) with their hits (`timestamp`, `frame_idx`, `box` as `[x1, y1, x2, y2]` in
source pixels).

### 4. Docker

```bash
docker build -f docker/Dockerfile.cpu -t vidquery:cpu .                 # slim CPU image (CI builds it)
docker build -f docker/Dockerfile.gpu -t vidquery:gpu .                 # FROM nvcr.io/nvidia/tensorrt
docker run --rm --gpus all -p 8080:8080 -v $PWD/data:/data vidquery:gpu serve
```

## Backends, export and parity

| Path | Command | Details |
|---|---|---|
| torch → ONNX | `scripts/export_onnx.py` | dynamic batch; dynamo exporter (opset 18) or TorchScript (opset 17); Ultralytics' exporter for YOLO |
| ONNX → TensorRT | `scripts/build_trt.py --precisions fp32 fp16` | optimisation profile 1/8/32; FP32 builds disable TF32 |
| INT8 (experimental) | `scripts/build_trt.py --precisions int8 --calib <videos>` | entropy calibration on real frames + person-shaped crops; not in the deployed config (see below) |
| Parity | `scripts/parity_check.py` | vs PyTorch FP32. Encoders: max/mean abs, `allclose`, min cosine. Detector: detection F1 on decoded boxes (IoU 0.5, config score threshold) plus max box/score error on matched high-confidence detections. Per-precision tolerances, override with `--tolerances` |

**INT8 is not deployed.** On Fir (TensorRT 10.16) the entropy-calibrated YOLO26 detector agreed
with PyTorch FP32 on only 76% of detections (F1 0.76): calibration hurts the YOLO26 head. The
SigLIP 2 INT8 engine gave exactly the FP16 result, because TensorRT's implicit INT8 does not
quantize the transformer's matmuls. `configs/fir.yaml` therefore uses TensorRT FP16 for both
models; `INT8=1 sbatch slurm/export.sbatch` still builds and reports INT8 for comparison.

## Benchmarks

`scripts/benchmark.py` measures p50/p95 latency, throughput and peak GPU memory per backend and
batch size (1, 4, 8, 16), plus end-to-end ingest FPS on a MOT17 sequence. Each backend runs in its
own process. Results go to `results/benchmark.json` and `results/benchmark.md`.

Measured on one H100 80GB on Fir (`results/benchmark.md`, all batch sizes). The main run was on
2026-11-07 (job 2909089, driver 580.178.04). The onnxruntime rows were re-run on 2026-11-30 with
TF32 off (job 7393505, driver 620.70.06): the first run had left TF32 on in the CUDA execution
provider, so it was not a strict FP32 comparison. Selected rows:

| component | backend | batch | p50 ms | p95 ms | items/s | peak GPU MB |
|---|---|---|---|---|---|---|
| detector (YOLO26-S, 640) | pytorch:fp32 | 8 | 7.73 | 7.75 | 1035 | 1370 |
| detector | pytorch:fp16 | 8 | 7.08 | 7.13 | 1130 | 998 |
| detector | onnxruntime:fp32 (CUDA) | 8 | 12.33 | 12.36 | 649 | 1828 |
| detector | tensorrt:fp32 | 8 | 8.92 | 8.94 | 897 | 1910 |
| detector | **tensorrt:fp16** | 8 | **3.98** | 4.00 | **2010** | 1238 |
| image encoder (SigLIP 2 So400m/16, 384) | pytorch:fp32 | 16 | 210.05 | 210.09 | 76 | 3504 |
| image encoder | pytorch:fp16 | 16 | 29.66 | 29.95 | 539 | 1988 |
| image encoder | onnxruntime:fp32 (CUDA) | 16 | 236.18 | 236.24 | 68 | 6824 |
| image encoder | tensorrt:fp32 | 16 | 196.19 | 198.17 | 82 | 4254 |
| image encoder | **tensorrt:fp16** | 16 | **18.96** | 19.99 | **838** | 1832 |
| text encoder (one query) | pytorch:fp32 | 1 | 8.22 | 8.24 | 122 | 5496 |
| text encoder | **tensorrt:fp16** | 1 | **1.55** | 1.57 | 645 | 1994 |

End-to-end ingest of MOT17-04 (35 s of video sampled at 2 fps: 70 frames, about 880 person
crops). "× realtime" means seconds of video ingested per second.

| backend | ingest FPS (sampled frames/s) | × realtime | detect s | embed s | peak GPU MB |
|---|---|---|---|---|---|
| pytorch:fp32 | 4.7 | 2.4 | 0.46 | 14.21 | 7052 |
| pytorch:fp16 | 12.9 | 6.4 | 0.49 | 4.79 | 3746 |
| onnxruntime:fp32 | 3.8 | 1.9 | 1.75 | 16.52 | 12216 |
| tensorrt:fp32 | 4.8 | 2.4 | 0.38 | 13.99 | 5602 |
| **tensorrt:fp16** (deployed) | **17.0** | **8.5** | 0.32 | 3.65 | 2542 |

* **Where TensorRT's speed comes from.** At FP32, TensorRT and PyTorch are close: 8.9 vs 7.7 ms
  for the detector at batch 8, and 196 vs 210 ms for the image encoder at batch 16. onnxruntime is
  the slowest (12.3 and 236 ms). Almost all of TensorRT's gain comes from FP16: the
  SigLIP 2 image encoder runs 11× faster than PyTorch FP32 at batch 16, and ingest runs 3.6×
  faster on 36% of the memory. PyTorch FP16 gets much of the encoder gain, but TensorRT FP16 is
  still 1.6× faster there.
* **Accuracy.** FP16 stays within the parity tolerances (`results/parity.md`). Against PyTorch
  FP32, the detector's F1 is 0.997 and the image embeddings' minimum cosine similarity is
  0.99976.
* **INT8.** Not benchmarked, because it is not deployed (see above).

## Retrieval evaluation

`scripts/eval_retrieval.py` reads `queries.jsonl` lines like
`{"query": "...", "video_id": "MOT17-04", "gt": [[12.0, 18.5]]}` and reports, with and without the
VLM verifier:

* **R@k**: fraction of queries with a correct segment in the top k. Correct means the same video
  and a temporal IoU of at least 0.3 or 0.5 with one of the query's ground-truth ranges.
* **SegHit@10**: fraction of all ground-truth ranges covered by a top-10 segment at that tIoU
* **MRR** and query latency (plus P@10 in `scripts/eval_retrieval.py`)

The tuned protocol is `sbatch slurm/retrieval_eval.sbatch`. It runs in three stages:

1. Checks that the vLLM server returns logprobs and one-token answers without thinking.
2. Grid-searches `query.top_k`, `query.merge_gap_s`, `query.max_segment_s` and the verifier on
   the val queries only, and freezes them in `results/eval-params.yaml`.
3. Scores the test queries once: `scripts/tune_retrieval.py test` refuses to overwrite its report.

### Queries: GroOT captions on MOT17

The queries are not hand-written. They come from **GroOT**, the caption set of
[Type-to-Track](https://uark-cviu.github.io/projects/Type-to-Track/), which gives every
ground-truth track of the 7 MOT17 train sequences an appearance caption and an action caption:

> Pha Nguyen, Kha Gia Quach, Kris Kitani, Khoa Luu. *Type-to-Track: Retrieve Any Object via
> Prompt-based Tracking.* NeurIPS 2023.

GroOT is released under **CC BY-NC-SA 3.0**, like MOT17. Its raw files are not in this repo
(`scripts/download_groot.sh` fetches them into `$SCRATCH`). `data/mot17_groot_queries.jsonl` is
derived from them, so **that file is CC BY-NC-SA 3.0 (non-commercial, share-alike)**, unlike the
MIT-licensed code. `scripts/groot_queries.py` builds it (rules in `src/vidquery/groot.py`, counts
in `results/groot-queries.md`):

* **Track ids.** All 546 GroOT tracks are MOT17 `gt.txt` ids. Box IoU is 1.000 on every shared
  frame.
* **Captions.** It takes appearance captions, plus action captions that say more than "walking
  on the street". Tracks of one video with the same caption are grouped. A caption is kept only
  if it picks out at most 3 tracks in every video it appears in.
* **Short captions.** Captions of 4 words or fewer are dropped (see Limitations).
* **Ground truth.** The time ranges are the frames with consider flag 1 and visibility above 0.25,
  converted to seconds at the `seqinfo.ini` frame rate. Gaps under 1 s are merged, and queries
  with under 1 s of ground truth are dropped.
* **Cap.** Each video is capped at 25 queries, sampled with seed 0.
* **Split.** Val and test never share a video.
  * **Rule:** of the 35 ways to pick 3 val videos, the one minimizing |action share(val) −
    action share(test)| + |moving-camera share(val) − moving-camera share(test)| over the
    queries. Ties go to the val size closest to 3/7, then the first combination. Camera motion
    comes from the MOT16 paper's sequence table (`data/mot17_locations.json`).
  * **When it was decided:** from the query records alone (each carries `kind` and `camera`),
    before any eval run.
  * **Result:** 166 queries. Val: MOT17-04, 05 and 10, 69 queries, 10% action, 64% moving
    camera. Test: MOT17-02, 09, 11 and 13, 97 queries, 15% action, 52% moving camera.

When a caption matches people in more than one video, `gt` is a dict, as in
`{"MOT17-02": [[3.0, 8.5]], "MOT17-09": [[0.0, 4.0]]}`, instead of `video_id` + list.
`"split": "val"` or `"test"` marks which queries may be used for tuning, and `--split test`
evaluates only the held-out ones. `vidquery browse "query" ... --timeline all` (or
`slurm/browse.sbatch`) prints the top segments per query and saves contact sheets, for
inspecting what the model retrieves.

### Results: test split, scored once

The run was Fir job 7406422 on 2026-11-30, on 97 test queries (`results/eval.md`; val sweep in
`results/eval-val.md`). The search covers all 7 labelled train videos. Settings frozen on the
69 val queries:
* `top_k` 100, merge gap 3 s, no maximum segment length;
* verifier: Qwen3.5-4B p(yes) on the top segments, reranking with alpha 0.5.

| setting | tIoU | R@1 | R@5 | R@10 | SegHit@10 | MRR | p50 ms |
|---|---|---|---|---|---|---|---|
| embedding only | 0.3 | 0.247 | 0.505 | 0.557 | 0.391 | 0.348 | 10.8 |
| embedding only | 0.5 | 0.227 | 0.433 | 0.464 | 0.326 | 0.306 | 10.8 |
| with VLM verifier | 0.3 | 0.299 | 0.515 | 0.557 | 0.391 | 0.393 | 201.7 |
| with VLM verifier | 0.5 | 0.278 | 0.443 | 0.464 | 0.326 | 0.348 | 201.7 |

* **What the verifier does.** It raises R@1 at 0.3 from 0.247 to 0.299, a net gain of 5 of the
  97 test queries. Its top-1 changes are mixed: at tIoU 0.3 it fixes 10 queries and breaks 5 that
  embedding search had right (9 and 4 at 0.5). R@10 and SegHit@10 don't move: it reorders the
  top segments and does not find new ones.
* **How sure that is.** On val its margin was small (objective 0.372 against 0.360 for
  embedding only, over 69 queries), so read the gain as indicative. Filtering by a p(yes)
  threshold (0.1 to 0.7) scored below reranking and below embedding only on val.
* **Grid edges.** The frozen retrieval setting sits on two edges of the val grid: `top_k` 100 is
  the smallest value tried and the 3 s merge gap the largest. The top val settings are within
  0.015 of each other on the objective. The grid was not widened after the test run.
* **Latency.** The median query goes from 10.8 ms to 202 ms. Per query, the verifier's p50 is
  190 ms and its p95 254 ms. That is 21 ms per image with concurrent requests, over 868 images.
* **Memory.** vLLM reserves the share of GPU memory it is given, so either model holds about
  36 GB on an H100 at `--gpu-memory-utilization 0.45`. The weights take 8.61 GiB for Qwen3.5-4B
  and 4.25 GiB for the Qwen3.5-2B fallback; the rest is KV cache (25.2 and 29.5 GiB). A smaller
  utilization would leave a smaller KV cache.
* **Server checks.** Both models passed the job's checks: logprobs, one-token yes/no answers
  without thinking, and p(yes) 0.993 for the 4B (0.999 for the 2B) on a red circle against
  0.000 (0.002) on a blue square. The median single request took 28.6 ms (27.1 ms for the 2B).

### Examples from the test split

The three GIFs were picked by a rule, not by eye. Each is the first test query (by id) whose
verified top-1 segment is 3 to 8 s long and that is:
1. correct at tIoU 0.5 on a static camera;
2. correct at tIoU 0.5 for an action caption on a moving camera;
3. wrong, with no overlap with any of its ground truth.

`slurm/demo.sbatch` renders them with the frozen settings over the 7 labelled videos. The caption
shows the query, segment and `vlm=` (the verifier's p(yes)), and boxes mark the retrieved person.

| correct, static camera | correct, action caption, moving camera | wrong |
|---|---|---|
| ![Top segment for "woman wearing a black skirt with white tank top and blue backpack"](docs/demo-hit-static.gif) | ![Top segment for "man listening to music while walking"](docs/demo-hit-action.gif) | ![Top segment for "man wearing blue shirt with a backpack"](docs/demo-miss.gif) |
| "woman wearing a black skirt with white tank top and blue backpack": MOT17-02, 15.2–19.8 s, tIoU 0.54 | "man listening to music while walking": MOT17-11, 7.8–11.2 s, tIoU 0.77 | "man wearing blue shirt with a backpack": the ground truth is in MOT17-02, but the top segment is MOT17-13, 20.8–23.2 s, with p(yes) 0.97. The eval can't tell whether that person also fits the words, because GroOT gives ground truth only for the tracks it captioned this way. |

The frames come from MOT17 (MOTChallenge, CC BY-NC-SA 3.0), so these GIFs are CC BY-NC-SA 3.0
too.

## Where was this filmed?

`vidquery locate` estimates where a video was recorded. The output is a coarse area, never a
point.

1. **Sample frames** at 1 fps (`geo.sample_fps`, capped at `geo.max_frames`).
2. **Skip person frames.** Frames whose person boxes cover more than half of the image
   (`geo.max_person_fraction`) are dropped. They say little about the place, and dropping them
   keeps the estimate about the scene, not the people in it.
3. **Predict per frame.** [GeoCLIP](https://github.com/VicenteVivan/geo-clip) (NeurIPS 2023) scores
   each remaining frame against a gallery of 100K GPS locations and keeps the top-k.
4. **Aggregate.** All frames' top-k points are pooled, weighted by a softmax over their logits,
   and clustered on the sphere.
   * The heaviest cluster is the estimate.
   * Its **confidence radius** is the distance that holds 68% of *all* the probability mass, so
     frames that disagree produce a large circle instead of a falsely precise point.
   * The next three clusters are the **alternatives**, each with its share of the mass.
5. **Round to the radius.** Coordinates get only as many decimals as the radius supports (0.1° for
   tens of km, 1° for hundreds). The radius is then widened by the rounding shift, so the
   reported circle still contains the unrounded one. The radius is never below 25 km
   (`geo.min_radius_km`).
6. **Optional VLM second opinion.** Qwen, through the same vLLM endpoint as the verifier, looks at
   the three most confident frames and names a country, a city (only when a sign or landmark
   supports it) and the visual clues it used. It is reported **next to** the GeoCLIP estimate and
   never mixed into its number.

```bash
vidquery locate video.mp4 --map where.html          # JSON on stdout, HTML map on disk
vidquery locate video.mp4 --vlm --frames            # + VLM opinion and per-frame top-1
curl -X POST localhost:8080/locate -H 'content-type: application/json' \
     -d '{"video_path": "/data/videos/clip.mp4", "vlm": true}'
curl -X POST localhost:8080/locate/map -d '{"video_path": "/data/videos/clip.mp4"}' \
     -H 'content-type: application/json' > where.html
```

`/locate` and `/locate/map` obey `server.allowed_roots` like `/ingest`. GeoCLIP loads on the first
request. The map is a self-contained page: the estimate is a circle with its radius and the
alternatives are dashed circles. There is no pin marker, and zoom is capped at city scale.
It uses Leaflet 1.9.4 with OpenStreetMap tiles. The output looks like this (abridged; mock
backend on the synthetic video, `configs/mock.yaml`):

```json
{
  "video": "data/synthetic/synthetic.mp4",
  "backend": "mock",
  "sample_fps": 1.0,
  "frames_sampled": 12,
  "frames_used": 12,
  "frames_skipped_people": 0,
  "estimate": {"lat": 40.7, "lon": -74.0, "radius_km": 27.0, "share": 0.959},
  "alternatives": [
    {"lat": 48.9, "lon": 2.4, "radius_km": 31.0, "share": 0.022},
    {"lat": 35.7, "lon": 139.7, "radius_km": 31.0, "share": 0.018}
  ],
  "coverage_mass": 0.68,
  "vlm": null,
  "notice": "Coarse estimate: the circle of radius_km around the point ho..."
}
```

GeoCLIP is an optional extra: `pip install -e ".[geo]"` (the Fir venv installs it, see
`slurm/setup_env.sh`). Tests use a deterministic mock backend and never download it.

### Benchmark

* **Data.** The [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m) test set: street
  view with GPS labels, CC BY-SA 4.0. `scripts/osv5m_subset.py` draws a fixed subset (seed 0) and
  splits it **by Mapillary sequence**, so frames from one drive never land in both splits.
* **Clips.** 1,000 val and 2,000 test single images, one per sequence. There are also up to 200
  "sequence" clips per split: 3 to 8 images from one drive, all within 5 km, standing in for the
  frames of a video.
* **Protocol.** The aggregation settings (`top_k`, temperature, frame weighting, cluster bandwidth,
  radius mass) are grid-searched on **val only**, then frozen in `results/geo-params.yaml`.
  The test split is reported **once**: `scripts/geo_eval.py test` refuses to overwrite its
  result.
* **Run.** `sbatch slurm/geo_eval.sbatch` runs the whole protocol on Fir.
* **Metrics.** Errors are great-circle distances from the unrounded estimate. "in radius" is how
  often the truth falls inside the reported radius, which shows whether the radius is calibrated.

Test split, scored once on 2026-11-30 (`results/geo-eval.md`). The settings frozen on val
(`results/geo-params.yaml`) are `top_k` 5, temperature 1.0, frame weighting by mass,
`cluster_km` 750, confidence mass 0.95 and a minimum radius of 25 km.

| setting | n | <1 km % | <25 km % | <200 km % | <750 km % | <2500 km % | median km | in radius % |
|---|---|---|---|---|---|---|---|---|
| image: GeoCLIP top-1 (no aggregation) | 2000 | 0.0 | 3.1 | 21.0 | 52.2 | 77.4 | 683 | 3.1 |
| image: aggregation frozen on val | 2000 | 0.0 | 1.9 | 20.9 | 54.7 | 78.2 | 620 | 60.1 |
| sequence: GeoCLIP top-1 (no aggregation) | 200 | 0.0 | 1.5 | 12.5 | 55.0 | 81.5 | 605 | 70.5 |
| sequence: aggregation frozen on val | 200 | 0.0 | 1.0 | 16.0 | 60.5 | 84.5 | 468 | 89.0 |

* **Coarse estimates.** The estimate is a region, not a street: nothing lands within 1 km.
* **Sequences.** Pooling several frames of one drive lowers the median error from 605 to
  468 km.
* **Calibration.** Aggregation makes the radius much better calibrated than raw top-1: the truth
  falls inside it for 60% of single images (3% for top-1 with its 25 km minimum radius) and 89%
  of sequences (70.5% for top-1). That is still short of the nominal 95% for single images, so
  treat their circles as optimistic.
* **Cost.** The circles are wide: a median radius of 798 km for images and 2,344 km for
  sequences. Within-25 km accuracy also drops from 3.1% to 1.9%.

OSV-5M is street-level imagery from Mapillary. GeoCLIP was trained on Flickr photos (MP-16), so
this is an out-of-domain test. Im2GPS3k was not used because its Flickr images do not come with
one clear license.

### MOT17

`data/mot17_locations.json` records, for each of the 14 sequences, what the sources say about
where it was filmed:
* **What was checked:** the MOT16 paper's sequence table, the MOTChallenge page, and the source
  dataset of MOT17-05/06 (Ess et al., CVPR 2008).
* **What was found:** no source states a recording place for any sequence, so all 14 are
  `unknown` with null coordinates. Nothing is guessed. Secondary sources describe the
  MOT17-05/06 source data as Zurich footage, but no source says so for these two sequences;
  that note is recorded without coordinates.
* **What that means for the results:** they are qualitative only, with no ground truth to score.

| sequence | documented place | GeoCLIP estimate | share | alternatives | VLM (country / city) | frames used | error km |
|---|---|---|---|---|---|---|---|
| MOT17-01 | unknown | 45.4, 12.3 ± 30 km | 1.00 | – | Italy / Venice | 15/15 | – |
| MOT17-02 | unknown | 45.0, 13.0 ± 520 km | 1.00 | – | Italy / Venice | 20/20 | – |
| MOT17-03 | unknown | 36.0, 139.0 ± 430 km | 0.95 | 37.6, 127.0 ± 30 km | Japan / Tokyo | 50/50 | – |
| MOT17-04 | unknown | 36.0, 139.0 ± 300 km | 1.00 | – | Japan / – | 35/35 | – |
| MOT17-05 | unknown | 50.0, 10.0 ± 1600 km | 0.87 | 59.9, 10.7 ± 29 km; 40.4, -3.7 ± 28 km | France / Paris | 12/60 | – |
| MOT17-06 | unknown | 48.0, 9.0 ± 540 km | 0.95 | 59.3, 15.2 ± 29 km | Germany / Berlin | 80/86 | – |
| MOT17-07 | unknown | -40.0, 140.0 ± 3200 km | 0.64 | -29.0, 153.0 ± 620 km; -36.7, 174.5 ± 31 km; -43.5, 172.6 ± 30 km | Australia / Melbourne | 17/17 | – |
| MOT17-08 | unknown | -40.0, 140.0 ± 3500 km | 0.86 | -43.5, 172.6 ± 30 km; -32.0, 115.9 ± 32 km; -36.6, 174.4 ± 30 km | United Kingdom / London | 20/21 | – |
| MOT17-09 | unknown | -30.0, 150.0 ± 2700 km | 0.74 | -36.6, 174.4 ± 30 km; -36.0, 140.0 ± 530 km | Australia / – | 16/18 | – |
| MOT17-10 | unknown | -30.0, 150.0 ± 8900 km | 0.38 | -34.9, 138.6 ± 31 km; -16.9, 145.8 ± 29 km; 40.0, 119.0 ± 330 km | South Korea / Seoul | 22/22 | – |
| MOT17-11 | unknown | 30.0, 60.0 ± 13000 km | 0.70 | 41.0, 28.8 ± 29 km; 37.5, 126.5 ± 36 km; 20.0, -100.0 ± 400 km | India / – | 24/30 | – |
| MOT17-12 | unknown | 30.0, 60.0 ± 5600 km | 0.86 | 13.8, 100.5 ± 38 km; 14.6, 121.0 ± 32 km; 28.6, 77.1 ± 30 km | United Arab Emirates / Dubai | 26/30 | – |
| MOT17-13 | unknown | 53.5, -2.3 ± 29 km | 1.00 | – | United Kingdom / Manchester | 30/30 | – |
| MOT17-14 | unknown | 53.4, -2.2 ± 53 km | 1.00 | – | United Kingdom / London | 30/30 | – |

Recording places are not documented for these sequences (see `data/mot17_locations.json`), so this table is qualitative: there is no ground truth to score against. Estimates are coarse areas, not pins.

The GeoCLIP estimate and the VLM second opinion are shown side by side and never combined.
When GeoCLIP's radius is under 100 km (MOT17-01, -13 and -14), the VLM names the same country.
MOT17-07 to MOT17-12 get radii of 2,700 to 13,000 km, meaning the model has no confident answer
for those scenes. None of this can be scored without documented locations.

### Demo videos with known locations

Four short street-scene videos from Wikimedia Commons, each with coordinates on its file
page, are listed with title, license, author and location in `data/geo_demo_videos.json`.
`scripts/download_geo_demo.sh` fetches them into `$SCRATCH` (never into git), and
`sbatch slurm/geo_demo.sbatch` runs `vidquery locate` with the val-frozen settings and the VLM
second opinion (`results/geo-demo.md`).

| video | filmed at | estimate | radius km | error km | in radius | VLM country / city |
|---|---|---|---|---|---|---|
| [Shibuya Crossing](https://commons.wikimedia.org/wiki/File:Shibuya_Crossing.ogv) (Emran Kassim, CC BY 2.0) | Tokyo, Japan | 35.7, 139.7 | 30 | 4 | yes | Japan / Tokyo |
| [Scramble Crossing at Robinson Road](https://commons.wikimedia.org/wiki/File:Scramble_Crossing_at_Robinson_Road_in_Singapore_-_September_2022.webm) (Jun Jie Yam, CC BY 4.0) | Singapore | 1.0, 104.0 | 360 | 35 | yes | Singapore / Singapore |
| [Soundscapes of Stockholm (4) - street](https://commons.wikimedia.org/wiki/File:Soundscapes_of_Stockholm_(4)_-_street.webm) (Erik Pålsson, CC BY 3.0) | Stockholm, Sweden | 57.0, 12.0 | 1200 | 440 | yes | Sweden / Stockholm |
| [Praha, Fügnerovo náměstí, podchod pod Sokolskou](https://commons.wikimedia.org/wiki/File:Praha,_Fugnerovo_n%C3%A1m%C4%9Bst%C3%AD,_podchod_pod_Sokolskou.ogv) (Juan de Vojníkov, CC BY-SA 3.0) | Prague, Czech Republic | 46.0, 16.0 | 540 | 468 | yes | Croatia / Zagreb |

The error is the great-circle distance from the estimate as returned (rounded to its radius) to
the coordinates on the Commons page. Famous, well-photographed places (Shibuya) come out within
a few km. A generic underpass (Prague) gets a wide circle that still contains the truth, while
the VLM names the wrong country.

| Shibuya Crossing: 4 km off, 30 km radius | Prague underpass: 468 km off, 540 km radius |
|---|---|
| ![vidquery locate map for the Shibuya Crossing video](docs/geo-map-tokyo.png) | ![vidquery locate map for the Prague underpass video](docs/geo-map-prague.png) |

The screenshots (`slurm/geo_screenshots.sbatch`, headless Chromium from the Playwright
container) show only the map page: OpenStreetMap tiles (© OpenStreetMap contributors, ODbL) and
the estimate panel, no video frames.

### Licenses and data

| Component | License | How it is used |
|---|---|---|
| GeoCLIP code, heads and 100K GPS gallery (`pip install geoclip`) | MIT | inference only |
| CLIP ViT-L/14 backbone (`openai/clip-vit-large-patch14`) | weights released with the MIT-licensed `openai/CLIP` repo; its model card puts deployed use and surveillance out of scope | frozen image encoder inside GeoCLIP |
| OpenStreetView-5M test set | CC BY-SA 4.0 | read from the downloaded zips for metrics; no images in the repo |
| Leaflet 1.9.4 | BSD-2-Clause | loaded from unpkg with SRI hashes |
| OpenStreetMap tiles | ODbL data, © OpenStreetMap contributors (attribution shown on the map) | light use under the OSM tile policy; set `geo.map_tiles_url` for anything heavier |
| Demo videos (Wikimedia Commons, see `data/geo_demo_videos.json`) | CC BY 2.0, CC BY 3.0, CC BY 4.0, CC BY-SA 3.0; authors credited above | downloaded to `$SCRATCH` for the demo table; not in the repo |

No movie footage or frames are part of this repository. Test runs on copyrighted material stay in
`$SCRATCH` and out of git.

### Responsible use

This feature is intended for public scenes and landmarks. It outputs a confidence area, not a
precise pin, and it is not intended for locating individuals. The radius never goes below 25 km
and coordinates are rounded to match. Frames dominated by people are skipped, and the VLM is
told not to use people's appearance as a clue. Don't use it to find where a private person
lives, works or was filmed.

## Library bundle for a CPU-only demo

`scripts/build_library.py` (run by `slurm/library.sbatch`) packs everything a search service needs
into one `vidquery-library.tar.zst`, so the service never needs a GPU. It covers the 7 annotated
MOT17 train videos and the 4 Commons demo videos:

* `embeddings.parquet`: one row per sampled frame and person crop (`video_id, t, frame_index,
  kind, box, det_score, vector`), loadable by any vector database. MOT17 rows are copied from the
  eval index. The Commons videos are ingested with the same config (TensorRT FP16, 2 fps).
* `text_encoder/`: the SigLIP 2 text tower as FP32 ONNX for onnxruntime's CPU provider, plus a
  `tokenizer.json` that pads and truncates by itself. Lowercase the query first and pass no
  attention mask.
* `videos/<id>/`: a 480p H.264 mp4 (no audio, source timing), `thumbs.tar` with one JPEG per
  sampled frame, and `geo.json` with the geolocation result from the tables above.
* `captions.jsonl`: a short Qwen3.5-4B caption for every sampled frame, for "what is happening"
  questions without a VLM.
* `manifest.json` and `README.md`: sizes, sha256, model revisions and licences, plus per-video
  licence, credit, source page and the changes made.

`frame_index` joins rows, thumbnails and captions. Full numbers are in
[`results/library.md`](results/library.md); in short:

| | |
|---|---|
| Bundle | 2.7 GB packed, 2.9 GB unpacked; the FP32 text encoder is 2.8 GB of that |
| Rows | 5,190 (789 frames, 4,401 person crops), float32 × 1152 |
| CPU parity, 74 texts (val queries + 5 demo queries) | min cosine 0.9999999 against PyTorch FP32 on CPU and against the GPU eval path |
| Retrieval check | top-10 hits identical to the eval engine's FAISS hits for all 74 texts |
| CPU latency per query, batch 1, tokenization included | 495 ms on 1 thread, 148 ms on 4, 94 ms on 8, 70 ms on 16 (AMD EPYC 9454); peak RSS about 5 GB |
| Captions | 789/789 frames, none truncated, median 14 words |

The bundle is not committed: it holds MOT17 and Commons media. Every file derived from a video
keeps that video's licence. MOT17-derived content is CC BY-NC-SA 3.0 (non-commercial); the
Prague video's content is CC BY-SA 3.0, so share-alike applies.

## Deploying on an HPC cluster with Apptainer

The `slurm/` folder targets the Digital Research Alliance of Canada **Fir** cluster (H100), but any
Slurm + Apptainer cluster works with small edits to `slurm/env.sh`. Docker isn't available there,
so the NGC TensorRT and vLLM images are pulled as Apptainer SIFs. A Python venv is created
*inside* the TensorRT container (`--system-site-packages`, so it sees the container's TensorRT),
pinned by a lock file and packed into one SquashFS image to stay within the file quota.
Containers, venv, weights, caches, data and results all live on `$SCRATCH`. Jobs use cached files
only by default (`VQ_ONLINE=1` lifts this).

```bash
git clone <this repo> ~/vidquery && cd ~/vidquery
mkdir -p $SCRATCH/vidquery/logs

# One-time CPU job: pull TensorRT + vLLM, venv, weights, MOT17 (+ mp4s), CPU tests
sbatch slurm/setup.sbatch

# GPU jobs (submit from the repo root)
sbatch slurm/export.sbatch              # ONNX + TensorRT FP32/FP16 (+ INT8=1), parity, GPU tests
sbatch slurm/benchmark.sbatch           # latency/throughput/memory + ingest FPS
sbatch slurm/ingest.sbatch              # index all MOT17 sequences
sbatch slurm/retrieval_eval.sbatch      # GroOT queries: vLLM checks, tune on val, test once
sbatch slurm/demo.sbatch                # README GIFs with the frozen settings (DEMOS=...)
sbatch slurm/eval.sbatch                # ad-hoc eval with/without verifier (starts vLLM in-job)
sbatch slurm/vllm.sbatch                # or: standalone vLLM server for other jobs
sbatch slurm/geo_eval.sbatch            # geolocation: OSV-5M val/test + MOT17 maps
sbatch slurm/geo_demo.sbatch            # geolocation on the Commons demo videos
sbatch slurm/library.sbatch             # CPU-only library bundle for the demo (results/library.md)
```

The TensorRT container is pinned to `nvcr.io/nvidia/tensorrt:26.03-py3` (TensorRT 10.16, CUDA
13.2; needs a driver ≥ 580). Newer tags ship TensorRT 11, which vidquery does not support yet
(see Limitations). The pulls are equivalent to:

```bash
apptainer pull $SCRATCH/vidquery/containers/tensorrt_26.03-py3.sif docker://nvcr.io/nvidia/tensorrt:26.03-py3
apptainer pull $SCRATCH/vidquery/containers/vllm-openai_v0.17.1.sif docker://vllm/vllm-openai:v0.17.1
apptainer exec --nv --bind $SCRATCH $SCRATCH/vidquery/containers/tensorrt_26.03-py3.sif nvidia-smi
```

See [`slurm/README.md`](slurm/README.md) for the knobs (`VQ_*` variables, INT8, using a running vLLM).

### Versions used for the reported results

| | version |
|---|---|
| GPU | NVIDIA H100 80GB HBM3 (Fir) |
| NVIDIA driver | 580.178.04 for the 2026-11-07 runs (parity, benchmark, ingest); 620.70.06 for the 2026-11-30 runs (onnxruntime re-run, GroOT eval, geolocation, demos). Fir updated the driver in between. |
| TensorRT container | `nvcr.io/nvidia/tensorrt:26.03-py3`: CUDA 13.2.0.046, TensorRT 10.16.0.72 |
| Python packages (venv in that container) | torch 2.14.1+cu130 (CUDA 13.0, cuDNN 9.24), onnxruntime-gpu 1.31.1; full pins in `slurm/venv-lock-26.03-py3.txt` |
| vLLM container | `vllm/vllm-openai:v0.17.1` serving Qwen/Qwen3.5-4B (fallback Qwen/Qwen3.5-2B) |
| Apptainer | 1.3.5 (Fir module) |

## Configuration

Settings are typed (pydantic) and loaded from YAML (`configs/*.yaml`, or `$VIDQUERY_CONFIG`).
`${ENV}` references are expanded, and any value can be overridden with
`--set section.key=value`. Shipped configs:

* `default.yaml`: real models, single GPU or CPU
* `fir.yaml`: cluster paths on `$SCRATCH`, TensorRT FP16 by default
* `tiny.yaml`: tiny randomly initialised models for export/parity/benchmark smoke tests
* `mock.yaml`: deterministic colour models for the weight-free demo

## Development

```bash
pip install -e ".[cpu,dev]"
ruff check src tests scripts && ruff format --check src tests scripts
mypy
pytest                       # CPU only; GPU tests are marked @pytest.mark.gpu and skipped
pytest -m gpu                # on a CUDA machine with TensorRT
```

The CPU suite needs no internet and no weights. It uses tiny random SigLIP/YOLO-style models, a
deterministic colour detector/encoder and a synthetic video generated in the test. It covers
ONNX export with onnxruntime parity, FAISS, segment merging, the end-to-end pipeline, the verifier
against a mocked OpenAI-compatible server, the API, CLI, eval, benchmark and demo. GitHub Actions
runs lint, mypy, the tests and a CPU Docker build on every push.

## Limitations

* **Retrieval is per frame.** SigLIP sees single frames or crops, so motion phrases like
  *"walking left"* are only weakly grounded. Direction and actions would need tracking (e.g.
  ByteTrack over the detections) plus motion features or a video encoder.
* **No tracking yet.** Boxes are per sampled frame. Segments are merged by time, not by identity,
  so two different people matching the query close together become one segment.
* **Score calibration.** Frame and crop cosines are merged on one scale with a fixed margin
  (`query.score_margin`). Tune it per dataset with the eval script.
* **Sampling rate bounds recall.** At 2 fps, events shorter than ~0.5 s can be missed, and segment
  boundaries are only accurate to one sampling period.
* **The verifier is slow and expensive.** One VLM call per verified segment; its benefit has to be
  shown by the eval (see Retrieval evaluation).
* **Short, generic queries are excluded from the eval.** GroOT captions don't mark every matching
  person: "man in black" is attached to some tracks and not to others that fit it. So captions of
  4 words or fewer are dropped, and the reported recall says nothing about such queries.
* **TensorRT engines are not portable.** They are tied to the GPU model and TensorRT version that
  built them, so rebuild per cluster/container.
* **TensorRT 11 is not supported.** TensorRT 11 drops the weakly typed precision flags. The
  strongly typed fallback (an FP16 copy of the ONNX graph) still fails to parse because an FP32
  tensor reaches an FP16 convolution, and INT8 would need explicit quantization. The container
  stays on 26.03 (TensorRT 10.16) until that is fixed.
* **INT8 is experimental.** Entropy calibration drops detector F1 to 0.76 and leaves SigLIP 2
  unquantized (see Backends). Future work: explicit Q/DQ quantization with TensorRT Model
  Optimizer (ModelOpt).
* **Single-process service.** The FAISS index lives in memory (exact search), and ingest jobs are
  tracked in memory. That's fine for thousands of videos, not for a multi-replica deployment.
* **Geolocation is coarse and fallible.** GeoCLIP was trained on Flickr photos. Indoor scenes,
  night footage and generic streets carry few location cues, so expect radii of hundreds to
  thousands of km there. The radius is calibrated on OSV-5M val, and other footage may be less
  well calibrated. The VLM opinion can be confidently wrong, which is why it is never fused into
  the number.
* **Untested on GPU from this repo's CI.** GitHub Actions only runs CPU paths. TensorRT, CUDA EP
  and vLLM paths are exercised by the Slurm jobs.

## Project layout

```
src/vidquery/
  backends/        pytorch | onnxruntime | tensorrt behind InferenceBackend
  models/          detector, encoders, registry, tiny + mock models, SigLIP/YOLO wrappers
  export/          ONNX export, TensorRT builder, INT8 calibration
  pipeline.py      ingest + query engine        index.py     FAISS + metadata
  segments.py      hit merging                  verify.py    VLM verifier (HTTP)
  parity.py        cross-backend checks         bench.py     benchmark harness
  evaluation.py    retrieval metrics            api.py, cli.py, demo.py
  geo/             vidquery locate: GeoCLIP, aggregation, map view, OSV-5M + MOT17 eval
scripts/           export, TensorRT, parity, benchmark, eval, MOT17 download/convert
slurm/             Apptainer + sbatch for the Fir cluster
configs/           default, fir, tiny, mock
tests/             CPU suite + GPU-marked tests
docker/            Dockerfile.cpu, Dockerfile.gpu (NGC TensorRT base)
```
