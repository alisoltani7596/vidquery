# vidquery

Find people in video by describing them. Type *"woman with a black skirt and a blue backpack"*
and get back the moments she appears in, with a box that follows her. The GPU work (detection,
embeddings) runs once, offline, on an H100; search runs on CPU and is live on Cloud Run, with a
tool-using agent on top.

**Live demo: <https://vidquery-api-cpzdhif7ta-uc.a.run.app>.** It scales to zero, so the first
request after a quiet spell waits about 45 s.

![The live demo: the search "a man in a white shirt", its matches, and the clip with the box on the person](docs/demo-ui.jpg)
<sub>Frame from MOT17-04 (MOTChallenge, CC BY-NC-SA 3.0).</sub>

## Results

| What | Result | Source |
|---|---|---|
| Retrieval on 97 held-out queries (GroOT captions on MOT17), scored once | R@1 0.25, R@5 0.51, R@10 0.56 at temporal IoU 0.3. A VLM re-ranker (Qwen3.5-4B, yes/no logprobs) lifts R@1 to 0.30 | [evaluation](docs/evaluation.md) |
| GPU ingest, one H100 | TensorRT FP16: 8.5× realtime, 3.6× faster than PyTorch FP32 on 36% of the memory. Image encoder 11× faster | [benchmarks](docs/benchmarks.md) |
| FP16 accuracy vs PyTorch FP32 | detector F1 0.997, minimum embedding cosine 0.99976 | [parity](results/parity.md) |
| Box overlay vs MOT17 ground-truth identities, val | wrong-person boxes per frame: 3.33 → 0.21. When the search picks the right person, 98% of boxes stay on them (old overlay: 28.5%) | [search tuning](results/search-tuning.md) |
| "No confident match" floor, val | keeps 97% of correct matches; 87% of searches for people who aren't there return nothing | [search tuning](results/search-tuning.md) |
| Live service | warm search 0.1–1 s on 2 vCPU; cold start about 41 s; agent passes 12 of 20 eval questions | [live demo](docs/live-demo.md) |
| Cost | about $1.10 a month at 100 searches and 10 questions a day, under a hard budget with a kill switch | [cost estimate](docs/live-demo.md) |

## How it works

```mermaid
flowchart LR
    subgraph Offline["Offline · one H100 · Slurm + Apptainer"]
        V[videos] --> S[frames at 2 fps] --> D[YOLO26 person boxes]
        S --> E[SigLIP 2 image encoder]
        D --> E --> B[(library bundle<br/>frame + crop vectors,<br/>text encoder, captions)]
    end
    subgraph Online["Online · GCP Cloud Run · CPU"]
        Q[text] --> T[SigLIP 2 text tower<br/>FP16 ONNX] --> L[exact search<br/>LanceDB] --> M[merge into segments,<br/>floor, track the person] --> UI[page + clip with box]
        A[agent · Qwen3.5 · 5 tools] --> L
    end
    B --> L
```

* **One inference interface, three runtimes.** The detector and encoders run on PyTorch, ONNX
  Runtime or TensorRT behind one `InferenceBackend` (numpy in, numpy out). Export, a numerical
  parity checker and a benchmark harness come with it.
* **Search** embeds the query with the text half of the same model and searches frames and person
  crops together. Hits are merged into time segments, and each segment's box follows the person
  of its best crop, smoothed and interpolated in the player.
* **The agent** is a plain tool loop of at most 6 steps over 5 tools (search, inspect a segment,
  VLM yes/no check, locate, list videos). Its citations are checked against what the tools
  returned, and questions about who someone is are refused before the model sees them.

## Decisions, and the evidence behind them

* **TensorRT FP16, not INT8.** Entropy-calibrated INT8 dropped detector F1 to 0.76. Implicit INT8
  also leaves SigLIP's matmuls in FP16, so it gained nothing there. INT8 is built and reported,
  never deployed.
* **FixRes SigLIP 2 (So400m, 384 px), not NaFlex.** Static shapes build cleanly in TensorRT, while
  NaFlex's variable patch count does not.
* **Held-out evaluation.** The queries come from published captions (GroOT), not hand-written ones.
  They are split by video into val and test. Every setting is tuned on val; the test split is
  scored once, and the script refuses to overwrite that result.
* **CPU-only serving.** The service ships the precomputed vectors and only the text tower. FP16
  ONNX keeps 0.999 of FP32's top-10 hits at half the size; dynamic INT8 kept 0.70, so it was
  rejected.
* **Saying "no match".** A search always has a nearest neighbour, so without a floor it returns
  confident-looking wrong people. A raw-cosine floor separates real matches from absent people
  better than a per-query z-score (ROC AUC 0.974 vs 0.771).
* **Boxes that follow one person.** Crops of different people in one frame have a median SigLIP
  cosine of 0.81, so appearance alone can't keep the box on the same person. Association uses
  motion first (in pixels, not frame fractions), with appearance as the tie-breaker. Tuning
  against MOT17 identities showed that refusing to bridge a missed detection matters most.
* **Cost is a hard limit.** Both services scale to zero with capped instances. There are
  per-IP rate limits and a daily agent cap, and a budget alert on Pub/Sub triggers a function
  that scales the LLM to zero.
* **Responsible by default.** The agent describes appearance and actions only. Geolocation
  (GeoCLIP) reports a coarse area, never finer than 25 km, with a confidence radius tuned on
  held-out street-view data ([geolocation](docs/geolocation.md)).

The full list of known weaknesses is in [limitations](docs/limitations.md). The biggest: in 39
of 67 val segments, the best-matching crop is someone other than the person described.

## Run it

No GPU, weights or downloads are needed: mock models and a synthetic video stand in.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -e ".[cpu,dev]"
python scripts/make_synthetic_data.py --out data/synthetic
vidquery ingest data/synthetic/synthetic.mp4 -c configs/mock.yaml
vidquery query "a person in blue walking left" -c configs/mock.yaml
```

Real models, export to ONNX/TensorRT, the API and Docker are covered in
[usage](docs/usage.md). Checks: `ruff check src tests scripts && mypy && pytest`. These are
CPU-only, need no network, and CI runs them on every push with a Docker build.

## Docs

* [Usage](docs/usage.md): real models, export, API, Docker, configuration
* [Benchmarks and parity](docs/benchmarks.md) · [Retrieval evaluation](docs/evaluation.md) · [Search tuning](results/search-tuning.md)
* [Live demo on GCP](docs/live-demo.md): architecture, measurements, cost, guardrails; [runbook](docs/runbook.md)
* [HPC cluster (Slurm + Apptainer)](docs/hpc.md) · [Library bundle](docs/library.md)
* [Geolocation](docs/geolocation.md) · [Limitations](docs/limitations.md)

```
src/vidquery/   backends/ models/ export/   PyTorch | ONNX Runtime | TensorRT, export, parity, bench
                pipeline.py index.py segments.py verify.py evaluation.py geo/
                service/    Cloud Run api: search, tracker, agent, telemetry, guardrails, page
infra/          Terraform (Cloud Run, buckets, budget + kill switch, monitoring)
slurm/          Apptainer + sbatch jobs for the H100 cluster
scripts/        export, benchmark, eval, tuning, cold-start probe, load test
```

Code: MIT. MOT17 and the GroOT-derived queries are CC BY-NC-SA 3.0, so the demo and the GIFs in
`docs/` are non-commercial. Each Wikimedia Commons video keeps its own licence (see the demo's
footer).
