# vidquery on the Fir cluster (Slurm + Apptainer)

Account `def-branzana`, user `ali7596`, GPUs: H100 80 GB (`--gpus-per-node=h100:1`).
Docker isn't available, so OCI images are pulled into Apptainer SIFs. Compute nodes have internet
access, but jobs default to `HF_HUB_OFFLINE=1` so they only use cached files (`VQ_ONLINE=1` lifts
it).

## Layout on `$SCRATCH/vidquery`

| Path | Contents |
|---|---|
| `containers/` | `tensorrt_<tag>.sif`, `vllm-openai_<tag>.sif` |
| `venv-trt-<tag>.sqfs` | the venv, packed into one SquashFS image (mounted read-only at `/opt/venv`) |
| `cache/` | Hugging Face, torch, pip, Apptainer, vLLM and Triton caches |
| `weights/` | `yolo26s.pt` |
| `data/MOT17/` | `MOT17.zip`, `videos/*.mp4` and per-sequence `seqinfo.ini` / `gt/gt.txt` (no frames) |
| `data/mot17_groot_queries.jsonl` (repo) | eval queries built from GroOT captions by `scripts/groot_queries.py` (CC BY-NC-SA 3.0) |
| `data/osv5m/` | OSV-5M `test.csv`, test image zips (never extracted), val/test manifests, cached GeoCLIP predictions |
| `artifacts/onnx`, `artifacts/trt` | exported ONNX models and TensorRT engines |
| `index/mot17/` | FAISS index + metadata |
| `library/` | the demo bundle (`vidquery-library/`, its `.tar.zst`) and `work/` (Commons index, stage stats) |
| `results/` | parity, benchmark, eval and geolocation JSON/markdown, `geo-params.yaml`, `geo-maps/*.html` |
| `logs/` | Slurm and vLLM logs |

`$SCRATCH` is purged after a period of inactivity. Copy `results/` you want to keep to
`/project/def-branzana/...` or into the repo.

## One-time setup (CPU job)

SIF builds and the CPU tests are heavy, and torch CPU work aborts on login nodes, so setup runs
as a job:

```bash
cd ~/vidquery
mkdir -p $SCRATCH/vidquery/logs
sbatch slurm/setup.sbatch            # containers, venv, weights, MOT17 (~5.5 GB + mp4s), CPU tests
```

`setup_env.sh` runs:

```bash
apptainer pull $VQ_TRT_SIF  docker://nvcr.io/nvidia/tensorrt:26.03-py3
apptainer pull $VQ_VLLM_SIF docker://vllm/vllm-openai:v0.17.1
apptainer exec $VQ_TRT_SIF python3 -m venv --system-site-packages /opt/venv   # on $SLURM_TMPDIR
# + pip install torch (cu130 wheels) and -e .[gpu,yolo,dev], pinned by slurm/venv-lock-<tag>.txt
# + geoclip (--no-deps; it asks for Pillow>=13, the lock pins 12) with pandas and geopy
mksquashfs <venv> $VQ_VENV_IMG -comp gzip       # one file instead of ~47K
# + weight downloads, MOT17 -> mp4 (frames decoded from the zip, never extracted), CPU tests
```

The /scratch file quota (1M files per user) is the tight resource on Fir, so the venv lives in a
single SquashFS image that `vq_exec` binds read-only at `/opt/venv` (gzip: this Apptainer can't
mount zstd images). Adding a package means rebuilding it: add it to `pyproject.toml`, then
`STEPS=venv sbatch slurm/setup.sbatch`, and refresh the lock from `$VQ_VENV_IMG.freeze.txt` once
the GPU checks pass. ONNX models (one `.onnx.data` file each), TensorRT engines (one per
precision) and the FAISS index (3 files) are already a handful of large files.

Inside a job, `APPTAINER_TMPDIR` is the node-local `$SLURM_TMPDIR` (env.sh sets it). If a pull
gets killed, resubmit: pulls resume from the layer cache.

## Jobs (submit from the repo root)

| Script | What it does | Useful variables |
|---|---|---|
| `setup.sbatch` | one-time setup: containers, venv, weights, MOT17, CPU tests | `STEPS="venv weights"` |
| `export.sbatch` | ONNX export (3 components), TensorRT FP32/FP16 engines, parity report, `pytest -m gpu` | `INT8=1`, `INT8_METHOD=modelopt`, `EXPORTER=torchscript`, `CALIB=<dir>` |
| `benchmark.sbatch` | latency/throughput/peak memory, batch 1/4/8/16, ingest FPS | `BACKENDS="..."`, `VIDEO=<mp4>` |
| `ingest.sbatch` | ingest every video/sequence in a directory | `DATASET=<dir>`, `EXTRA="--set ..."` |
| `browse.sbatch` | print top segments per query, save one contact sheet per query and optional per-video timelines | queries as args, `QUERIES=`, `K=10`, `TIMELINE=all`, `EVERY=1`, `OUT=` |
| `eval.sbatch` | eval with/without verifier; starts vLLM in the same job by default | `QUERIES=`, `SPLIT=val/test`, `VERIFIER=off/on/both`, `VLM_URL=`, `VLLM_MEM=0.45` |
| `vllm.sbatch` | standalone vLLM server; writes its URL to `$SCRATCH/vidquery/vllm_endpoint` | `VQ_VLM_MODEL=Qwen/Qwen3.5-2B`, `VLLM_MEM` |
| `geo_eval.sbatch` | geolocation: OSV-5M subset download, GeoCLIP predictions, tune on val, test once, MOT17 table + HTML maps (VLM opinion in-job) | `STEPS="data predict tune test mot17"`, `OSV_SHARDS="00"`, `VLM=0`, `VLM_URL=` |
| `geo_demo.sbatch` | `vidquery locate` on the Commons demo videos (`scripts/download_geo_demo.sh` first, on a login node), distance errors -> `geo-demo.md` | `VLM=0`, `DEMO=<dir>` |
| `geo_screenshots.sbatch` | PNG screenshots of the demo map pages with headless Chromium (Playwright container, one SIF; playwright wheel installed per job into `$SLURM_TMPDIR`) | `PW_TAG=v1.49.1-noble`, `PAGES_DIR=`, `OUT=` |
| `retrieval_eval.sbatch` | Step 4: vLLM checks + measured memory (2B fallback, 4B), tune on val, test once | `STEPS="check tune test"`, `VERIFIER=off`, `QUERIES=`, `FALLBACK=` |
| `demo.sbatch` | README demo GIFs: `vidquery demo` with the val-frozen retrieval + verifier settings over the 7 labelled MOT17 videos (starts vLLM in-job) | `DEMOS=$'name|query\n...'`, `OUT=` |
| `library.sbatch` | CPU-only library bundle for the public demo (`scripts/build_library.py`): Commons videos ingested into a separate index, `embeddings.parquet`, FP32 ONNX text encoder with CPU parity/latency, 480p mp4s, thumbnail tars, VLM captions (vLLM in-job), geo JSONs, manifest, `library/vidquery-library.tar.zst`; report in `results/library.md`. Binds `/cvmfs` (`VQ_EXTRA_BINDS`) for ffmpeg/zstd | `STAGES="ingest embeddings captions text-encoder thumbs videos geo manifest pack"`, `LIB=` |

Every job sources `slurm/env.sh`, which defines `vq_exec` (run in the TensorRT container with
the venv) and `vq_vllm_exec`. For interactive work:

```bash
salloc --account=def-branzana --gpus-per-node=h100:1 --cpus-per-task=8 --mem=64G --time=1:00:00
source slurm/env.sh
vq_exec vidquery query "man in a blue shirt walking left" -k 5
vq_exec python -m pytest -m gpu tests
```

## Geolocation (`geo_eval.sbatch`)

The geo packages are part of the venv image, so an image built before them needs a rebuild:
`STEPS="venv weights" sbatch slurm/setup.sbatch`. That also caches the CLIP ViT-L/14 backbone;
refresh `slurm/venv-lock-<tag>.txt` from `$VQ_VENV_IMG.freeze.txt` afterwards. Then
`sbatch slurm/geo_eval.sbatch`:

1. `data` downloads `test.csv` and the five OSV-5M test zips (~9.4 GB, six files) into
   `data/osv5m/` and writes the val/test manifests (seed 0).
2. `predict` caches GeoCLIP's top-50 for every image in one `.npz`.
3. `tune` searches the aggregation settings on **val only** and freezes them in
   `results/geo-params.yaml` (+ `geo-val.md`).
4. `test` reports the test split **once** to `results/geo-eval.md`. It refuses to overwrite.
5. `mot17` locates each MOT17 video with the frozen settings and a Qwen second opinion, and
   writes `results/geo-mot17.md` and one HTML map per sequence in `results/geo-maps/`.

Commit `geo-eval.md`, `geo-val.md`, `geo-mot17.md` and `geo-params.yaml`. Copy the frozen values
into the `geo:` section of `configs/fir.yaml` and `configs/default.yaml`.

## Changing versions

All of these are in `slurm/env.sh` and can be overridden from the environment:
`VQ_TRT_TAG` (and the matching `VQ_TORCH_INDEX`), `VQ_VLLM_TAG`, `VQ_VLM_MODEL`,
`VQ_SIGLIP_MODEL`, `VQ_YOLO_WEIGHTS`. Changing `VQ_TRT_TAG` creates a new venv image (and needs a new lock file). TensorRT
engines must be rebuilt after any TensorRT or GPU change.
