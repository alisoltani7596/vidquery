# Running on an HPC cluster with Apptainer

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
(see [Limitations](limitations.md)). The pulls are equivalent to:

```bash
apptainer pull $SCRATCH/vidquery/containers/tensorrt_26.03-py3.sif docker://nvcr.io/nvidia/tensorrt:26.03-py3
apptainer pull $SCRATCH/vidquery/containers/vllm-openai_v0.17.1.sif docker://vllm/vllm-openai:v0.17.1
apptainer exec --nv --bind $SCRATCH $SCRATCH/vidquery/containers/tensorrt_26.03-py3.sif nvidia-smi
```

See [`slurm/README.md`](../slurm/README.md) for the knobs (`VQ_*` variables, INT8, using a running vLLM).

The versions behind the reported results are listed in [benchmarks.md](benchmarks.md#versions-used-for-the-reported-results).
