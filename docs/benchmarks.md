# Backends, benchmarks and parity

## Export and parity

The detector and the encoders run behind one `InferenceBackend` interface (numpy in, numpy out;
pre- and post-processing live in `models/`), so every backend is checked against the same
PyTorch FP32 reference.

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

## Versions used for the reported results

| | version |
|---|---|
| GPU | NVIDIA H100 80GB HBM3 (Fir) |
| NVIDIA driver | 580.178.04 for the 2026-11-07 runs (parity, benchmark, ingest); 620.70.06 for the 2026-11-30 runs (onnxruntime re-run, GroOT eval, geolocation, demos). Fir updated the driver in between. |
| TensorRT container | `nvcr.io/nvidia/tensorrt:26.03-py3`: CUDA 13.2.0.046, TensorRT 10.16.0.72 |
| Python packages (venv in that container) | torch 2.14.1+cu130 (CUDA 13.0, cuDNN 9.24), onnxruntime-gpu 1.31.1; full pins in `slurm/venv-lock-26.03-py3.txt` |
| vLLM container | `vllm/vllm-openai:v0.17.1` serving Qwen/Qwen3.5-4B (fallback Qwen/Qwen3.5-2B) |
| Apptainer | 1.3.5 (Fir module) |
