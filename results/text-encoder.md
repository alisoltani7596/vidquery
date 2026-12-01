# Text encoder variants (FP32 vs dynamic INT8 vs FP16)

2026-12-01, GitHub Actions run 46754984672 (text-encoder-study.yml), ubuntu-latest 4 vCPU / 16 GB. Built from the library bundle's FP32 SigLIP 2 text tower; scored on the 69 GroOT val queries only.

| variant | size | peak RSS | load s | p50/p95 ms (1 thr) | p50/p95 ms (2 thr) | p50/p95 ms (4 thr) | top-1 agree | top-10 overlap (min) | min cosine | passes |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | 2.7 GB | 1,982 MB | 8.02 | 416.4 / 426.5 | 221.0 / 230.4 | 204.3 / 223.0 | 1.000 | 1.000 (1.0) | 1.0000 | yes |
| int8 | 712.9 MB | 1,372 MB | 3.69 | 150.4 / 153.6 | 85.0 / 87.7 | 84.9 / 96.0 | 0.580 | 0.701 (0.2) | 0.7812 | no |
| int8-matmul | 1.5 GB | 3,140 MB | 2.89 | 151.8 / 153.5 | 86.3 / 89.9 | 83.2 / 102.4 | 0.507 | 0.712 (0.1) | 0.7924 | no |
| **fp16** | 1.4 GB | 4,625 MB | 4.37 | 430.6 / 446.7 | 227.2 / 232.8 | 211.9 / 240.1 | 1.000 | 0.999 (0.9) | 1.0000 | yes |

69 val queries (split `val`; the test split is not used), top-10 exact inner-product hits over all 5190 library rows. A variant passes at mean top-10 overlap >= 0.95 with FP32; the winner (bold) is the smallest passing variant on disk.
Peak RSS: a fresh process with onnxruntime, tokenizers and NumPy only. Load s: InferenceSession creation from local disk (the GCS download comes on top; it is measured on Cloud Run).
CPU: INTEL(R) XEON(R) PLATINUM 8573C (4 CPUs), onnxruntime 1.32.0.
- fp32: {"build_s": 15.1}
- int8: {"build_s": 39.2, "op_types": ["MatMul", "Gather"], "per_channel": true}
- int8-matmul: {"build_s": 51.2, "op_types": ["MatMul"], "per_channel": true}
- fp16: {"build_s": 33.2, "kept_fp32_ops": []}

Build peak RSS (one process per variant): fp32 4.1 GB, int8 10.9 GB, int8-matmul 8.6 GB, fp16 7.2 GB.

Dynamic INT8 breaks retrieval (top-10 overlap 0.70; INT8 MatMul-only 0.71), so neither ships. FP16 matches FP32 (0.999 overlap, min cosine 1.0000) at half the size on disk, but ONNX Runtime's CPU provider has no FP16 kernels for most ops, so it casts weights back to FP32 at load and holds both: peak RSS 4.6 GB vs 2.0 GB for FP32, with the same latency. FP16 is deployed (smallest passing; half the bytes to read at a cold start, faster load) and read through a Cloud Storage FUSE mount, so the file does not also sit in Cloud Run's in-memory filesystem; the api is sized 2 vCPU / 6 GiB.
