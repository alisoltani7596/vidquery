# Library bundle

2026-11-30, job 7459638, vidquery be87614. Built by `scripts/build_library.py` (`slurm/library.sbatch`); the bundle itself lives in `$SCRATCH/vidquery/library/` and is not committed.

Packed: `vidquery-library.tar.zst`, **2.7 GB** (2.9 GB unpacked), sha256 `b92e82f7faec4a53a9246e7566dbdf0aa635cc7552c40d6c8ff0c5d91a517a3d`.

| Part | Size |
|---|---|
| text encoder (ONNX + tokenizer) | 2.9 GB |
| 480p mp4 | 39.4 MB |
| embeddings.parquet | 22.0 MB |
| thumbnails | 14.4 MB |
| captions.jsonl | 152.0 KB |
| geo JSON | 30.2 KB |
| README.md | 6.0 KB |

5190 embedding rows: 789 frames and 4401 person crops; vectors are float32 × 1152. MOT17 rows are copied from the eval index (vectors identical: max abs diff 0.0); Commons rows come from the same ingest config (TensorRT FP16 encoder and detector, 2 fps).

| Video | Licence | Length | Frames | Crops | mp4 | Thumbs | Captions ok / truncated | Geo error |
|---|---|---|---|---|---|---|---|---|
| MOT17-02 | CC BY-NC-SA 3.0 | 20.0 s | 40 | 381 | 1.2 MB | 573.4 KB | 40 / 0 | – |
| MOT17-04 | CC BY-NC-SA 3.0 | 35.0 s | 70 | 880 | 1.4 MB | 921.6 KB | 70 / 0 | – |
| MOT17-05 | CC BY-NC-SA 3.0 | 59.8 s | 120 | 704 | 4.6 MB | 1.9 MB | 120 / 0 | – |
| MOT17-09 | CC BY-NC-SA 3.0 | 17.5 s | 35 | 303 | 1.6 MB | 583.7 KB | 35 / 0 | – |
| MOT17-10 | CC BY-NC-SA 3.0 | 21.8 s | 44 | 428 | 2.2 MB | 604.2 KB | 44 / 0 | – |
| MOT17-11 | CC BY-NC-SA 3.0 | 30.0 s | 60 | 469 | 3.8 MB | 952.3 KB | 60 / 0 | – |
| MOT17-13 | CC BY-NC-SA 3.0 | 30.0 s | 60 | 326 | 2.6 MB | 942.1 KB | 60 / 0 | – |
| tokyo-shibuya | CC BY 2.0 | 90.0 s | 180 | 199 | 13.2 MB | 4.7 MB | 180 / 0 | 4 km |
| singapore-robinson-road | CC BY 4.0 | 24.2 s | 49 | 598 | 4.2 MB | 880.6 KB | 49 / 0 | 35 km |
| stockholm-katarinavagen | CC BY 3.0 | 29.5 s | 59 | 27 | 2.3 MB | 921.6 KB | 59 / 0 | 440 km |
| prague-fugnerovo | CC BY-SA 3.0 | 35.7 s | 72 | 86 | 2.4 MB | 1.4 MB | 72 / 0 | 468 km |

## Text encoder on the CPU

FP32 ONNX (opset 18), the same export as `results/parity.md`, run with onnxruntime's CPU provider. 74 texts: the val GroOT queries plus 5 demo queries (the test split is not used). `tokenizer.json` alone reproduces the eval tokenizer's ids on all of them: yes.

| Reference | min cosine | mean cosine | max abs | within fp32 tolerance |
|---|---|---|---|---|
| pytorch:fp32 (CPU) | 0.9999999 | 1.0000000 | 7.45e-07 | yes |
| pytorch:fp32 (CUDA, eval path) | 0.9999999 | 1.0000000 | 1.71e-06 | yes |

| Retrieval check (top 10) | top-1 agreement | top-10 overlap |
|---|---|---|
| all rows | 1.000 | 1.000 |
| vs eval engine FAISS hits (MOT17 rows) | 1.000 | 1.000 |

Latency per query, batch 1, tokenization included (AMD EPYC 9454 48-Core Processor; peak RSS 5,035 MB for a process with onnxruntime, NumPy and OpenCV loaded):

| Threads | p50 ms | p95 ms | load s |
|---|---|---|---|
| 1 | 495.4 | 495.9 | 2.98 |
| 4 | 147.6 | 147.8 | 2.59 |
| 8 | 94.1 | 94.3 | 2.2 |
| 16 | 69.5 | 69.9 | 2.21 |

## Captions

Qwen/Qwen3.5-4B (revision 851bf6e), thinking off, temperature 0, max 60 tokens. 789/789 frames captioned, 0 truncated, 0 errors; median 14 words.

Prompt: "Describe what is happening in this video frame in one short sentence of at most 20 words: the place and what the people in it are doing. Do not guess who anyone is."
