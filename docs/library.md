# Library bundle for a CPU-only demo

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
[`results/library.md`](../results/library.md); in short:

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
