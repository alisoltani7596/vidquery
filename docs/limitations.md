# Limitations

* **Retrieval is per frame.** SigLIP sees single frames or crops, so motion phrases like
  *"walking left"* are only weakly grounded. Direction and actions would need tracking (e.g.
  ByteTrack over the detections) plus motion features or a video encoder.
* **No multi-object tracker.** Segments are merged by time, not by identity, so two different
  people matching the query close together become one segment. The demo service follows one
  person through a segment for its box (motion and appearance, `service/tracks.py`), and it stops
  at the first missed detection rather than risk drifting onto someone else.
* **The search often picks the wrong person.** In 39 of 67 val segments that overlap the ground
  truth in time, the best-matching crop is someone else (SigLIP crops of people in one street
  look alike: same-frame cosines have a median of 0.81). Retrieval recall is measured on time
  ranges, so it does not show this ([`results/search-tuning.md`](../results/search-tuning.md)).
* **Score calibration.** Frame and crop cosines are merged on one scale with a fixed margin
  (`query.score_margin`); the demo adds a cosine floor tuned on val. Both are dataset-specific.
* **Sampling rate bounds recall.** At 2 fps, events shorter than ~0.5 s can be missed, and segment
  boundaries are only accurate to one sampling period.
* **The verifier is slow and expensive.** One VLM call per verified segment; its benefit has to be
  shown by the eval ([evaluation.md](evaluation.md)).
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
  unquantized ([benchmarks.md](benchmarks.md)). Future work: explicit Q/DQ quantization with TensorRT Model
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
