# Retrieval evaluation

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

## Queries: GroOT captions on MOT17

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
* **Short captions.** Captions of 4 words or fewer are dropped (see [Limitations](limitations.md)).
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

## Results: test split, scored once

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

## Examples from the test split

The three GIFs were picked by a rule, not by eye. Each is the first test query (by id) whose
verified top-1 segment is 3 to 8 s long and that is:
1. correct at tIoU 0.5 on a static camera;
2. correct at tIoU 0.5 for an action caption on a moving camera;
3. wrong, with no overlap with any of its ground truth.

`slurm/demo.sbatch` renders them with the frozen settings over the 7 labelled videos. The caption
shows the query, segment and `vlm=` (the verifier's p(yes)), and boxes mark the retrieved person.

| correct, static camera | correct, action caption, moving camera | wrong |
|---|---|---|
| ![Top segment for "woman wearing a black skirt with white tank top and blue backpack"](demo-hit-static.gif) | ![Top segment for "man listening to music while walking"](demo-hit-action.gif) | ![Top segment for "man wearing blue shirt with a backpack"](demo-miss.gif) |
| "woman wearing a black skirt with white tank top and blue backpack": MOT17-02, 15.2–19.8 s, tIoU 0.54 | "man listening to music while walking": MOT17-11, 7.8–11.2 s, tIoU 0.77 | "man wearing blue shirt with a backpack": the ground truth is in MOT17-02, but the top segment is MOT17-13, 20.8–23.2 s, with p(yes) 0.97. The eval can't tell whether that person also fits the words, because GroOT gives ground truth only for the tracks it captioned this way. |

The frames come from MOT17 (MOTChallenge, CC BY-NC-SA 3.0), so these GIFs are CC BY-NC-SA 3.0
too.

## Search settings of the live demo

The demo service adds two settings on top of the frozen ones, also tuned on the val split only: a cosine floor below which a search returns nothing, and the tracker that keeps the player's box on one person. Both are scored against MOT17 ground truth in [`results/search-tuning.md`](../results/search-tuning.md).
