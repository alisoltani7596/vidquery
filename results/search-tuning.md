# Search tuning: score floor and person tracker

Produced by the **Search tuning** workflow (`scripts/tune_search.py`, run 49047274702,
2026-12-13). Inputs: the deployed library (5,190 rows) and FP16 text encoder, the 69 val
queries only (GroOT captions on MOT17-04, -05 and -10), and MOT17 ground-truth boxes from
MOT17Labels.zip, which is used on the runner and not kept.

**Chosen settings:**

* **Floor.** `min_score` 0.095 (`service/settings.py`). It keeps 97% of correct segments and
  returns nothing for 87% of searches for absent descriptions. Val R@1 goes from 0.275 to 0.261.
* **Tracker.** The defaults in `service/tracks.py`: `min_sim` 0.85, `max_move` 0.3, `max_scale`
  1.25, `max_gap_s` 0.5 and `appearance_weight` 4.
* **Seed.** The segment's best crop. Choosing the best whole track did not start on the right
  person more often (27 and 25 of 67, against 28).

5190 rows, 4401 person crops, 11 videos.

Frame aspect ratios known for 11 videos.

## Score floor

69 val queries (2 with no segment on their ground truth at all); 12 absent descriptions x 11 videos; val queries x 4 Commons videos. Scores are cosine similarities.

* best segment on the ground truth (positive): n=67 p1=0.087 p5=0.097 p10=0.107 p25=0.118 p50=0.134 p75=0.148 p90=0.167 p95=0.175 p99=0.202
* best segment elsewhere in the same video: n=32 p1=0.077 p5=0.080 p10=0.090 p25=0.115 p50=0.132 p75=0.148 p90=0.161 p95=0.174 p99=0.191
* absent descriptions, top segment per video: n=132 p1=0.049 p5=0.053 p10=0.057 p25=0.067 p50=0.077 p75=0.090 p90=0.099 p95=0.109 p99=0.123
* val queries in Commons videos, top segment: n=276 p1=0.061 p5=0.071 p10=0.077 p25=0.088 p50=0.101 p75=0.120 p90=0.133 p95=0.142 p99=0.152
* example `a man carring a red bagback` in prague-fugnerovo: 0.090, 0.074
* ROC AUC, positives vs absent descriptions: raw cosine 0.974, per-query z-score 0.771
* z-scores: positives n=67 p1=1.673 p5=2.226 p10=2.290 p25=2.504 p50=2.824 p75=3.193 p90=3.744 p95=3.998 p99=4.316; absent n=132 p1=1.381 p5=1.561 p10=1.736 p25=2.023 p50=2.343 p75=2.627 p90=3.009 p95=3.193 p99=3.753

| floor | positives kept | absent searches empty | Commons searches empty | R@1/5/10 tIoU 0.3 | R@1/5/10 tIoU 0.5 |
|---|---|---|---|---|---|
| none | 100% | 0% | 0% | 0.275 / 0.522 / 0.594 | 0.145 / 0.290 / 0.333 |
| 0.060 | 100% | 15% | 1% | 0.275 / 0.522 / 0.594 | 0.145 / 0.290 / 0.333 |
| 0.065 | 100% | 20% | 2% | 0.275 / 0.522 / 0.594 | 0.145 / 0.290 / 0.333 |
| 0.070 | 100% | 34% | 4% | 0.275 / 0.522 / 0.594 | 0.145 / 0.304 / 0.348 |
| 0.075 | 100% | 45% | 8% | 0.275 / 0.522 / 0.594 | 0.145 / 0.304 / 0.348 |
| 0.080 | 99% | 56% | 13% | 0.261 / 0.507 / 0.580 | 0.145 / 0.290 / 0.333 |
| 0.085 | 99% | 65% | 20% | 0.261 / 0.507 / 0.580 | 0.145 / 0.275 / 0.319 |
| 0.090 | 99% | 75% | 30% | 0.261 / 0.507 / 0.580 | 0.145 / 0.275 / 0.319 |
| 0.095 | 97% | 87% | 40% | 0.261 / 0.493 / 0.565 | 0.159 / 0.290 / 0.333 |
| 0.100 | 91% | 90% | 49% | 0.246 / 0.449 / 0.536 | 0.159 / 0.290 / 0.333 |
| 0.105 | 91% | 93% | 56% | 0.217 / 0.420 / 0.493 | 0.130 / 0.261 / 0.304 |
| 0.110 | 84% | 95% | 64% | 0.217 / 0.435 / 0.493 | 0.116 / 0.246 / 0.290 |
| 0.115 | 81% | 97% | 70% | 0.188 / 0.377 / 0.406 | 0.130 / 0.246 / 0.275 |
| 0.120 | 73% | 98% | 77% | 0.159 / 0.362 / 0.377 | 0.145 / 0.246 / 0.261 |
| 0.125 | 66% | 99% | 82% | 0.159 / 0.319 / 0.333 | 0.130 / 0.203 / 0.203 |
| 0.130 | 54% | 100% | 86% | 0.116 / 0.246 / 0.261 | 0.101 / 0.174 / 0.203 |
| 0.135 | 49% | 100% | 91% | 0.101 / 0.203 / 0.217 | 0.072 / 0.130 / 0.145 |
| 0.140 | 40% | 100% | 93% | 0.087 / 0.159 / 0.174 | 0.072 / 0.101 / 0.116 |
| 0.145 | 34% | 100% | 96% | 0.087 / 0.145 / 0.145 | 0.058 / 0.072 / 0.072 |

## Tracker calibration

* same person (consecutive samples, mutual best IoU >= 0.5), cosine: n=1877 p1=0.790 p5=0.844 p10=0.871 p25=0.907 p50=0.939 p75=0.958 p90=0.971 p95=0.977 p99=0.984
* different people (same frame), cosine: n=18218 p1=0.608 p5=0.673 p10=0.705 p25=0.761 p50=0.812 p75=0.855 p90=0.890 p95=0.910 p99=0.944
* same person, centre shift per sample in box heights: n=1877 p1=0.001 p5=0.004 p10=0.007 p25=0.022 p50=0.051 p75=0.086 p90=0.117 p95=0.144 p99=0.219
* same person, height ratio per sample: n=1877 p1=1.000 p5=1.001 p10=1.003 p25=1.009 p50=1.025 p75=1.060 p90=1.147 p95=1.212 p99=1.446
* mutual best cosine pairs, centre shift per sample: n=3078 p1=0.002 p5=0.006 p10=0.014 p25=0.047 p50=0.103 p75=0.199 p90=0.468 p95=0.977 p99=4.572
* cosine >= 0.6: same pairs kept 100.0%, different pairs let through 99.21%
* cosine >= 0.7: same pairs kept 99.9%, different pairs let through 91.02%
* cosine >= 0.75: same pairs kept 99.6%, different pairs let through 78.75%
* cosine >= 0.8: same pairs kept 98.8%, different pairs let through 56.66%
* cosine >= 0.85: same pairs kept 94.2%, different pairs let through 27.56%
* cosine >= 0.9: same pairs kept 78.8%, different pairs let through 7.27%

### Against MOT17 ground truth

Library crops matching a ground-truth box (mapping check): 90.4%. 67 val queries have a top segment on their ground truth with person crops. Tracker settings: min_sim=0.85, max_move=0.3, max_scale=1.25, max_gap_s=0.5, appearance_weight=4.0

End to end, every such segment:

| overlay | seeded on the queried person | boxes on the queried person | wrong boxes per frame | coverage |
|---|---|---|---|---|
| old: every hit within 0.6 s | – | 11.4% | 3.33 | 77.2% |
| track, seed = best crop | 28/67 | 28.1% | 0.21 | 35.5% |
| track, seed = best track (mean of all points) | 27/67 | 38.4% | 0.10 | 26.4% |
| track, seed = best track (mean of 3 best points) | 25/67 | 24.0% | 0.23 | 30.9% |

Tracker settings, on the 28 segments whose best crop is the queried person (old overlay there: 28.5% on the person, 2.56 wrong boxes per frame, 87.8% coverage). Grid of 48; the 12 with the most boxes on the person, then the current defaults:

| min_sim | max_move | max_scale | max_gap_s | appearance_weight | on the person | wrong per frame | coverage | switches away |
|---|---|---|---|---|---|---|---|---|
| 0.85 | 0.3 | 1.25 | 0.5 | 4.0 | 97.9% | 0.01 | 60.4% | 0.11 |
| 0.85 | 0.3 | 1.25 | 0.5 | 1.0 | 95.1% | 0.01 | 58.6% | 0.14 |
| 0.85 | 0.2 | 1.25 | 0.5 | 1.0 | 94.8% | 0.01 | 55.3% | 0.14 |
| 0.85 | 0.2 | 1.25 | 0.5 | 4.0 | 94.8% | 0.01 | 55.3% | 0.14 |
| 0.85 | 0.3 | 1.5 | 0.5 | 4.0 | 94.3% | 0.02 | 62.4% | 0.14 |
| 0.7 | 0.3 | 1.25 | 0.5 | 4.0 | 93.9% | 0.02 | 62.9% | 0.14 |
| 0.7 | 0.2 | 1.25 | 0.5 | 1.0 | 92.6% | 0.02 | 57.1% | 0.14 |
| 0.7 | 0.2 | 1.25 | 0.5 | 4.0 | 92.6% | 0.02 | 57.1% | 0.14 |
| 0.85 | 0.5 | 1.25 | 0.5 | 1.0 | 91.8% | 0.03 | 65.5% | 0.29 |
| 0.85 | 0.2 | 1.5 | 0.5 | 1.0 | 91.8% | 0.02 | 57.1% | 0.18 |
| 0.85 | 0.2 | 1.5 | 0.5 | 4.0 | 91.8% | 0.02 | 57.1% | 0.18 |
| 0.85 | 0.5 | 1.25 | 0.5 | 4.0 | 91.6% | 0.03 | 66.8% | 0.29 |
| 0.85 | 0.3 | 1.25 | 0.5 | 4.0 | 97.9% | 0.01 | 60.4% | 0.11 |

