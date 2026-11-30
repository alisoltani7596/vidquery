# GroOT queries on MOT17 train

Tracks: 546; matched to gt.txt by id: 546, by IoU remap: 0, unmatched: 0 (lowest per-track minimum box IoU 1.000). Tracks never visible (> 0.25): 28.

Distinct captions: {'action': 57, 'appearance': 300}. Dropped: {'action caption too generic': 406, 'action: matches > 3 tracks in a video': 3, 'appearance: matches > 3 tracks in a video': 3, 'caption of 4 words or fewer': 70, 'ground truth shorter than 1 s': 19, 'ground truth in both val and test videos': 10, 'over the cap of 25 per video': 86}.

Val videos: MOT17-04, MOT17-05, MOT17-10; test videos: MOT17-02, MOT17-09, MOT17-11, MOT17-13. Rule: of all ways to pick the val videos, the one minimizing |action share(val) - action share(test)| + |moving-camera share(val) - moving-camera share(test)| over the queries (ties: val size closest to 3/7, then first in order), decided from the query records before any eval run.

| video | camera | split | appearance | action | total |
|---|---|---|---|---|---|
| MOT17-04 | static | val | 21 | 4 | 25 |
| MOT17-05 | moving | val | 23 | 2 | 25 |
| MOT17-10 | moving | val | 18 | 1 | 19 |
| MOT17-02 | static | test | 22 | 0 | 22 |
| MOT17-09 | static | test | 22 | 3 | 25 |
| MOT17-11 | moving | test | 14 | 11 | 25 |
| MOT17-13 | moving | test | 24 | 1 | 25 |

| split | queries | action share | moving-camera share |
|---|---|---|---|
| val | 69 | 0.101 | 0.638 |
| test | 97 | 0.155 | 0.515 |

Total: 166 queries (val 69, test 97); 1 with ground truth in more than one video.
