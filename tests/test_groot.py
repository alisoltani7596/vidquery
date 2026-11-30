"""GroOT query builder on a tiny hand-made sequence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vidquery.groot import (
    BuildReport,
    Candidate,
    Track,
    build_queries,
    is_specific_action,
    normalize,
    read_camera_motion,
    split_by_video,
    visible_ranges,
)


def _write_sequence(root: Path, num: str, gt_rows: list[list[float]], fps: int = 10) -> None:
    seq = root / f"MOT17-{num}-FRCNN"
    (seq / "gt").mkdir(parents=True)
    (seq / "seqinfo.ini").write_text(f"[Sequence]\nname=MOT17-{num}-FRCNN\nframeRate={fps}\n")
    np.savetxt(seq / "gt" / "gt.txt", np.array(gt_rows), delimiter=",", fmt="%g")


def test_rules() -> None:
    assert normalize("A man in a RED coat.") == "man in a red coat"
    assert not is_specific_action("a man walking on the sidewalk")
    assert not is_specific_action("woman standing in the background")
    assert is_specific_action("woman holding a little girl")
    assert is_specific_action("a woman using phone while walking")
    # frames 1-3 visible, 4-5 hidden (0.2 s gap, merged), 6, then 25 (gap 1.8 s, new range)
    gt = np.array(
        [[f, 7, 0, 0, 10, 10, 1, 1, 0.9] for f in (1, 2, 3, 6, 25)]
        + [[f, 7, 0, 0, 10, 10, 1, 1, 0.1] for f in (4, 5)]
        + [[8, 7, 0, 0, 10, 10, 0, 1, 1.0]]  # consider = 0
    )
    assert visible_ranges(gt, 7, fps=10) == [(0.0, 0.6), (2.4, 2.5)]


def test_build_queries(tmp_path: Path) -> None:
    mot = tmp_path / "train"
    # video 02: tracks 1, 2 ("man in a red coat"), 3 ("woman in a blue dress"); 4-7 share a
    # caption (dropped: > 3 tracks); 8 has a 3-word caption (dropped: too short)
    rows02 = [[f, t, 10 * t, 0, 10, 20, 1, 1, 1.0] for t in range(1, 9) for f in range(1, 31)]
    _write_sequence(mot, "02", rows02)
    # video 04: track 1 also "man in red coat" -> multi-video query if 02 and 04 share a split
    rows04 = [[f, 1, 0, 0, 10, 20, 1, 1, 1.0] for f in range(1, 21)]
    _write_sequence(mot, "04", rows04)
    caps = {
        1: "man in a red coat",
        2: "A man in a red coat",
        3: "woman in a blue dress",
        8: "girl in pink",
    }
    images, anns = [], []
    for vid, rows in (("02", rows02), ("04", rows04)):
        for f in sorted({int(r[0]) for r in rows}):
            images.append({"id": len(images), "frame_id": f - 1, "seq": vid})
        index = {(img["seq"], img["frame_id"] + 1): img["id"] for img in images}
        for r in rows:
            t = int(r[1])
            app = caps.get(t, "man in black") if vid == "02" else "man in a red coat"
            anns.append(
                {
                    "seq": f"MOT17-{vid}-FRCNN",
                    "image_id": index[(vid, int(r[0]))],
                    "track_id": t,
                    "bbox": r[2:6],
                    "captions": [app, "man walking on the street"],
                }
            )
    groot = tmp_path / "groot.json"
    groot.write_text(json.dumps({"images": images, "annotations": anns}))

    queries, report = build_queries(groot, mot, sequences=("02", "04"), n_val_videos=0)
    assert report.matched_by_id == 9 and report.unmatched == 0 and report.min_iou == 1.0
    assert report.dropped["action caption too generic"] == 9
    assert report.dropped["appearance: matches > 3 tracks in a video"] == 1
    assert report.dropped["caption of 4 words or fewer"] == 1
    by_text = {q["query"]: q for q in queries}
    assert set(by_text) == {"man in a red coat", "woman in a blue dress"}
    red = by_text["man in a red coat"]
    assert red["gt"] == {"MOT17-02": [[0.0, 3.0]], "MOT17-04": [[0.0, 2.0]]}
    assert red["track_ids"] == {"MOT17-02": [1, 2], "MOT17-04": [1]}
    blue = by_text["woman in a blue dress"]
    assert blue["video_id"] == "MOT17-02" and blue["gt"] == [[0.0, 3.0]]
    assert blue["track_ids"] == [3] and blue["source"] == "groot" and blue["split"] == "test"

    # With one val video, 02 and 04 land in different splits and the shared caption is dropped.
    queries, report = build_queries(groot, mot, sequences=("02", "04"), n_val_videos=1)
    assert [q["query"] for q in queries] == ["woman in a blue dress"]
    assert report.dropped["ground truth in both val and test videos"] == 1


def _cand(kind: str, key: str, video: str) -> Candidate:
    track = Track(video, 1, None, None, np.array([1]), np.zeros((1, 4)), 1, 1.0, [(0.0, 2.0)])
    return Candidate(kind, key, key, {video: [track]})


def test_split_matches_action_and_camera_shares() -> None:
    # A: static, 4 appearance; B: moving, 4 appearance; C: moving, 2 appearance + 2 action.
    cands = [_cand("appearance", f"{v}{i}", v) for v in "AB" for i in range(4)]
    cands += [_cand("appearance", "c1", "C"), _cand("appearance", "c2", "C")]
    cands += [_cand("action", "c3", "C"), _cand("action", "c4", "C")]
    camera = {"A": "static", "B": "moving", "C": "moving"}
    report = BuildReport()
    chosen = split_by_video(cands, list("ABC"), 1, 25, 0, report, camera)
    # val A: |0 - .25| + |0 - 1| = 1.25; val B: |0 - .25| + |1 - .5| = .75; val C: .5 + .5 = 1.
    # Query counts alone would tie and pick A.
    assert report.val_videos == ["B"] and report.test_videos == ["A", "C"]
    assert report.split_stats["val"] == {"queries": 4.0, "action_share": 0.0, "moving_share": 1.0}
    assert report.split_stats["test"] == {
        "queries": 8.0,
        "action_share": 0.25,
        "moving_share": 0.5,
    }
    assert len(chosen) == 12


def test_read_camera_motion() -> None:
    camera = read_camera_motion(Path(__file__).parents[1] / "data" / "mot17_locations.json")
    assert {v: camera[f"MOT17-{v}"] for v in ("02", "04", "05", "09", "10", "11", "13")} == {
        "02": "static",
        "04": "static",
        "05": "moving",
        "09": "static",
        "10": "moving",
        "11": "moving",
        "13": "moving",
    }
