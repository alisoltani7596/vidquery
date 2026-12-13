"""The person tracker behind the player's box: follows one person by appearance and motion."""

from __future__ import annotations

import numpy as np

from vidquery.service.tracks import Detections, TrackParams, smooth
from vidquery.service.vectorstore import Row

DIM = 16


def unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


def scene(
    people: dict[str, tuple[np.ndarray, list[tuple[float, float] | None]]], period: float = 0.5
) -> tuple[Detections, dict[tuple[str, int], int]]:
    """One video; each person has an embedding and a centre x per sample (None: not detected).
    Returns the detections and (person, sample) -> detection index."""
    rows: list[Row] = []
    vecs: list[np.ndarray] = []
    where: dict[tuple[str, int], int] = {}
    rng = np.random.default_rng(0)
    n = max(len(path) for _, path in people.values())
    for i in range(n):
        for name, (emb, path) in people.items():
            if i >= len(path) or path[i] is None:
                continue
            cx, h = path[i]  # type: ignore[misc]
            box = (cx - h / 4, 0.5 - h / 2, cx + h / 4, 0.5 + h / 2)
            where[(name, i)] = len(rows)
            rows.append(Row(len(rows), "v", i * period, i * 5, "crop", box, 0.9))
            vecs.append(unit(emb + 0.05 * rng.normal(size=DIM)))
        rows.append(Row(len(rows), "v", i * period, i * 5, "frame", None, None))
        vecs.append(unit(rng.normal(size=DIM)))
    det = Detections(rows, np.stack(vecs))
    # Detection indices skip the whole-frame rows.
    crop_ids = [r.id for r in rows if r.kind == "crop"]
    return det, {k: crop_ids.index(v) for k, v in where.items()}


def test_follows_the_seed_person_through_a_crossing() -> None:
    rng = np.random.default_rng(1)
    a, b = unit(rng.normal(size=DIM)), unit(rng.normal(size=DIM))
    # A walks right, B walks left; they cross at sample 4 (same place, same size).
    xs = [0.2 + 0.05 * i for i in range(9)]
    det, idx = scene({"A": (a, [(x, 0.4) for x in xs]), "B": (b, [(1.0 - x, 0.4) for x in xs])})
    tr = det.track("v", idx[("A", 0)], 0.0, 4.0, TrackParams(min_sim=0.7))
    assert [p.row for p in tr] == [idx[("A", i)] for i in range(9)]
    centres = [(p.box[0] + p.box[2]) / 2 for p in tr]
    assert np.all(np.diff(centres) > 0)  # never switched to B, who moves left


def test_stops_after_a_long_gap_and_bridges_a_short_one() -> None:
    a = unit(np.random.default_rng(2).normal(size=DIM))
    short = [(0.3, 0.4), (0.32, 0.4), None, (0.36, 0.4), (0.38, 0.4)]
    det, idx = scene({"A": (a, short)})
    assert len(det.track("v", idx[("A", 0)], 0.0, 2.0, TrackParams(max_gap_s=1.0))) == 4
    assert len(det.track("v", idx[("A", 0)], 0.0, 2.0)) == 2  # the default stops at a miss
    long = [(0.3, 0.4), (0.32, 0.4), None, None, None, (0.4, 0.4)]
    det, idx = scene({"A": (a, long)})
    assert len(det.track("v", idx[("A", 0)], 0.0, 2.5, TrackParams(max_gap_s=1.0))) == 2


def test_does_not_jump_to_another_person_in_the_same_place() -> None:
    rng = np.random.default_rng(3)
    a, b = unit(rng.normal(size=DIM)), unit(rng.normal(size=DIM))
    # A leaves after sample 2; B appears where A was.
    det, idx = scene({"A": (a, [(0.5, 0.4)] * 3), "B": (b, [None, None, None, (0.5, 0.4)])})
    tr = det.track("v", idx[("A", 0)], 0.0, 1.5)
    assert [p.row for p in tr] == [idx[("A", i)] for i in range(3)]


def test_rejects_implausible_moves_and_stays_inside_the_segment() -> None:
    a = unit(np.random.default_rng(4).normal(size=DIM))
    det, idx = scene({"A": (a, [(0.2, 0.3), (0.21, 0.3), (0.8, 0.3), (0.22, 0.3)])})
    tr = det.track("v", idx[("A", 1)], 0.5, 1.5, TrackParams(max_move=0.6, max_gap_s=1.0))
    assert [p.t for p in tr] == [0.5, 1.5]  # 0.0 is outside [t0, t1]; the jump at 1.0 is not A


def test_find_and_smooth() -> None:
    a = unit(np.random.default_rng(5).normal(size=DIM))
    det, idx = scene({"A": (a, [(0.3, 0.4)])})
    assert det.find("v", 0.0, [0.2, 0.3, 0.4, 0.7]) == idx[("A", 0)]
    assert det.find("v", 0.0, [0.7, 0.1, 0.9, 0.3]) is None
    wobble = [(0.1 + (0.02 if i % 2 else -0.02), 0.2, 0.3, 0.8) for i in range(6)]
    out = smooth(wobble, [i * 0.5 for i in range(6)], 0.75)
    inner = [b[0] for b in out[1:-1]]
    assert max(inner) - min(inner) < 0.04 * 0.6  # the wobble shrinks
    lone = smooth(wobble[:2], [0.0, 5.0], 0.75)  # far apart in time: left as they are
    assert lone == wobble[:2]


def test_motion_gate_measures_shifts_in_pixels_not_frame_fractions() -> None:
    a = unit(np.random.default_rng(5).normal(size=DIM))
    # 0.12 of the width per sample at height 0.3: 0.4 box heights in fractions, but 0.71 on a
    # 16:9 frame, where the width fraction is 1.78x longer in pixels.
    rows = [
        Row(0, "v", 0.0, 0, "crop", (0.30, 0.35, 0.40, 0.65), 0.9),
        Row(1, "v", 0.5, 15, "crop", (0.42, 0.35, 0.52, 0.65), 0.9),
    ]
    vecs = np.stack([a, a])
    square = Detections(rows, vecs)
    wide = Detections(rows, vecs, aspect={"v": 16 / 9})
    p = TrackParams(max_move=0.5)
    assert len(square.track("v", 0, 0.0, 0.5, p)) == 2
    assert len(wide.track("v", 0, 0.0, 0.5, p)) == 1
