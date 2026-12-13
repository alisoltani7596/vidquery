#!/usr/bin/env python
"""Tune the search score floor and the person tracker on the library (val queries only).

    python scripts/tune_search.py --library DIR --text-encoder DIR \\
        --queries data/mot17_groot_queries.jsonl --md search-tuning.md

Score floor. Raw SigLIP cosines are low even for good matches, and a search always returns the
nearest crops, so a description of someone who is not in a video still gets results there. For
each val query, the best segment overlapping its ground truth (searched in its own video) is a
positive. Negatives are descriptions written to be absent from every video (ABSENT), searched in
each video, and the val queries searched in the Commons videos (approximate: a generic
description can match someone there). Per floor, the table gives the share of positives kept,
the share of negative searches that come back empty, and val R@k searched over the 7 MOT17
videos as the retrieval eval does.

Tracker. Crops in the same frame are different people; crops in consecutive samples that are
each other's best overlap (IoU >= 0.5) are nearly always the same person. Their embedding
cosines set the appearance threshold, and their centre shifts the motion gate. The tracker then
runs from the best crop of each val query's top segment and is compared with the old overlay
(every hit within 0.6 s of the playhead): boxes on screen per sampled frame, frames with no box
inside the box's time span, and jumps of more than half a box height between samples.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vidquery.segments import filter_hits, merge_hits, temporal_iou, temporal_overlap
from vidquery.service.search import to_hit
from vidquery.service.textenc import OnnxTextEncoder
from vidquery.service.tracks import Detections, TrackParams, iou
from vidquery.service.vectorstore import InMemoryStore, read_parquet
from vidquery.types import Segment

TOP_K, MARGIN, GAP_S = 100, 0.05, 3.0  # the service's search settings
COMMONS = [
    "tokyo-shibuya",
    "singapore-robinson-road",
    "stockholm-katarinavagen",
    "prague-fugnerovo",
]
ABSENT = [
    "a firefighter in full protective gear",
    "a woman in a white wedding dress",
    "a man in a santa claus costume",
    "a child riding a horse",
    "a nun in a black habit",
    "a person in an astronaut suit",
    "a man in an orange prison jumpsuit",
    "a person in a chicken mascot costume",
    "a soldier in camouflage carrying a rifle",
    "a scuba diver in a wetsuit",
    "a woman in a pink ballet tutu",
    "a man on stilts juggling",
]
EXAMPLES = [("a man carring a red bagback", "prague-fugnerovo")]  # reported from the live demo
FLOORS = [round(x, 3) for x in np.arange(0.06, 0.1451, 0.005)]
Range = tuple[str, float, float]


def load_val(path: Path) -> list[dict[str, Any]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("split") != "val":
            continue
        gt = r["gt"]
        if isinstance(gt, dict):
            r["ranges"] = [(v, float(s), float(e)) for v, rs in gt.items() for s, e in rs]
        else:
            r["ranges"] = [(r["video_id"], float(s), float(e)) for s, e in gt]
        out.append(r)
    return out


def is_hit(seg: Segment, ranges: Sequence[Range], tiou: float) -> bool:
    return any(
        seg.video_id == v
        and temporal_overlap((seg.start, seg.end), (s, e)) > 0
        and temporal_iou((seg.start, seg.end), (s, e)) >= tiou
        for v, s, e in ranges
    )


def q(values: Sequence[float], ps: Sequence[int] = (1, 5, 10, 25, 50, 75, 90, 95, 99)) -> str:
    if not len(values):
        return "n=0"
    arr = np.asarray(values, dtype=np.float64)
    parts = " ".join(f"p{p}={np.percentile(arr, p):.3f}" for p in ps)
    return f"n={len(arr)} {parts}"


class Searcher:
    def __init__(self, store: InMemoryStore, pads: dict[str, float]) -> None:
        self.store, self.pads = store, pads

    def __call__(self, qvec: np.ndarray, videos: Sequence[str], floor: float | None) -> list[Any]:
        found = self.store.search(qvec, TOP_K, list(videos))
        hits = filter_hits([to_hit(r, s) for r, s in found], MARGIN, floor)
        return merge_hits(hits, GAP_S, self.pads)


def sample_periods(rows: Sequence[Any]) -> dict[str, float]:
    times: dict[str, set[float]] = {}
    for r in rows:
        times.setdefault(r.video_id, set()).add(round(r.t, 3))
    out = {}
    for v, ts in times.items():
        d = np.diff(sorted(ts))
        out[v] = float(np.median(d)) if len(d) else 0.5
    return out


def floor_section(
    search: Searcher, enc: OnnxTextEncoder, val: list[dict[str, Any]], videos: list[str]
) -> list[str]:
    mot = sorted(v for v in videos if v.startswith("MOT17-"))
    qv = {t: enc.encode([t])[0] for t in {r["query"] for r in val} | set(ABSENT)}
    qv |= {t: enc.encode([t])[0] for t, _ in EXAMPLES}
    pos: list[float] = []
    wrong_time: list[float] = []
    missing = 0
    for r in val:
        segs = search(qv[r["query"]], [r["video_id"]], None)
        good = [s.score for s in segs if is_hit(s, r["ranges"], 0.0)]
        bad = [s.score for s in segs if not is_hit(s, r["ranges"], 0.0)]
        if good:
            pos.append(max(good))
        else:
            missing += 1
        if bad:
            wrong_time.append(max(bad))
    absent = [segs[0].score for t in ABSENT for v in videos if (segs := search(qv[t], [v], None))]
    commons = [
        segs[0].score
        for r in val
        for v in COMMONS
        if v in videos and (segs := search(qv[r["query"]], [v], None))
    ]
    lines = [
        "## Score floor",
        "",
        f"{len(val)} val queries ({missing} with no segment on their ground truth at all); "
        f"{len(ABSENT)} absent descriptions x {len(videos)} videos; val queries x "
        f"{len(COMMONS)} Commons videos. Scores are cosine similarities.",
        "",
        f"* best segment on the ground truth (positive): {q(pos)}",
        f"* best segment elsewhere in the same video: {q(wrong_time)}",
        f"* absent descriptions, top segment per video: {q(absent)}",
        f"* val queries in Commons videos, top segment: {q(commons)}",
    ]
    for text, vid in EXAMPLES:
        segs = search(qv[text], [vid], None)
        lines.append(f"* example `{text}` in {vid}: " + ", ".join(f"{s.score:.3f}" for s in segs))
    lines += [
        "",
        "| floor | positives kept | absent searches empty | Commons searches empty "
        "| R@1/5/10 tIoU 0.3 | R@1/5/10 tIoU 0.5 |",
        "|---|---|---|---|---|---|",
    ]
    for floor in [None, *FLOORS]:
        f = -1.0 if floor is None else floor
        rec: dict[float, np.ndarray] = {}
        for tiou in (0.3, 0.5):
            hits = np.zeros(3)
            for r in val:
                segs = search(qv[r["query"]], mot, floor)
                flags = [is_hit(s, r["ranges"], tiou) for s in segs]
                hits += [any(flags[:k]) for k in (1, 5, 10)]
            rec[tiou] = hits / len(val)
        lines.append(
            f"| {'none' if floor is None else f'{floor:.3f}'} "
            f"| {np.mean([p >= f for p in pos]):.0%} "
            f"| {np.mean([a < f for a in absent]):.0%} "
            f"| {np.mean([c < f for c in commons]):.0%} "
            f"| {' / '.join(f'{x:.3f}' for x in rec[0.3])} "
            f"| {' / '.join(f'{x:.3f}' for x in rec[0.5])} |"
        )
    return lines


def pair_stats(det: Detections, periods: dict[str, float]) -> tuple[list[str], dict[str, Any]]:
    same_cos: list[float] = []
    same_shift: list[float] = []
    same_scale: list[float] = []
    diff_cos: list[float] = []
    app_shift: list[float] = []
    for v, period in periods.items():
        ts = det.times(v, -1.0, 1e9)
        for t in ts:
            ix = det.at(v, float(t))
            if len(ix) > 1:
                sims = det.vectors[ix] @ det.vectors[ix].T
                diff_cos += list(sims[np.triu_indices(len(ix), 1)])
        for a, b in itertools.pairwise(ts):
            if b - a > 1.5 * period:
                continue
            ia, ib = det.at(v, float(a)), det.at(v, float(b))
            if not len(ia) or not len(ib):
                continue
            m = np.array([[iou(det.box(int(i)), det.box(int(j))) for j in ib] for i in ia])
            c = det.vectors[ia] @ det.vectors[ib].T
            for r in range(len(ia)):
                k = int(np.argmax(m[r]))
                if m[r, k] >= 0.5 and int(np.argmax(m[:, k])) == r:
                    ba, bb = det.box(int(ia[r])), det.box(int(ib[k]))
                    same_cos.append(float(c[r, k]))
                    same_shift.append(_shift(ba, bb))
                    same_scale.append(_scale(ba, bb))
                k = int(np.argmax(c[r]))
                if int(np.argmax(c[:, k])) == r:
                    app_shift.append(_shift(det.box(int(ia[r])), det.box(int(ib[k]))))
    lines = [
        "## Tracker calibration",
        "",
        f"* same person (consecutive samples, mutual best IoU >= 0.5), cosine: {q(same_cos)}",
        f"* different people (same frame), cosine: {q(diff_cos)}",
        f"* same person, centre shift per sample in box heights: {q(same_shift)}",
        f"* same person, height ratio per sample: {q(same_scale)}",
        f"* mutual best cosine pairs, centre shift per sample: {q(app_shift)}",
    ]
    for thr in (0.6, 0.7, 0.75, 0.8, 0.85, 0.9):
        lines.append(
            f"* cosine >= {thr}: same pairs kept {np.mean(np.asarray(same_cos) >= thr):.1%}, "
            f"different pairs let through {np.mean(np.asarray(diff_cos) >= thr):.2%}"
        )
    return lines, {"same_cos": same_cos, "diff_cos": diff_cos}


def _shift(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ha = max(a[3] - a[1], 1e-6)
    dx = (a[0] + a[2]) / 2 - (b[0] + b[2]) / 2
    dy = (a[1] + a[3]) / 2 - (b[1] + b[3]) / 2
    return float(np.hypot(dx, dy) / ha)


def _scale(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ha, hb = max(a[3] - a[1], 1e-6), max(b[3] - b[1], 1e-6)
    return float(max(ha / hb, hb / ha))


def tracker_section(
    search: Searcher,
    enc: OnnxTextEncoder,
    det: Detections,
    val: list[dict[str, Any]],
    periods: dict[str, float],
    grid: Sequence[TrackParams],
) -> list[str]:
    lines = [
        "",
        "Overlay on each val query's top segment (searched in its own video). Old: every hit "
        "within 0.6 s of a sampled frame. New: the best crop followed with TrackParams.",
        "",
        "| overlay | boxes per frame | frames without a box | jumps > 0.5 h | span covered |",
        "|---|---|---|---|---|",
    ]
    segs_by_q = []
    for r in val:
        segs = search(enc.encode([r["query"]])[0], [r["video_id"]], None)
        if segs:
            segs_by_q.append((r["video_id"], segs[0]))
    old = _overlay_old(det, segs_by_q)
    lines.append(
        f"| old (hits near the playhead) | {old[0]:.2f} | {old[1]:.0%} | {old[2]:.0%} | – |"
    )
    for p in grid:
        new = _overlay_new(det, segs_by_q, periods, p)
        lines.append(
            f"| track min_sim={p.min_sim} max_move={p.max_move} | 1.00 | {new[1]:.0%} "
            f"| {new[2]:.0%} | {new[3]:.0%} |"
        )
    return lines


def _overlay_old(det: Detections, segs: list[tuple[str, Any]]) -> tuple[float, float, float]:
    counts, empty, jumps, steps = [], 0, 0, 0
    for v, seg in segs:
        boxed = [h for h in seg.boxes() if h.box is not None]
        if not boxed:
            continue
        lo, hi = boxed[0].timestamp, boxed[-1].timestamp
        prev: list[tuple[float, ...]] = []
        for t in det.times(v, lo, hi):
            near = [tuple(h.box) for h in boxed if abs(h.timestamp - t) <= 0.6]
            counts.append(len(near))
            empty += not near
            if prev and near:
                steps += 1
                # A jump: no box on screen continues one of the previous frame's boxes.
                jumps += min(_shift(a, b) for a in prev for b in near) > 0.5
            prev = near
    n = max(len(counts), 1)
    return float(np.mean(counts)) if counts else 0.0, empty / n, jumps / max(steps, 1)


def _overlay_new(
    det: Detections, segs: list[tuple[str, Any]], periods: dict[str, float], p: TrackParams
) -> tuple[float, float, float, float]:
    empty = frames = jumps = steps = 0
    covered: list[float] = []
    for v, seg in segs:
        crops = [h for h in seg.hits if h.box is not None]
        if not crops:
            continue
        best = max(crops, key=lambda h: h.score)
        seed = det.find(v, best.timestamp, best.box or [])
        if seed is None:
            continue
        tr = det.track(v, seed, seg.start, seg.end, p, periods.get(v, 0.5))
        all_t = det.times(v, seg.start, seg.end)
        covered.append(len(tr) / max(len(all_t), 1))
        span = det.times(v, tr[0].t, tr[-1].t)
        have = {round(x.t, 3) for x in tr}
        frames += len(span)
        empty += sum(round(float(t), 3) not in have for t in span)
        for a, b in itertools.pairwise(tr):
            steps += 1
            jumps += _shift(a.box, b.box) > 0.5
    return 1.0, empty / max(frames, 1), jumps / max(steps, 1), float(np.mean(covered or [0.0]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--library", type=Path, required=True, help="dir with embeddings.parquet")
    ap.add_argument("--text-encoder", type=Path, required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--md", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    rows, vectors = read_parquet(args.library / "embeddings.parquet")
    store = InMemoryStore(rows, vectors)
    periods = sample_periods(rows)
    pads = {v: p / 2 for v, p in periods.items()}
    search = Searcher(store, pads)
    enc = OnnxTextEncoder(args.text_encoder, args.threads)
    val = load_val(args.queries)
    videos = sorted(periods)
    det = Detections(*store.crops())

    lines = ["# Search tuning: score floor and person tracker", ""]
    lines += [f"{len(rows)} rows, {len(det)} person crops, {len(videos)} videos.", ""]
    lines += floor_section(search, enc, val, videos)
    lines.append("")
    pair_lines, _ = pair_stats(det, periods)
    lines += pair_lines
    grid = [
        TrackParams(min_sim=s, max_move=m)
        for s in (0.6, 0.7, 0.75, 0.8, 0.85)
        for m in (0.4, 0.6, 0.9)
    ]
    lines += tracker_section(search, enc, det, val, periods, grid)
    text = "\n".join(lines) + "\n"
    args.md.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
