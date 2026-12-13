#!/usr/bin/env python
"""Tune the search score floor and the person tracker on the library (val queries only).

    python scripts/tune_search.py --library DIR --text-encoder DIR \\
        --queries data/mot17_groot_queries.jsonl --mot17-gt DIR --md search-tuning.md

Score floor. Raw SigLIP cosines are low even for good matches, and a search always returns the
nearest crops, so a description of someone who is not in a video still gets results there. For
each val query, the best segment overlapping its ground truth (searched in its own video) is a
positive. Negatives are descriptions written to be absent from every video (ABSENT), searched in
each video, and the val queries searched in the Commons videos (approximate: a generic
description can match someone there). Per floor, the table gives the share of positives kept,
the share of negative searches that come back empty, and val R@k searched over the 7 MOT17
videos as the retrieval eval does.

The floor is a raw cosine. A per-query z-score (the segment score against the query's scores
over the whole library) is compared with it by ROC AUC, positives against absent descriptions.

Tracker. Crops in the same frame are different people; crops in consecutive samples that are
each other's best overlap (IoU >= 0.5) are nearly always the same person. Their embedding
cosines and centre shifts give the ranges for the gates. Then, against MOT17 ground truth
(``--mot17-gt``: the ``train/`` folder of MOT17Labels.zip): a library crop is on the queried
person when it overlaps one of the query's GroOT track boxes in the same frame with IoU >= 0.5.
For each val query's top segment on its ground truth, the old overlay (every hit within 0.6 s of
the playhead) and the tracker (seeded on the segment's best crop) are scored per sampled frame:
the share of drawn boxes on the queried person, wrong-person boxes per frame, and coverage (the
share of frames where the person was detected that show a box on them).
"""

from __future__ import annotations

import argparse
import configparser
import itertools
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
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


def auc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """P(a random positive scores above a random negative), ties count half."""
    p, n = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(np.mean((p > n) + 0.5 * (p == n)))


def floor_section(
    search: Searcher,
    enc: OnnxTextEncoder,
    val: list[dict[str, Any]],
    videos: list[str],
    vectors: np.ndarray,
) -> list[str]:
    mot = sorted(v for v in videos if v.startswith("MOT17-"))
    qv = {t: enc.encode([t])[0] for t in {r["query"] for r in val} | set(ABSENT)}
    qv |= {t: enc.encode([t])[0] for t, _ in EXAMPLES}
    lib = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    stats = {t: ((s := lib @ v).mean(), s.std()) for t, v in qv.items()}

    def z(text: str, score: float) -> float:
        mu, sd = stats[text]
        return float((score - mu) / max(sd, 1e-9))

    pos: list[float] = []
    pos_z: list[float] = []
    wrong_time: list[float] = []
    missing = 0
    for r in val:
        segs = search(qv[r["query"]], [r["video_id"]], None)
        good = [s.score for s in segs if is_hit(s, r["ranges"], 0.0)]
        bad = [s.score for s in segs if not is_hit(s, r["ranges"], 0.0)]
        if good:
            pos.append(max(good))
            pos_z.append(z(r["query"], max(good)))
        else:
            missing += 1
        if bad:
            wrong_time.append(max(bad))
    absent, absent_z = [], []
    for t in ABSENT:
        for v in videos:
            if segs := search(qv[t], [v], None):
                absent.append(segs[0].score)
                absent_z.append(z(t, segs[0].score))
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
        f"* ROC AUC, positives vs absent descriptions: raw cosine {auc(pos, absent):.3f}, "
        f"per-query z-score {auc(pos_z, absent_z):.3f}",
        f"* z-scores: positives {q(pos_z)}; absent {q(absent_z)}",
    ]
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


class GroundTruth:
    """MOT17 ground-truth boxes per (video, frame), as fractions of the frame."""

    def __init__(self, train_dir: Path) -> None:
        self.boxes: dict[tuple[str, int], dict[int, tuple[float, float, float, float]]] = {}
        self.aspect: dict[str, float] = {}
        for seq in sorted(train_dir.glob("MOT17-*-FRCNN")):
            video = "-".join(seq.name.split("-")[:2])
            cfg = configparser.ConfigParser()
            cfg.read(seq / "seqinfo.ini")
            w, h = float(cfg["Sequence"]["imWidth"]), float(cfg["Sequence"]["imHeight"])
            self.aspect[video] = w / h
            gt = np.loadtxt(seq / "gt" / "gt.txt", delimiter=",", ndmin=2)
            for f, tid, x, y, bw, bh, *_ in gt:
                box = (x / w, y / h, (x + bw) / w, (y + bh) / h)
                self.boxes.setdefault((video, int(f)), {})[int(tid)] = box

    def on(self, det: Detections, i: int, tracks: Sequence[int]) -> bool:
        """Is detection i one of these ground-truth tracks? (library frame_index is 0-based,
        MOT frame numbers 1-based)"""
        r = det.rows[i]
        gt = self.boxes.get((r.video_id, r.frame_index + 1), {})
        return any(iou(det.box(i), gt[t]) >= 0.5 for t in tracks if t in gt)

    def matched_share(self, det: Detections) -> float:
        """Share of MOT17 library crops that overlap some ground-truth box (sanity check of the
        frame and coordinate mapping)."""
        flags = [
            self.on(det, i, list(self.boxes.get((r.video_id, r.frame_index + 1), {})))
            for i, r in enumerate(det.rows)
            if r.video_id in self.aspect
        ]
        return float(np.mean(flags)) if flags else 0.0


def gt_section(
    search: Searcher,
    enc: OnnxTextEncoder,
    det: Detections,
    gt: GroundTruth,
    val: list[dict[str, Any]],
    periods: Mapping[str, float],
) -> list[str]:
    cases = []  # (video, segment, track ids, seed)
    no_seed = wrong_seed = 0
    for r in val:
        v = r["video_id"]
        segs = search(enc.encode([r["query"]])[0], [v], None)
        seg = next((s for s in segs if is_hit(s, r["ranges"], 0.0)), None)
        crops = [h for h in seg.hits if h.box is not None] if seg else []
        if not seg or not crops:
            no_seed += 1
            continue
        best = max(crops, key=lambda h: h.score)
        seed = det.find(v, best.timestamp, best.box or [])
        if seed is None:
            no_seed += 1
            continue
        if not gt.on(det, seed, r["track_ids"]):
            wrong_seed += 1
            continue
        cases.append((v, seg, list(r["track_ids"]), seed))

    def score_old() -> tuple[float, float, float]:
        on = drawn = covered = visible = 0
        for v, seg, tracks, _ in cases:
            boxed = [h for h in seg.boxes() if h.box is not None]
            ids = [det.find(v, h.timestamp, h.box or []) for h in boxed]
            hits = [
                (h.timestamp, i is not None and gt.on(det, i, tracks))
                for h, i in zip(boxed, ids, strict=True)
            ]
            for t in det.times(v, seg.start, seg.end):
                near = [ok for ht, ok in hits if abs(ht - t) <= 0.6]
                drawn += len(near)
                on += sum(near)
                if any(gt.on(det, int(i), tracks) for i in det.at(v, float(t))):
                    visible += 1
                    covered += any(near)
        frames = sum(len(det.times(v, s.start, s.end)) for v, s, _, _ in cases)
        return on / max(drawn, 1), (drawn - on) / max(frames, 1), covered / max(visible, 1)

    def score_track(p: TrackParams) -> tuple[float, float, float, float]:
        on = drawn = covered = visible = switches = 0
        for v, seg, tracks, seed in cases:
            tr = det.track(v, seed, seg.start, seg.end, p, periods.get(v, 0.5))
            have = {round(x.t, 3): gt.on(det, x.row, tracks) for x in tr}
            flags = [have[round(x.t, 3)] for x in tr]
            switches += sum(a and not b for a, b in itertools.pairwise(flags))
            drawn += len(tr)
            on += sum(flags)
            for t in det.times(v, seg.start, seg.end):
                if any(gt.on(det, int(i), tracks) for i in det.at(v, float(t))):
                    visible += 1
                    covered += have.get(round(float(t), 3), False)
        frames = sum(len(det.times(v, s.start, s.end)) for v, s, _, _ in cases)
        return (
            on / max(drawn, 1),
            (drawn - on) / max(frames, 1),
            covered / max(visible, 1),
            switches / max(len(cases), 1),
        )

    base = TrackParams()
    sweep: list[tuple[str, TrackParams]] = [("defaults", base)]
    sweep += [
        (f"appearance_weight={w}", replace(base, appearance_weight=w))
        for w in (0.0, 0.5, 2.0, 4.0, 100.0)
    ]
    sweep += [(f"min_sim={m}", replace(base, min_sim=m)) for m in (0.0, 0.6, 0.8, 0.85)]
    sweep += [(f"max_move={m}", replace(base, max_move=m)) for m in (0.3, 0.8, 1.2)]
    sweep += [(f"max_scale={m}", replace(base, max_scale=m)) for m in (1.25, 2.0)]
    sweep += [(f"max_gap_s={m}", replace(base, max_gap_s=m)) for m in (0.5, 1.5, 2.0)]
    old = score_old()
    lines = [
        "",
        "### Against MOT17 ground truth",
        "",
        f"Library crops matching a ground-truth box (mapping check): {gt.matched_share(det):.1%}. "
        f"{len(cases)} val queries whose top segment on the ground truth starts from a crop of "
        f"the queried person ({wrong_seed} start on someone else, {no_seed} have no such "
        "segment or crop). Defaults: "
        + ", ".join(f"{k}={getattr(base, k)}" for k in base.__slots__),
        "",
        "| overlay | boxes on the queried person | wrong boxes per frame | coverage "
        "| switches away per track |",
        "|---|---|---|---|---|",
        f"| old: every hit within 0.6 s | {old[0]:.1%} | {old[1]:.2f} | {old[2]:.1%} | – |",
    ]
    for name, p in sweep:
        r = score_track(p)
        lines.append(f"| track, {name} | {r[0]:.1%} | {r[1]:.2f} | {r[2]:.1%} | {r[3]:.2f} |")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--library", type=Path, required=True, help="dir with embeddings.parquet")
    ap.add_argument("--text-encoder", type=Path, required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--md", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--mot17-gt", type=Path, help="train/ folder of MOT17Labels.zip")
    ap.add_argument("--manifest", type=Path, help="library manifest.json (frame sizes)")
    args = ap.parse_args()

    rows, vectors = read_parquet(args.library / "embeddings.parquet")
    store = InMemoryStore(rows, vectors)
    periods = sample_periods(rows)
    pads = {v: p / 2 for v, p in periods.items()}
    search = Searcher(store, pads)
    enc = OnnxTextEncoder(args.text_encoder, args.threads)
    val = load_val(args.queries)
    videos = sorted(periods)
    aspect: dict[str, float] = {}
    if args.manifest:
        for v in json.loads(args.manifest.read_text(encoding="utf-8"))["videos"]:
            if v.get("source_size"):
                aspect[v["video_id"]] = v["source_size"][0] / v["source_size"][1]
    gt = GroundTruth(args.mot17_gt) if args.mot17_gt else None
    if gt:
        aspect = {**gt.aspect, **aspect}
    det = Detections(*store.crops(), aspect=aspect)

    lines = ["# Search tuning: score floor and person tracker", ""]
    lines += [f"{len(rows)} rows, {len(det)} person crops, {len(videos)} videos.", ""]
    lines += [f"Frame aspect ratios known for {len(aspect)} videos.", ""]
    lines += floor_section(search, enc, val, videos, vectors)
    lines.append("")
    pair_lines, _ = pair_stats(det, periods)
    lines += pair_lines
    lines += tracker_section(search, enc, det, val, periods, [TrackParams()])
    if gt:
        lines += gt_section(search, enc, det, gt, val, periods)
    text = "\n".join(lines) + "\n"
    args.md.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
