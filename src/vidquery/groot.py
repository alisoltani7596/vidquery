"""Eval queries from GroOT captions on the MOT17 train tracks.

GroOT (Type-to-Track, Nguyen et al., NeurIPS 2023; https://uark-cviu.github.io/projects/Type-to-Track/,
CC BY-NC-SA 3.0) gives every ground-truth track of the 7 MOT17 train sequences an
[appearance, action] caption pair, stored on each box in COCO format. This module

1. checks that GroOT track ids are MOT17 ``gt.txt`` ids (box IoU on every shared frame),
2. groups tracks of a video by caption and keeps captions that pick out at most ``max_tracks``
   people in every video they occur in (appearance captions, and action captions that say more
   than "walking on the street"), dropping captions of 4 words or fewer: GroOT does not mark
   every person a short, generic caption like "man in black" fits,
3. takes each track's ground truth from ``gt.txt``: frames with consider flag 1 and visibility
   above ``min_visibility``, in seconds, with gaps under ``merge_gap_s`` closed,
4. caps the queries per video with a fixed seed and splits them by video into val and test, so
   the two never share a scene. The val videos are the ones whose queries match the test queries
   most closely on the share of action captions and of moving-camera videos (see
   ``split_by_video``); the choice uses the query records only, never retrieval results.

The MOT17 test-sequence captions are not used: they sit on tracker output, not ground truth.
"""

from __future__ import annotations

import configparser
import itertools
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

TRAIN_SEQUENCES = ("02", "04", "05", "09", "10", "11", "13")
# gt.txt columns: frame, id, x, y, w, h, consider, class, visibility
FRAME, TID, X, Y, W, H, CONSIDER, CLS, VIS = range(9)

_SUBJECT = {
    "a", "an", "the", "man", "woman", "person", "people", "boy", "girl", "guy", "lady", "child",
    "kid", "men", "women", "someone", "pedestrian", "young", "old", "little", "is", "are",
}  # fmt: skip
_GENERIC_ACTION = {
    "walking", "walk", "walks", "standing", "stand", "stands", "moving", "going", "on", "in",
    "at", "down", "up", "along", "across", "through", "by", "near", "to", "towards", "toward",
    "into", "of", "sidewalk", "street", "road", "pavement", "store", "shop", "mall",
    "background", "foreground", "front", "crosswalk", "side", "left", "right", "away", "from",
    "camera", "area", "plaza", "square", "path", "corner", "way", "out", "over", "around",
    "inside", "outside", "there", "here", "and", "forward", "straight", "past", "street's",
}  # fmt: skip


def video_id_for(seq: str) -> str:
    """'MOT17-02-FRCNN' -> 'MOT17-02' (the id of the converted mp4 in the index)."""
    return "-".join(seq.split("-")[:2])


def normalize(caption: str) -> str:
    text = re.sub(r"[^a-z0-9' ]+", " ", caption.lower())
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"^(a|an|the) ", "", text)


def is_specific_action(caption: str) -> bool:
    """True if the action caption says more than who is walking or standing where."""
    words = set(normalize(caption).split()) - _SUBJECT
    return bool(words - _GENERIC_ACTION)


def read_fps(seqinfo: Path) -> float:
    cfg = configparser.ConfigParser()
    cfg.read(seqinfo)
    return float(cfg["Sequence"]["frameRate"])


def read_camera_motion(locations_json: Path) -> dict[str, str]:
    """'static' or 'moving' per sequence, from the MOT16 paper's table as quoted in
    data/mot17_locations.json (``scene``: "train split; static camera, ...")."""
    data = json.loads(Path(locations_json).read_text(encoding="utf-8"))
    out = {}
    for seq in data["sequences"]:
        m = re.search(r"\b(static|moving) camera\b", seq.get("scene", ""))
        if m:
            out[seq["sequence"]] = m.group(1)
    return out


def read_gt(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", ndmin=2)


def iou_xywh(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise IoU of two [N, 4] arrays of (x, y, w, h) boxes."""
    x1 = np.maximum(a[:, 0], b[:, 0])
    y1 = np.maximum(a[:, 1], b[:, 1])
    x2 = np.minimum(a[:, 0] + a[:, 2], b[:, 0] + b[:, 2])
    y2 = np.minimum(a[:, 1] + a[:, 3], b[:, 1] + b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


@dataclass
class Track:
    video_id: str
    track_id: int
    appearance: str | None
    action: str | None
    frames: np.ndarray  # 1-based MOT frame numbers
    boxes: np.ndarray  # [N, 4] x, y, w, h
    mot_id: int | None = None
    min_iou: float = 0.0
    ranges: list[tuple[float, float]] = field(default_factory=list)

    @property
    def gt_seconds(self) -> float:
        return sum(e - s for s, e in self.ranges)


def load_groot(path: Path, sequences: Iterable[str] = TRAIN_SEQUENCES) -> list[Track]:
    """Tracks of the given MOT17 sequences from a GroOT ``*_coco.json`` file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    frame_of = {img["id"]: int(img["frame_id"]) + 1 for img in data["images"]}
    wanted = {f"MOT17-{s}" for s in sequences}
    rows: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for ann in data["annotations"]:
        vid = video_id_for(ann["seq"])
        if vid in wanted:
            rows[(vid, int(ann["track_id"]))].append(ann)
    tracks = []
    for (vid, tid), anns in sorted(rows.items()):
        anns.sort(key=lambda a: frame_of[a["image_id"]])
        captions = {tuple(a["captions"]) for a in anns}
        if len(captions) != 1:
            raise ValueError(f"{vid} track {tid} has {len(captions)} different caption pairs")
        appearance, action = next(iter(captions))
        tracks.append(
            Track(
                video_id=vid,
                track_id=tid,
                appearance=appearance or None,
                action=action or None,
                frames=np.array([frame_of[a["image_id"]] for a in anns]),
                boxes=np.array([a["bbox"] for a in anns], dtype=float),
            )
        )
    return tracks


def match_track(track: Track, gt: np.ndarray, min_iou: float = 0.9) -> tuple[int | None, float]:
    """MOT17 id of a GroOT track: its own id if every shared frame overlaps by > ``min_iou``,
    else the gt id that best overlaps most of its boxes (if that one passes the same test)."""

    def check(mot_id: int) -> float:
        rows = gt[gt[:, TID] == mot_id]
        by_frame = {int(r[FRAME]): r[X : H + 1] for r in rows}
        shared = [i for i, f in enumerate(track.frames) if int(f) in by_frame]
        if len(shared) < len(track.frames):
            return 0.0
        ref = np.array([by_frame[int(track.frames[i])] for i in shared])
        return float(iou_xywh(track.boxes[shared], ref).min())

    own = check(track.track_id)
    if own > min_iou:
        return track.track_id, own
    votes: Counter[int] = Counter()
    for frame, box in zip(track.frames, track.boxes, strict=True):
        rows = gt[gt[:, FRAME] == frame]
        if len(rows):
            ious = iou_xywh(np.repeat(box[None], len(rows), 0), rows[:, X : H + 1])
            votes[int(rows[int(np.argmax(ious)), TID])] += 1
    if votes:
        best = votes.most_common(1)[0][0]
        score = check(best)
        if score > min_iou:
            return best, score
    return None, own


def visible_ranges(
    gt: np.ndarray,
    mot_id: int,
    fps: float,
    min_visibility: float = 0.25,
    merge_gap_s: float = 1.0,
) -> list[tuple[float, float]]:
    """Seconds where the track is considered and visible; gaps shorter than ``merge_gap_s``
    are closed. Frame f (1-based) covers [(f - 1) / fps, f / fps)."""
    rows = gt[(gt[:, TID] == mot_id) & (gt[:, CONSIDER] == 1) & (gt[:, VIS] > min_visibility)]
    frames = np.unique(rows[:, FRAME].astype(int))
    if not len(frames):
        return []
    ranges: list[list[float]] = []
    for f in frames:
        start, end = (f - 1) / fps, f / fps
        if ranges and start - ranges[-1][1] < merge_gap_s:
            ranges[-1][1] = end
        else:
            ranges.append([start, end])
    return [(round(s, 3), round(e, 3)) for s, e in ranges]


def _merge(ranges: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for s, e in sorted(ranges):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


@dataclass
class Candidate:
    kind: str
    key: str
    text: str
    tracks: dict[str, list[Track]]  # video -> tracks

    @property
    def gt(self) -> dict[str, list[tuple[float, float]]]:
        return {v: _merge(r for t in ts for r in t.ranges) for v, ts in sorted(self.tracks.items())}

    @property
    def gt_seconds(self) -> float:
        return sum(e - s for rs in self.gt.values() for s, e in rs)

    @property
    def primary(self) -> str:
        """Video with the most ground-truth time (ties: lowest id)."""
        secs = {v: sum(e - s for s, e in rs) for v, rs in self.gt.items()}
        return min(secs, key=lambda v: (-secs[v], v))


@dataclass
class BuildReport:
    tracks: int = 0
    matched_by_id: int = 0
    matched_remapped: int = 0
    unmatched: int = 0
    min_iou: float = 1.0
    no_visible_frames: int = 0
    captions: Counter[str] = field(default_factory=Counter)
    dropped: Counter[str] = field(default_factory=Counter)
    val_videos: list[str] = field(default_factory=list)
    test_videos: list[str] = field(default_factory=list)
    split_stats: dict[str, dict[str, float]] = field(default_factory=dict)


def candidates(tracks: Sequence[Track], max_tracks: int, report: BuildReport) -> list[Candidate]:
    groups: dict[tuple[str, str], dict[str, list[Track]]] = defaultdict(lambda: defaultdict(list))
    texts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for t in tracks:
        for kind, caption in (("appearance", t.appearance), ("action", t.action)):
            if not caption or caption.strip().lower() == "none":
                continue
            if kind == "action" and not is_specific_action(caption):
                report.dropped["action caption too generic"] += 1
                continue
            gkey = (kind, normalize(caption))
            groups[gkey][t.video_id].append(t)
            texts[gkey][caption.strip()] += 1
    out = []
    for (kind, key), by_video in sorted(groups.items()):
        report.captions[kind] += 1
        if any(len(ts) > max_tracks for ts in by_video.values()):
            report.dropped[f"{kind}: matches > {max_tracks} tracks in a video"] += 1
            continue
        text = texts[(kind, key)].most_common(1)[0][0]
        out.append(Candidate(kind, key, text, {v: list(ts) for v, ts in by_video.items()}))
    return out


def split_stats(
    chosen: Sequence[tuple[Candidate, str]], camera: Mapping[str, str]
) -> dict[str, dict[str, float]]:
    """Per split: number of queries, share of action captions, share of queries whose (primary)
    video has a moving camera."""
    out = {}
    for split in ("val", "test"):
        qs = [c for c, s in chosen if s == split]
        n = max(1, len(qs))
        out[split] = {
            "queries": float(len(qs)),
            "action_share": sum(c.kind == "action" for c in qs) / n,
            "moving_share": sum(camera.get(c.primary) == "moving" for c in qs) / n,
        }
    return out


def split_by_video(
    cands: Sequence[Candidate],
    videos: Sequence[str],
    n_val: int,
    per_video_cap: int,
    seed: int,
    report: BuildReport,
    camera: Mapping[str, str] | None = None,
) -> list[tuple[Candidate, str]]:
    """Pick the ``n_val`` val videos so val matches test as closely as possible.

    For every way of choosing ``n_val`` val videos, build the query set (drop queries whose
    videos straddle the split, cap each video at ``per_video_cap`` with seed ``seed``) and score
    |action share(val) - action share(test)| + |moving share(val) - moving share(test)|.
    The lowest score wins; ties go to the val query count closest to n_val/len(videos) of the
    total, then to the first combination in ``videos`` order.
    """
    camera = camera or {}

    def assign(val: set[str]) -> tuple[list[tuple[Candidate, str]], Counter[str]]:
        dropped: Counter[str] = Counter()
        per_video: dict[str, list[Candidate]] = defaultdict(list)
        for c in cands:
            splits = {"val" if v in val else "test" for v in c.tracks}
            if len(splits) > 1:
                dropped["ground truth in both val and test videos"] += 1
                continue
            per_video[c.primary].append(c)
        chosen: list[tuple[Candidate, str]] = []
        for i, v in enumerate(videos):
            pool = sorted(per_video.get(v, []), key=lambda c: (c.kind, c.key))
            if len(pool) > per_video_cap:
                dropped[f"over the cap of {per_video_cap} per video"] += len(pool) - per_video_cap
                rng = np.random.default_rng([seed, i])
                pool = [pool[j] for j in sorted(rng.choice(len(pool), per_video_cap, False))]
            chosen += [(c, "val" if v in val else "test") for c in pool]
        return chosen, dropped

    best: tuple[tuple[float, float], tuple[str, ...]] | None = None
    for combo in itertools.combinations(videos, n_val):
        chosen, _ = assign(set(combo))
        st = split_stats(chosen, camera)
        mismatch = abs(st["val"]["action_share"] - st["test"]["action_share"]) + abs(
            st["val"]["moving_share"] - st["test"]["moving_share"]
        )
        gap = abs(st["val"]["queries"] - len(chosen) * n_val / len(videos))
        key = (round(mismatch, 9), gap)
        if best is None or key < best[0]:
            best = (key, combo)
    assert best is not None
    report.val_videos = list(best[1])
    report.test_videos = [v for v in videos if v not in best[1]]
    chosen, dropped = assign(set(best[1]))
    report.dropped.update(dropped)
    report.split_stats = split_stats(chosen, camera)
    return chosen


def build_queries(
    groot_json: Path,
    mot_train_dir: Path,
    *,
    sequences: Sequence[str] = TRAIN_SEQUENCES,
    max_tracks: int = 3,
    min_words: int = 5,
    per_video_cap: int = 25,
    n_val_videos: int = 3,
    seed: int = 0,
    camera: Mapping[str, str] | None = None,
    min_iou: float = 0.9,
    min_visibility: float = 0.25,
    merge_gap_s: float = 1.0,
    min_gt_s: float = 1.0,
) -> tuple[list[dict[str, Any]], BuildReport]:
    report = BuildReport()
    tracks = load_groot(groot_json, sequences)
    report.tracks = len(tracks)
    by_video: dict[str, list[Track]] = defaultdict(list)
    for t in tracks:
        by_video[t.video_id].append(t)
    kept: list[Track] = []
    for vid, vtracks in sorted(by_video.items()):
        seq_dir = mot_train_dir / f"{vid}-FRCNN"
        gt = read_gt(seq_dir / "gt" / "gt.txt")
        fps = read_fps(seq_dir / "seqinfo.ini")
        for t in vtracks:
            t.mot_id, t.min_iou = match_track(t, gt, min_iou)
            if t.mot_id is None:
                report.unmatched += 1
                continue
            if t.mot_id == t.track_id:
                report.matched_by_id += 1
            else:
                report.matched_remapped += 1
            report.min_iou = min(report.min_iou, t.min_iou)
            t.ranges = visible_ranges(gt, t.mot_id, fps, min_visibility, merge_gap_s)
            if not t.ranges:
                report.no_visible_frames += 1
                continue
            kept.append(t)
    cands = candidates(kept, max_tracks, report)
    few_words = [c for c in cands if len(c.text.split()) < min_words]
    report.dropped[f"caption of {min_words - 1} words or fewer"] += len(few_words)
    cands = [c for c in cands if len(c.text.split()) >= min_words]
    short = [c for c in cands if c.gt_seconds < min_gt_s]
    report.dropped[f"ground truth shorter than {min_gt_s:g} s"] += len(short)
    cands = [c for c in cands if c.gt_seconds >= min_gt_s]
    videos = [f"MOT17-{s}" for s in sequences]
    chosen = split_by_video(cands, videos, n_val_videos, per_video_cap, seed, report, camera)

    queries = []
    counters: Counter[str] = Counter()
    for c, split in sorted(chosen, key=lambda cs: (cs[0].primary, cs[0].kind, cs[0].key)):
        counters[c.primary] += 1
        record: dict[str, Any] = {
            "id": f"groot-{c.primary}-{counters[c.primary]:03d}",
            "query": c.text,
        }
        gt_ranges = c.gt
        ids = {
            v: sorted(t.mot_id for t in ts if t.mot_id is not None) for v, ts in c.tracks.items()
        }
        if len(gt_ranges) == 1:
            ((vid, ranges),) = gt_ranges.items()
            record |= {"video_id": vid, "gt": [list(r) for r in ranges], "track_ids": ids[vid]}
        else:
            record |= {
                "gt": {v: [list(r) for r in rs] for v, rs in gt_ranges.items()},
                "track_ids": dict(sorted(ids.items())),
            }
        record |= {"split": split, "source": "groot", "kind": c.kind}
        if camera:
            record["camera"] = camera.get(c.primary, "unknown")
        queries.append(record)
    return queries, report


def summary_markdown(queries: Sequence[Mapping[str, Any]], report: BuildReport) -> str:
    def videos_of(q: Mapping[str, Any]) -> list[str]:
        return [q["video_id"]] if "video_id" in q else sorted(q["gt"])

    lines = [
        "# GroOT queries on MOT17 train",
        "",
        f"Tracks: {report.tracks}; matched to gt.txt by id: {report.matched_by_id}, "
        f"by IoU remap: {report.matched_remapped}, unmatched: {report.unmatched} "
        f"(lowest per-track minimum box IoU {report.min_iou:.3f}). "
        f"Tracks never visible (> 0.25): {report.no_visible_frames}.",
        "",
        f"Distinct captions: {dict(report.captions)}. Dropped: {dict(report.dropped)}.",
        "",
        f"Val videos: {', '.join(report.val_videos)}; "
        f"test videos: {', '.join(report.test_videos)}. Rule: of all ways to pick the val videos, "
        "the one minimizing |action share(val) - action share(test)| + |moving-camera share(val) "
        "- moving-camera share(test)| over the queries (ties: val size closest to 3/7, then first "
        "in order), decided from the query records before any eval run.",
        "",
        "| video | camera | split | appearance | action | total |",
        "|---|---|---|---|---|---|",
    ]
    rows: dict[str, Counter[str]] = defaultdict(Counter)
    split_of: dict[str, str] = {}
    camera_of: dict[str, str] = {}
    for q in queries:
        primary = q["id"].split("-", 1)[1].rsplit("-", 1)[0]
        rows[primary][q["kind"]] += 1
        split_of[primary] = q["split"]
        camera_of[primary] = q.get("camera", "–")
    for vid in sorted(rows, key=lambda v: (split_of[v] != "val", v)):
        c = rows[vid]
        lines.append(
            f"| {vid} | {camera_of[vid]} | {split_of[vid]} | {c['appearance']} | {c['action']} "
            f"| {sum(c.values())} |"
        )
    if report.split_stats:
        lines += [
            "",
            "| split | queries | action share | moving-camera share |",
            "|---|---|---|---|",
        ]
        for split, st in report.split_stats.items():
            lines.append(
                f"| {split} | {st['queries']:.0f} | {st['action_share']:.3f} | "
                f"{st['moving_share']:.3f} |"
            )
    totals = Counter(q["split"] for q in queries)
    multi = sum(len(videos_of(q)) > 1 for q in queries)
    lines += [
        "",
        f"Total: {len(queries)} queries (val {totals['val']}, test {totals['test']}); "
        f"{multi} with ground truth in more than one video.",
    ]
    return "\n".join(lines) + "\n"
