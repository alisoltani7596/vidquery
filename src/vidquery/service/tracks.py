"""Follow the matched person through a segment, so the player draws one steady box.

Search hits are the person crops that matched the text, sampled at 2 fps, and the crops near a
moment are often several different people. Drawing every hit near the playhead makes the box
jump between people and blink on and off. Instead, the segment's best crop is the seed, and its
person is followed through the segment's sampled frames. At each frame, the candidates are the
detections that moved a plausible distance, kept a plausible size and look like the person (SigLIP
crop cosine to the seed or to the last match). The nearest one wins, with appearance as the
tie-breaker when people cross: cost = shift + appearance_weight * (1 - cosine). Shifts are in box
heights, with x scaled by the frame's aspect ratio so both axes are in the same unit. The
coordinates are then smoothed over neighbouring samples; the player interpolates between them.
The defaults come from scripts/tune_search.py (MOT17 ground-truth identities, val queries).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from vidquery.service.vectorstore import Row

Box = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class TrackPoint:
    t: float
    frame_index: int
    box: Box
    row: int  # index into Detections' arrays (for the crop's text score)


@dataclass(frozen=True, slots=True)
class TrackParams:
    """Defaults from scripts/tune_search.py (results/search-tuning.md): on val segments whose best
    crop is the queried person, 98% of the boxes stay on that person (MOT17 ground truth) and
    the box is shown in 60% of the frames where the person was detected. Looser settings show it
    more often but drift onto neighbours; not bridging a missed detection matters most."""

    min_sim: float = 0.85  # crop cosine to the seed or the last match, to be a candidate at all
    max_move: float = 0.3  # centre shift per sample period, in box heights
    max_scale: float = 1.25  # box height may grow or shrink by this factor per sample period
    max_gap_s: float = 0.5  # stop at the first sampled frame without a match
    appearance_weight: float = 4.0  # cost = shift + appearance_weight * (1 - cosine)


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Detections:
    """Every person crop in the library (box, time, embedding), grouped by video and frame.

    ``aspect`` maps video ids to width / height. Boxes are fractions of the frame, so without it
    a horizontal move of 0.1 counts the same as a vertical one, which on 16:9 video is 1.8x
    shorter in pixels."""

    def __init__(
        self, rows: Sequence[Row], vectors: np.ndarray, aspect: Mapping[str, float] | None = None
    ) -> None:
        keep = [i for i, r in enumerate(rows) if r.kind == "crop" and r.box is not None]
        self.rows = [rows[i] for i in keep]
        vec = np.asarray(vectors, dtype=np.float32)[keep]
        norms = np.linalg.norm(vec, axis=1, keepdims=True)
        self.vectors = vec / np.maximum(norms, 1e-12)
        self.boxes = np.asarray([r.box for r in self.rows], dtype=np.float64).reshape(-1, 4)
        ar = np.asarray([(aspect or {}).get(r.video_id, 1.0) for r in self.rows])
        self._geo = self.boxes * np.stack([ar, np.ones_like(ar), ar, np.ones_like(ar)], axis=1)
        by_frame: dict[str, dict[float, list[int]]] = defaultdict(lambda: defaultdict(list))
        for i, r in enumerate(self.rows):
            by_frame[r.video_id][round(r.t, 3)].append(i)
        self._frames = {v: {t: np.asarray(ix) for t, ix in f.items()} for v, f in by_frame.items()}
        self._by_id = {r.id: i for i, r in enumerate(self.rows)}
        self._times = {v: np.asarray(sorted(f)) for v, f in self._frames.items()}

    def __len__(self) -> int:
        return len(self.rows)

    def at(self, video_id: str, t: float) -> np.ndarray:
        """Indices of the detections in the sampled frame at ``t``."""
        return self._frames.get(video_id, {}).get(round(t, 3), np.zeros(0, dtype=np.int64))

    def times(self, video_id: str, t0: float, t1: float) -> np.ndarray:
        ts = self._times.get(video_id, np.zeros(0))
        return ts[(ts >= t0 - 1e-6) & (ts <= t1 + 1e-6)]

    def by_id(self, row_id: int) -> int | None:
        """The detection of a library row (a search hit's id)."""
        return self._by_id.get(row_id)

    def box(self, i: int) -> Box:
        x1, y1, x2, y2 = (float(v) for v in self.boxes[i])
        return (x1, y1, x2, y2)

    def find(self, video_id: str, t: float, box: Sequence[float]) -> int | None:
        """The detection at ``t`` that best overlaps ``box`` (the hit's own crop)."""
        ix = self.at(video_id, t)
        if not len(ix):
            return None
        b = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        ious = [iou(b, self.box(int(i))) for i in ix]
        best = int(np.argmax(ious))
        return int(ix[best]) if ious[best] > 0.5 else None

    def track(
        self,
        video_id: str,
        seed: int,
        t0: float,
        t1: float,
        params: TrackParams | None = None,
        sample_period_s: float = 0.5,
    ) -> list[TrackPoint]:
        """The seed detection's person in every sampled frame of [t0, t1] where it is found,
        in time order, with smoothed boxes."""
        p = params or TrackParams()
        seed_t = self.rows[seed].t
        times = self.times(video_id, t0, t1)
        found = {seed: seed_t}
        for direction in (1, -1):
            steps = (
                times[times > seed_t + 1e-6]
                if direction > 0
                else times[times < seed_t - 1e-6][::-1]
            )
            prev, prev_t = seed, seed_t
            for t in steps:
                if abs(t - prev_t) > p.max_gap_s + 1e-6:
                    break
                nxt = self._step(
                    video_id, float(t), seed, prev, abs(t - prev_t) / sample_period_s, p
                )
                if nxt is not None:
                    prev, prev_t = nxt, float(t)
                    found[nxt] = float(t)
        order = sorted(found, key=lambda i: found[i])
        boxes = smooth(
            [self.box(i) for i in order], [found[i] for i in order], 1.5 * sample_period_s
        )
        return [
            TrackPoint(t=found[i], frame_index=self.rows[i].frame_index, box=b, row=i)
            for i, b in zip(order, boxes, strict=True)
        ]

    def _step(
        self, video_id: str, t: float, seed: int, prev: int, periods: float, p: TrackParams
    ) -> int | None:
        cands = self.at(video_id, t)
        if not len(cands):
            return None
        pb = self._geo[prev]
        ph = max(pb[3] - pb[1], 1e-6)
        cb = self._geo[cands]
        ch = np.maximum(cb[:, 3] - cb[:, 1], 1e-6)
        dx = (cb[:, 0] + cb[:, 2] - pb[0] - pb[2]) / 2
        dy = (cb[:, 1] + cb[:, 3] - pb[1] - pb[3]) / 2
        shift = np.hypot(dx, dy) / ph
        scale = np.maximum(ch / ph, ph / ch)
        sims = np.maximum(
            self.vectors[cands] @ self.vectors[seed], self.vectors[cands] @ self.vectors[prev]
        )
        n = max(periods, 1.0)
        ok = (shift <= p.max_move * n) & (scale <= p.max_scale**n) & (sims >= p.min_sim)
        if not ok.any():
            return None
        cost = np.where(ok, shift + p.appearance_weight * (1.0 - sims), np.inf)
        return int(cands[int(np.argmin(cost))])


def smooth(boxes: Sequence[Box], times: Sequence[float], max_dt: float) -> list[Box]:
    """[1, 2, 1] / 4 smoothing of each coordinate over neighbours no more than ``max_dt`` apart
    (detector boxes wobble from frame to frame; the person moves smoothly)."""
    out: list[Box] = []
    n = len(boxes)
    for i in range(n):
        acc = np.asarray(boxes[i], dtype=np.float64) * 2.0
        w = 2.0
        for j in (i - 1, i + 1):
            if 0 <= j < n and abs(times[j] - times[i]) <= max_dt:
                acc += np.asarray(boxes[j], dtype=np.float64)
                w += 1.0
        b = acc / w
        out.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
    return out
