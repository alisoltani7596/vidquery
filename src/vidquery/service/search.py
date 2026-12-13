"""Text query -> time segments with boxes, thumbnails and clip URLs.

Same steps and settings as the retrieval eval (``VidQuery.query`` with results/eval-params.yaml):
exact top-``top_k`` over frames and crops, drop hits more than ``score_margin`` below the best,
merge hits closer than ``merge_gap_s`` into segments padded by half a sampling period. On top of
that, the service drops hits under ``min_score``, so a description of someone who is not there
returns nothing instead of the nearest crops, and each segment's ``boxes`` follow the person of
its best crop (``tracks.py``) instead of listing every hit.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel, Field

from vidquery.segments import filter_hits, merge_hits
from vidquery.service.catalog import Catalog
from vidquery.service.settings import ServiceSettings
from vidquery.service.tracks import Detections, TrackParams
from vidquery.service.vectorstore import Row, VectorStore
from vidquery.types import Hit


class TextEncoderLike(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class BoxOut(BaseModel):
    t: float
    frame_index: int
    box: list[float] = Field(description="x1, y1, x2, y2 as fractions of the frame size")
    score: float = Field(description="Cosine between the query and this crop")


class SegmentOut(BaseModel):
    video_id: str
    title: str
    start: float
    end: float
    score: float
    num_hits: int
    best_t: float
    best_frame_index: int
    best_kind: str
    best_box: list[float] | None
    caption: str | None = Field(None, description="Machine-written caption of the best frame")
    thumbnail_url: str
    clip_url: str
    video_url: str
    license: str
    boxes: list[BoxOut] = Field(
        default_factory=list,
        description="The best crop's person in each sampled frame of the segment where it was "
        "found, smoothed; interpolate between them for playback",
    )


class SearchResult(BaseModel):
    query: str
    segments: list[SegmentOut]
    timings_ms: dict[str, float]
    store: str
    min_score: float | None = Field(None, description="The cosine floor that was applied")
    best_score: float | None = Field(
        None, description="Best cosine before the floor (shows how close an empty search came)"
    )


def to_hit(row: Row, score: float) -> Hit:
    return Hit(
        id=row.id,
        video_id=row.video_id,
        frame_idx=row.frame_index,
        timestamp=row.t,
        kind="crop" if row.kind == "crop" else "frame",
        score=score,
        box=list(row.box) if row.box is not None else None,
        det_score=row.det_score,
    )


class SearchEngine:
    def __init__(
        self,
        settings: ServiceSettings,
        encoder: TextEncoderLike,
        store: VectorStore,
        catalog: Catalog,
    ) -> None:
        self.settings = settings
        self.encoder = encoder
        self.store = store
        self.catalog = catalog
        aspect = {
            v: info.source_size[0] / info.source_size[1]
            for v, info in catalog.videos.items()
            if info.source_size
        }
        self.detections = Detections(*store.crops(), aspect=aspect)
        self.track_params = TrackParams()
        # Text embeddings per instance: the example queries and repeated searches skip the
        # encoder (~0.6 s on Cloud Run's 2 vCPU).
        self._cached = functools.lru_cache(maxsize=settings.query_cache_size)(self._encode_one)

    def _encode_one(self, text: str) -> np.ndarray:
        emb = self.encoder.encode([text])[0]
        emb.setflags(write=False)  # shared by every hit of the cache
        return emb

    def encode(self, text: str) -> np.ndarray:
        return self._cached(text)

    def search(
        self,
        text: str,
        max_segments: int | None = None,
        video_ids: Sequence[str] | None = None,
        tracer: Any = None,
    ) -> SearchResult:
        s = self.settings
        timings: dict[str, float] = {}
        if video_ids is not None:
            unknown = [v for v in video_ids if v not in self.catalog.videos]
            if unknown:
                raise KeyError(f"Unknown video(s): {unknown}")

        def span(name: str) -> Any:
            if tracer is None:
                from contextlib import nullcontext

                return nullcontext()
            return tracer.start_as_current_span(name)

        t0 = time.perf_counter()
        with span("search.encode_text"):
            qvec = self.encode(text)
        timings["encode_text"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        with span("search.vector_search"):
            found = self.store.search(qvec, s.top_k, video_ids)
        all_hits = [to_hit(r, sc) for r, sc in found]
        hits = filter_hits(all_hits, s.score_margin, s.min_score)
        timings["vector_search"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        pad = {v: 0.5 / info.sample_fps for v, info in self.catalog.videos.items()}
        segments = merge_hits(hits, s.merge_gap_s, pad)[: max_segments or s.max_segments]
        timings["merge"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        with span("search.track"):
            out = [self._segment_out(seg, qvec) for seg in segments]
        timings["track"] = (time.perf_counter() - t0) * 1000
        return SearchResult(
            query=text,
            segments=out,
            timings_ms={k: round(v, 2) for k, v in timings.items()},
            store=self.store.name,
            min_score=s.min_score,
            best_score=round(max(h.score for h in all_hits), 4) if all_hits else None,
        )

    def track(self, seg: Any, qvec: np.ndarray) -> list[BoxOut]:
        """The person of the segment's best crop, followed through the segment."""
        crops = [h for h in seg.hits if h.box is not None]
        if not crops:
            return []
        det = self.detections
        seed = det.by_id(max(crops, key=lambda h: h.score).id)
        if seed is None:
            return []
        info = self.catalog.videos.get(seg.video_id)
        period = 1.0 / info.sample_fps if info else 0.5
        points = det.track(seg.video_id, seed, seg.start, seg.end, self.track_params, period)
        q = np.asarray(qvec, dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        return [
            BoxOut(
                t=round(p.t, 3),
                frame_index=p.frame_index,
                box=[round(v, 4) for v in p.box],
                score=round(float(det.vectors[p.row] @ q), 4),
            )
            for p in points
        ]

    def _segment_out(self, seg: Any, qvec: np.ndarray) -> SegmentOut:
        cat = self.catalog
        best = seg.best_hit
        info = cat.videos.get(seg.video_id)
        return SegmentOut(
            video_id=seg.video_id,
            title=info.title if info else seg.video_id,
            start=round(seg.start, 2),
            end=round(seg.end, 2),
            score=round(seg.score, 4),
            num_hits=seg.num_hits,
            best_t=round(best.timestamp, 2),
            best_frame_index=best.frame_idx,
            best_kind=best.kind,
            best_box=list(best.box) if best.box is not None else None,
            caption=cat.caption(seg.video_id, best.frame_idx),
            thumbnail_url=cat.thumb_url(seg.video_id, best.frame_idx),
            clip_url=cat.clip_url(seg.video_id, seg.start, seg.end),
            video_url=cat.video_url(seg.video_id),
            license=info.license if info else "",
            boxes=self.track(seg, qvec),
        )
