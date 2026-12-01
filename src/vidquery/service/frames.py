"""Decode single frames from the library's 480p mp4s (for the agent's crop verification).

Videos are fetched once (from the library, local or gs://) into the cache directory; frames are
read by timestamp, which is robust to the transcode's frame numbering.
"""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from vidquery.service import storage
from vidquery.service.catalog import Catalog


class FrameSource:
    def __init__(self, catalog: Catalog, cache_dir: str) -> None:
        self.catalog = catalog
        self.cache = Path(cache_dir) / "videos"
        self._lock = threading.Lock()

    def _local(self, video_id: str) -> Path:
        uri = self.catalog.video_bytes_uri(video_id)
        if not storage.is_gcs(uri):
            return Path(uri)
        path = self.cache / f"{video_id}.mp4"
        with self._lock:
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".part")
                tmp.write_bytes(storage.read_bytes(uri))
                tmp.replace(path)
        return path

    def frame_at(self, video_id: str, t: float) -> np.ndarray:
        if video_id not in self.catalog.videos:
            raise KeyError(f"Unknown video {video_id!r}")
        cap = cv2.VideoCapture(str(self._local(video_id)))
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise ValueError(f"No frame at t={t:.2f}s in {video_id}")
            return frame
        finally:
            cap.release()


def crop_fraction(
    frame: np.ndarray, box: tuple[float, float, float, float] | list[float], margin: float = 0.15
) -> np.ndarray:
    """Crop ``box`` (x1, y1, x2, y2 as fractions of the frame) with a relative margin."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError("box must be fractions with x1 < x2 and y1 < y2")
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    left, top = int(max(0.0, x1 - mx) * w), int(max(0.0, y1 - my) * h)
    right, bottom = int(min(1.0, x2 + mx) * w), int(min(1.0, y2 + my) * h)
    return frame[top : max(bottom, top + 1), left : max(right, left + 1)]
