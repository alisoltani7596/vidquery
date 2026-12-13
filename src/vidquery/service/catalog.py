"""What the service knows about the library besides vectors: videos (licence and attribution),
per-frame captions, precomputed geolocation results, and where the media lives."""

from __future__ import annotations

import io
import json
import logging
import re
import tarfile
import threading
from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Any

from vidquery.service import storage

log = logging.getLogger(__name__)


def display_title(title: str) -> str:
    """Commons titles are file names: drop the "File:" prefix and the extension. (The credit
    line keeps the full file name, as the licence asks.)"""
    return re.sub(r"\.(ogv|webm|mp4|mov|mkv)$", "", title.removeprefix("File:"), flags=re.I)


@dataclass
class VideoInfo:
    video_id: str
    title: str
    source: str
    page: str
    license: str
    license_url: str
    credit: str
    changes: str = ""
    location: str | None = None
    duration_s: float = 0.0
    sample_fps: float = 2.0
    source_size: tuple[int, int] | None = None
    files: dict[str, str] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "title": self.title,
            "source": self.source,
            "page": self.page,
            "license": self.license,
            "license_url": self.license_url,
            "credit": self.credit,
            "changes": self.changes,
            "duration_s": self.duration_s,
        }


class Catalog:
    def __init__(self, library_uri: str, media_base_url: str | None = None) -> None:
        self.library_uri = library_uri.rstrip("/")
        self.media_base_url = media_base_url.rstrip("/") if media_base_url else None
        manifest = json.loads(storage.read_text(storage.join(self.library_uri, "manifest.json")))
        self.manifest_summary = manifest.get("summary", {})
        self.licensing = manifest.get("licensing")
        self.videos: dict[str, VideoInfo] = {}
        for v in manifest["videos"]:
            size = v.get("source_size")
            self.videos[v["video_id"]] = VideoInfo(
                video_id=v["video_id"],
                title=display_title(v.get("title") or v["video_id"]),
                source=v.get("source", ""),
                page=v.get("page", ""),
                license=v.get("license", ""),
                license_url=v.get("license_url", ""),
                credit=v.get("credit", ""),
                changes=v.get("changes", ""),
                location=v.get("location"),
                duration_s=float(v.get("duration_s") or 0.0),
                sample_fps=float(v.get("sample_fps") or 2.0),
                source_size=(int(size[0]), int(size[1])) if size else None,
                files=dict(v.get("files") or {}),
            )
        self.captions: dict[tuple[str, int], str] = {}
        self._frames: dict[str, list[tuple[float, int]]] = {}
        text = storage.read_text(storage.join(self.library_uri, "captions.jsonl"))
        for line in text.splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (str(r["video_id"]), int(r["frame_index"]))
            if r.get("caption"):
                self.captions[key] = str(r["caption"])
            self._frames.setdefault(key[0], []).append((float(r["t"]), key[1]))
        for frames in self._frames.values():
            frames.sort()
        self.geo: dict[str, dict[str, Any]] = {}
        for vid, info in self.videos.items():
            rel = info.files.get("geo", f"videos/{vid}/geo.json")
            try:
                self.geo[vid] = json.loads(storage.read_text(storage.join(self.library_uri, rel)))
            except Exception as exc:  # a video without a geo result still searches fine
                log.warning("no geo result for %s: %s", vid, exc)
        self._thumbs: dict[str, dict[str, bytes]] = {}
        self._thumb_lock = threading.Lock()

    # ------------------------------------------------------------------ frames
    def frames(self, video_id: str) -> list[tuple[float, int]]:
        """(t, frame_index) of every sampled frame, in time order."""
        return self._frames.get(video_id, [])

    def frames_between(self, video_id: str, t0: float, t1: float) -> list[tuple[float, int]]:
        frames = self.frames(video_id)
        lo = bisect_left(frames, (t0, -1))
        return [f for f in frames[lo:] if f[0] <= t1]

    def nearest_frame(self, video_id: str, t: float) -> tuple[float, int] | None:
        frames = self.frames(video_id)
        if not frames:
            return None
        i = bisect_left(frames, (t, -1))
        cands = frames[max(0, i - 1) : i + 1]
        return min(cands, key=lambda f: abs(f[0] - t))

    def caption(self, video_id: str, frame_index: int) -> str | None:
        return self.captions.get((video_id, frame_index))

    # ------------------------------------------------------------------- media
    def video_url(self, video_id: str) -> str:
        if self.media_base_url:
            return f"{self.media_base_url}/videos/{video_id}.mp4"
        return f"/media/videos/{video_id}.mp4"

    def thumb_url(self, video_id: str, frame_index: int) -> str:
        if self.media_base_url:
            return f"{self.media_base_url}/thumbs/{video_id}/{frame_index:06d}.jpg"
        return f"/media/thumbs/{video_id}/{frame_index:06d}.jpg"

    def clip_url(self, video_id: str, start: float, end: float) -> str:
        # Media Fragments: the browser plays only [start, end] of the mp4.
        return f"{self.video_url(video_id)}#t={start:.2f},{end:.2f}"

    def video_bytes_uri(self, video_id: str) -> str:
        rel = self.videos[video_id].files.get("video", f"videos/{video_id}/video.mp4")
        return storage.join(self.library_uri, rel)

    def thumb_bytes(self, video_id: str, frame_index: int) -> bytes | None:
        """A thumbnail from the bundle's thumbs.tar (local serving only; production uses the
        public media bucket)."""
        with self._thumb_lock:
            if video_id not in self._thumbs:
                rel = self.videos[video_id].files.get("thumbnails", f"videos/{video_id}/thumbs.tar")
                data = storage.read_bytes(storage.join(self.library_uri, rel))
                members: dict[str, bytes] = {}
                with tarfile.open(fileobj=io.BytesIO(data)) as tar:
                    for m in tar.getmembers():
                        f = tar.extractfile(m) if m.isfile() else None
                        if f is not None:
                            members[m.name] = f.read()
                self._thumbs[video_id] = members
            return self._thumbs[video_id].get(f"{frame_index:06d}.jpg")

    def attribution(self) -> list[dict[str, str]]:
        return [
            {
                "video_id": v.video_id,
                "title": v.title,
                "credit": v.credit,
                "license": v.license,
                "license_url": v.license_url,
                "page": v.page,
                "changes": v.changes,
            }
            for v in self.videos.values()
        ]
