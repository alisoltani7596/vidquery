"""Read bundle files from a local directory or a ``gs://`` prefix with one API."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def is_gcs(uri: str) -> bool:
    return uri.startswith("gs://")


def split_gcs(uri: str) -> tuple[str, str]:
    bucket, _, prefix = uri.removeprefix("gs://").partition("/")
    return bucket, prefix.strip("/")


def join(uri: str, *parts: str) -> str:
    out = uri.rstrip("/")
    for p in parts:
        out += "/" + p.strip("/")
    return out


_CLIENT: Any = None


def _client() -> Any:
    global _CLIENT
    if _CLIENT is None:
        from google.cloud import storage  # type: ignore[attr-defined]

        _CLIENT = storage.Client()
    return _CLIENT


def read_bytes(uri: str) -> bytes:
    if is_gcs(uri):
        bucket, name = split_gcs(uri)
        data: bytes = _client().bucket(bucket).blob(name).download_as_bytes()
        return data
    return Path(uri).read_bytes()


def read_text(uri: str) -> str:
    return read_bytes(uri).decode("utf-8")


def exists(uri: str) -> bool:
    if is_gcs(uri):
        bucket, name = split_gcs(uri)
        return bool(_client().bucket(bucket).blob(name).exists())
    return Path(uri).exists()


def local_dir(uri: str, cache_dir: str | Path) -> tuple[Path, dict[str, float]]:
    """A local directory with the files under ``uri`` (downloaded once for gs://).

    Returns the path and timings: {"download_s", "bytes"} (zero for a local path).
    """
    if not is_gcs(uri):
        return Path(uri), {"download_s": 0.0, "bytes": 0.0}
    bucket_name, prefix = split_gcs(uri)
    dest = Path(cache_dir) / bucket_name / prefix
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    total = 0
    for blob in _client().list_blobs(bucket_name, prefix=prefix + "/"):
        rel = blob.name[len(prefix) + 1 :]
        if not rel or rel.endswith("/"):
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.stat().st_size == blob.size:
            continue
        blob.download_to_filename(str(target))
        total += int(blob.size or 0)
    elapsed = time.perf_counter() - t0
    log.info("downloaded %s (%.1f MB) in %.1f s", uri, total / 1e6, elapsed)
    return dest, {"download_s": round(elapsed, 2), "bytes": float(total)}
