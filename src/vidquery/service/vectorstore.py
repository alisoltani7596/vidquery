"""Vector stores behind one interface: FAISS / NumPy in memory (local dev, tests) and LanceDB
(a Lance table on GCS in production).

All stores rank by inner product over L2-normalised vectors (= cosine), frames and person crops
together, exactly as the retrieval eval does.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from vidquery.service import storage

log = logging.getLogger(__name__)

COLUMNS = ("id", "video_id", "t", "frame_index", "kind", "box", "det_score")
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


@dataclass(frozen=True, slots=True)
class Row:
    """One library row: a sampled frame or a person crop. ``box`` is x1, y1, x2, y2 as
    fractions of the frame width/height (None for whole frames)."""

    id: int
    video_id: str
    t: float
    frame_index: int
    kind: str
    box: tuple[float, float, float, float] | None
    det_score: float | None


class VectorStore(Protocol):
    name: str

    def search(
        self, query: np.ndarray, k: int, video_ids: Sequence[str] | None = None
    ) -> list[tuple[Row, float]]:
        """Top-``k`` rows by inner product with the unit ``query`` vector, best first."""
        ...

    def __len__(self) -> int: ...

    def crops(self) -> tuple[list[Row], np.ndarray]:
        """Every person-crop row with its vector (for following a person through a segment)."""
        ...


def _row(rec: dict[str, Any]) -> Row:
    box = rec.get("box")
    det = rec.get("det_score")
    return Row(
        id=int(rec["id"]),
        video_id=str(rec["video_id"]),
        t=float(rec["t"]),
        frame_index=int(rec["frame_index"]),
        kind=str(rec["kind"]),
        box=None if box is None else (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
        det_score=None if det is None else float(det),
    )


def read_parquet(path: str | Path) -> tuple[list[Row], np.ndarray]:
    """Rows and their (N, dim) float32 vectors from the bundle's embeddings.parquet."""
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    meta = table.select(list(COLUMNS)).to_pylist()
    vec = table.column("vector").combine_chunks()
    dim = vec.type.list_size
    flat = np.asarray(vec.flatten().to_numpy(zero_copy_only=False), dtype=np.float32)
    return [_row(r) for r in meta], flat.reshape(-1, dim)


def check_video_ids(video_ids: Sequence[str]) -> list[str]:
    bad = [v for v in video_ids if not _SAFE_ID.match(v)]
    if bad:
        raise ValueError(f"Invalid video id(s): {bad}")
    return list(video_ids)


class InMemoryStore:
    """Exact search in memory: FAISS ``IndexFlatIP`` when faiss is installed, else NumPy."""

    def __init__(self, rows: Sequence[Row], vectors: np.ndarray) -> None:
        if len(rows) != len(vectors):
            raise ValueError("rows and vectors differ in length")
        self.rows = list(rows)
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self._video = np.asarray([r.video_id for r in self.rows])
        try:
            import faiss

            self._index: Any = faiss.IndexFlatIP(self.vectors.shape[1])
            self._index.add(self.vectors)
            self.name = "faiss"
        except ImportError:  # pragma: no cover - faiss is a base dependency
            self._index = None
            self.name = "numpy"

    @classmethod
    def from_parquet(cls, path: str | Path) -> InMemoryStore:
        return cls(*read_parquet(path))

    def __len__(self) -> int:
        return len(self.rows)

    def crops(self) -> tuple[list[Row], np.ndarray]:
        idx = [i for i, r in enumerate(self.rows) if r.kind == "crop"]
        return [self.rows[i] for i in idx], self.vectors[idx]

    def search(
        self, query: np.ndarray, k: int, video_ids: Sequence[str] | None = None
    ) -> list[tuple[Row, float]]:
        q = np.ascontiguousarray(query, dtype=np.float32).reshape(1, -1)
        if video_ids is not None:
            # Small library: score the allowed rows exactly instead of over-fetching.
            idx = np.flatnonzero(np.isin(self._video, list(video_ids)))
            scores = self.vectors[idx] @ q[0]
            order = np.argsort(-scores, kind="stable")[:k]
            return [(self.rows[int(idx[i])], float(scores[i])) for i in order]
        if self._index is not None:
            scores_k, ids_k = self._index.search(q, min(k, len(self.rows)))
            return [
                (self.rows[int(i)], float(s))
                for s, i in zip(scores_k[0], ids_k[0], strict=True)
                if i >= 0
            ]
        scores = self.vectors @ q[0]
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.rows[int(i)], float(scores[i])) for i in order]


class LanceStore:
    """A Lance table (local path or gs://) queried with LanceDB's exact dot-product search."""

    name = "lancedb"

    def __init__(self, uri: str, table: str = "library") -> None:
        import lancedb

        self.uri = uri
        self.db = lancedb.connect(uri)
        self.table = self.db.open_table(table)
        self._n = int(self.table.count_rows())

    def __len__(self) -> int:
        return self._n

    def crops(self) -> tuple[list[Row], np.ndarray]:
        res = self.table.search().where("kind = 'crop'").select([*COLUMNS, "vector"])
        data = res.limit(self._n).to_arrow()
        vec = data.column("vector").combine_chunks()
        flat = np.asarray(vec.flatten().to_numpy(zero_copy_only=False), dtype=np.float32)
        rows = [_row(r) for r in data.select(list(COLUMNS)).to_pylist()]
        return rows, flat.reshape(len(rows), -1)

    def search(
        self, query: np.ndarray, k: int, video_ids: Sequence[str] | None = None
    ) -> list[tuple[Row, float]]:
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        s: Any = self.table.search(q)
        s = s.distance_type("dot").limit(k).select(list(COLUMNS))
        if video_ids is not None:
            ids = check_video_ids(video_ids)
            if not ids:
                return []
            quoted = ", ".join(f"'{v}'" for v in ids)
            s = s.where(f"video_id IN ({quoted})", prefilter=True)
        res = s.to_arrow()
        dist = res.column("_distance").to_pylist()
        recs = res.select(list(COLUMNS)).to_pylist()
        # LanceDB's "dot" distance is 1 - <q, v>.
        return [(_row(r), 1.0 - float(d)) for r, d in zip(recs, dist, strict=True)]


def build_lance(parquet_path: str | Path, uri: str, table: str = "library") -> int:
    """Write the bundle's embeddings.parquet as a Lance table (overwriting). Returns rows."""
    import lancedb
    import pyarrow.parquet as pq

    data = pq.read_table(parquet_path)
    db = lancedb.connect(uri)
    db.create_table(table, data=data, mode="overwrite")
    return int(data.num_rows)


def open_store(
    backend: str,
    parquet_path: str | Path | None,
    lancedb_uri: str | None,
    table: str = "library",
    local_copy_dir: str | Path | None = None,
) -> VectorStore:
    """Open the configured store. With ``local_copy_dir``, a gs:// LanceDB database is copied
    there first and the copy is queried: GCS stays the source of truth, and each instance reads
    a snapshot taken at its start-up instead of paying GCS round trips on every search."""
    if backend == "lancedb":
        if not lancedb_uri:
            raise ValueError("vector_backend=lancedb needs lancedb_uri")
        if local_copy_dir is not None and storage.is_gcs(lancedb_uri):
            local, info = storage.local_dir(lancedb_uri.rstrip("/"), local_copy_dir)
            log.info("querying a local copy of %s: %s", lancedb_uri, info)
            return LanceStore(str(local), table)
        return LanceStore(lancedb_uri, table)
    if parquet_path is None:
        raise ValueError("vector_backend=faiss needs the bundle's embeddings.parquet")
    return InMemoryStore.from_parquet(parquet_path)
