"""Build a self-contained "library bundle" for a CPU-only demo service (scripts/build_library.py).

The bundle holds everything a search service needs without a GPU:

* ``embeddings.parquet``: one row per sampled frame and person crop (``video_id``, ``t``,
  ``frame_index``, ``kind``, ``box``, ``det_score``, ``vector``), taken from the same index and
  settings as the retrieval eval.
* ``text_encoder/``: the SigLIP 2 text tower as FP32 ONNX for the CPU, plus its tokenizer.
* ``videos/<id>/``: a 480p H.264 mp4, ``thumbs.tar`` (one JPEG per sampled frame) and
  ``geo.json``.
* ``captions.jsonl``: a short VLM caption per sampled frame.
* ``manifest.json`` and ``README.md``: sizes, checksums, model versions, licences, attribution.

``frame_index`` (the source frame number) joins rows, thumbnails and captions; float ``t`` is
for display and seeking only. Heavy dependencies (torch, onnxruntime, polars, transformers) are
imported inside the functions that need them.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import statistics
import subprocess
import tarfile
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from vidquery.index import KINDS, VectorIndex
from vidquery.types import Record
from vidquery.video import open_video

log = logging.getLogger(__name__)

BUNDLE_NAME = "vidquery-library"
THUMB_MAX_SIDE = 320
THUMB_QUALITY = 80
VIDEO_HEIGHT = 480
VIDEO_CRF = 28
TEXT_ENCODER_NAME = "siglip2-text-fp32"
MAX_DURATION_DIFF_S = 0.5

MOT17_LICENSE = "CC BY-NC-SA 3.0"
MOT17_LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/3.0/"
MOT17_PAGE = "https://motchallenge.net/data/MOT17/"
MOT17_CREDIT = (
    "MOT17 (MOTChallenge). A. Milan, L. Leal-Taixé, I. Reid, S. Roth, K. Schindler, "
    '"MOT16: A Benchmark for Multi-Object Tracking", arXiv:1603.00831, 2016'
)

CAPTION_PROMPT = (
    "Describe what is happening in this video frame in one short sentence of at most 20 words: "
    "the place and what the people in it are doing. Do not guess who anyone is."
)

_PATH_RE = re.compile(r"(?:/(?:scratch|home|project|tmp|localscratch)/)[^\s\"']+")


# ---------------------------------------------------------------------------------- videos
@dataclass
class BundleVideo:
    """One video in the bundle and where its content comes from."""

    video_id: str
    path: Path
    source: str
    title: str
    page: str
    license: str
    license_url: str
    credit: str
    changes: str
    location: str | None = None
    lat: float | None = None
    lon: float | None = None

    def public(self) -> dict[str, Any]:
        out = asdict(self)
        del out["path"]
        return out


def mot17_videos(index_videos: Mapping[str, Any], video_ids: Sequence[str]) -> list[BundleVideo]:
    """MOT17 sequences as ingested for the eval (``index_videos``: VectorIndex.videos)."""
    out = []
    for vid in video_ids:
        entry = index_videos[vid]
        out.append(
            BundleVideo(
                video_id=vid,
                path=Path(entry.path),
                source="MOT17",
                title=f"{vid} (MOT17 train)",
                page=MOT17_PAGE,
                license=MOT17_LICENSE,
                license_url=MOT17_LICENSE_URL,
                credit=MOT17_CREDIT,
                changes=(
                    "mp4 built from the dataset's JPEG frames and re-encoded at 480p H.264; "
                    "JPEG thumbnails, machine-written captions and embeddings derived from frames"
                ),
            )
        )
    return out


def commons_videos(geo_json: Path, video_dir: Path) -> list[BundleVideo]:
    """Wikimedia Commons demo videos from ``data/geo_demo_videos.json``."""
    data = json.loads(geo_json.read_text())
    out = []
    for v in data["videos"]:
        matches = sorted(video_dir.glob(f"{v['id']}.*"))
        if not matches:
            raise FileNotFoundError(f"No downloaded file for {v['id']} in {video_dir}")
        out.append(
            BundleVideo(
                video_id=v["id"],
                path=matches[0],
                source="Wikimedia Commons",
                title=v["title"],
                page=v["page"],
                license=v["license"],
                license_url=v["license_url"],
                credit=f"{v['author']}, {v['title']}, Wikimedia Commons, {v['license']}",
                changes=(
                    "re-encoded at 480p H.264 without audio; JPEG thumbnails, machine-written "
                    "captions and embeddings derived from frames"
                ),
                location=v.get("location"),
                lat=v.get("lat"),
                lon=v.get("lon"),
            )
        )
    return out


# ------------------------------------------------------------------------------ embeddings
def export_records(index: VectorIndex, video_ids: Sequence[str]) -> tuple[list[Record], np.ndarray]:
    """Records of ``video_ids`` (video order, then frame, frames before crops) and their vectors."""
    order = {v: i for i, v in enumerate(video_ids)}
    missing = [v for v in video_ids if v not in index.videos]
    if missing:
        raise ValueError(f"Videos not in the index: {missing}")
    recs = sorted(
        (r for r in index.records.values() if r.video_id in order),
        key=lambda r: (order[r.video_id], r.frame_idx, KINDS.index(r.kind), r.id),
    )
    return recs, index.vectors([r.id for r in recs])


def embeddings_frame(
    records: Sequence[Record], vectors: np.ndarray, sizes: Mapping[str, tuple[int, int]]
) -> Any:
    """A polars DataFrame in the bundle schema. ``box`` is [x1, y1, x2, y2] as fractions of the
    source frame width/height (null for whole frames); ``vector`` is L2-normalised float32."""
    import polars as pl

    if len(records) != len(vectors):
        raise ValueError("records and vectors differ in length")
    boxes: list[list[float] | None] = []
    for r in records:
        if r.box is None:
            boxes.append(None)
            continue
        w, h = sizes[r.video_id]
        x1, y1, x2, y2 = r.box
        boxes.append([min(max(v, 0.0), 1.0) for v in (x1 / w, y1 / h, x2 / w, y2 / h)])
    dim = int(vectors.shape[1])
    return pl.DataFrame(
        [
            pl.Series("id", np.arange(len(records), dtype=np.int64)),
            pl.Series("video_id", [r.video_id for r in records], dtype=pl.String),
            pl.Series("t", [r.timestamp for r in records], dtype=pl.Float64),
            pl.Series("frame_index", [r.frame_idx for r in records], dtype=pl.Int32),
            pl.Series("kind", [r.kind for r in records], dtype=pl.String),
            pl.Series("box", boxes, dtype=pl.Array(pl.Float32, 4)),
            pl.Series("det_score", [r.det_score for r in records], dtype=pl.Float32),
            pl.Series(
                "vector", np.ascontiguousarray(vectors, np.float32), dtype=pl.Array(pl.Float32, dim)
            ),
        ]
    )


def check_embeddings(path: Path, expected: np.ndarray) -> dict[str, Any]:
    """Read the Parquet back and check dtype, row count, exact vectors and unit norms."""
    import polars as pl

    df = pl.read_parquet(path)
    dim = int(expected.shape[1])
    if df.schema["vector"] != pl.Array(pl.Float32, dim):
        raise ValueError(f"vector column is {df.schema['vector']}, expected float32 x {dim}")
    vecs = df["vector"].to_numpy()
    if vecs.shape != expected.shape:
        raise ValueError(f"Parquet vectors {vecs.shape} != index vectors {expected.shape}")
    max_diff = float(np.abs(vecs - expected).max()) if len(vecs) else 0.0
    norms = np.linalg.norm(vecs, axis=1)
    if max_diff != 0.0:
        raise ValueError(f"Parquet vectors differ from the index by {max_diff}")
    return {
        "rows": df.height,
        "dim": dim,
        "vector_dtype": str(df.schema["vector"]),
        "max_abs_diff_vs_index": max_diff,
        "norm_min": float(norms.min()) if len(norms) else None,
        "norm_max": float(norms.max()) if len(norms) else None,
        "per_video": {
            vid: {"frame": int(n_frame), "crop": int(n_crop)}
            for vid, n_frame, n_crop in df.group_by("video_id", maintain_order=True)
            .agg(
                (pl.col("kind") == "frame").sum().alias("f"),
                (pl.col("kind") == "crop").sum().alias("c"),
            )
            .iter_rows()
        },
    }


# ------------------------------------------------------------------------------ thumbnails
def thumb_name(frame_index: int) -> str:
    return f"{frame_index:06d}.jpg"


def anonymous(info: tarfile.TarInfo) -> tarfile.TarInfo:
    """Tar header without the local user/group (the bundle is public)."""
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mode = 0o755 if info.isdir() else 0o644
    return info


def iter_sampled(
    path: Path, sample_fps: float, frame_indices: Sequence[int]
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Decode exactly the frames the index sampled; fail if the sampling grid differs."""
    wanted = list(frame_indices)
    got: list[int] = []
    with open_video(path) as src:
        for f in src.iter_frames(sample_fps):
            got.append(f.frame_idx)
            yield f.frame_idx, f.timestamp, f.image
    if got != sorted(wanted):
        extra = sorted(set(got) - set(wanted))[:5]
        lost = sorted(set(wanted) - set(got))[:5]
        raise ValueError(
            f"{path}: decoded frames differ from the index (extra {extra}, missing {lost})"
        )


def jpeg_bytes(image: np.ndarray, max_side: int, quality: int) -> bytes:
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        image = cv2.resize(
            image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return bytes(buf.tobytes())


def write_thumbnails(
    path: Path,
    sample_fps: float,
    frame_indices: Sequence[int],
    out_tar: Path,
    max_side: int = THUMB_MAX_SIDE,
    quality: int = THUMB_QUALITY,
) -> dict[str, Any]:
    """One JPEG per sampled frame, encoded in memory and written straight into ``out_tar``."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_tar.with_name(out_tar.name + ".tmp")
    n = total = 0
    now = int(time.time())
    with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tar:
        for idx, _, image in iter_sampled(path, sample_fps, frame_indices):
            data = jpeg_bytes(image, max_side, quality)
            info = anonymous(tarfile.TarInfo(thumb_name(idx)))
            info.size = len(data)
            info.mtime = now
            tar.addfile(info, io.BytesIO(data))
            n += 1
            total += len(data)
    os.replace(tmp, out_tar)
    return {"thumbnails": n, "jpeg_bytes": total, "tar_bytes": out_tar.stat().st_size}


# -------------------------------------------------------------------------------- captions
@dataclass
class Captioner:
    """Short frame captions from a vLLM OpenAI-compatible server (thinking disabled)."""

    base_url: str
    model: str
    prompt: str = CAPTION_PROMPT
    max_tokens: int = 60
    max_side: int = 768
    concurrency: int = 16
    timeout_s: float = 120.0
    client: httpx.Client | None = None

    def __post_init__(self) -> None:
        if self.client is None:
            self.client = httpx.Client(base_url=self.base_url, timeout=self.timeout_s)

    def build_request(self, image: np.ndarray) -> dict[str, Any]:
        data = base64.b64encode(jpeg_bytes(image, self.max_side, 90)).decode("ascii")
        return {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{data}"},
                        },
                        {"type": "text", "text": self.prompt},
                    ],
                }
            ],
            "max_tokens": self.max_tokens,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }

    def caption(self, body: Mapping[str, Any]) -> tuple[str | None, str | None, str | None]:
        """(caption, finish_reason, error)."""
        assert self.client is not None
        try:
            resp = self.client.post("/chat/completions", json=body)
            resp.raise_for_status()
            choice = resp.json()["choices"][0]
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            return None, None, f"{type(exc).__name__}: {exc}"
        text = " ".join(str(choice["message"].get("content") or "").split()).strip("\"' ")
        return (text or None), choice.get("finish_reason"), None

    def caption_frames(
        self, video_id: str, frames: Iterable[tuple[int, float, np.ndarray]]
    ) -> list[dict[str, Any]]:
        def one(item: tuple[int, float, dict[str, Any]]) -> dict[str, Any]:
            idx, t, body = item
            text, finish, error = self.caption(body)
            return {
                "video_id": video_id,
                "frame_index": idx,
                "t": round(t, 4),
                "caption": text,
                "truncated": finish == "length",
                "error": error,
            }

        bodies = ((idx, t, self.build_request(img)) for idx, t, img in frames)
        with ThreadPoolExecutor(self.concurrency) as pool:
            return list(pool.map(one, bodies))


def caption_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r["caption"] and not r["error"]]
    words = [len(str(r["caption"]).split()) for r in ok]
    return {
        "frames": len(rows),
        "captioned": len(ok),
        "truncated": sum(1 for r in rows if r["truncated"]),
        "errors": sum(1 for r in rows if r["error"]),
        "words_median": statistics.median(words) if words else None,
        "words_max": max(words) if words else None,
    }


# ---------------------------------------------------------------------------- text encoder
def _external_tensors(model: Any) -> Iterator[Any]:
    yield from model.graph.initializer
    for node in model.graph.node:
        for attr in node.attribute:
            if attr.HasField("t"):
                yield attr.t
            yield from attr.tensors


def copy_onnx_renamed(src: Path, out_dir: Path, name: str) -> list[Path]:
    """Copy an ONNX model with one external-data file under a new name (``name``.onnx and
    ``name``.onnx.data), rewriting the data location stored in the graph."""
    import onnx

    model = onnx.load(str(src), load_external_data=False)
    data_name = f"{name}.onnx.data"
    locations = set()
    for tensor in _external_tensors(model):
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            continue
        for entry in tensor.external_data:
            if entry.key == "location":
                locations.add(entry.value)
                entry.value = data_name
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_out = out_dir / f"{name}.onnx"
    outputs = [onnx_out]
    if len(locations) > 1:
        raise ValueError(f"{src} uses several external data files: {sorted(locations)}")
    if locations:
        shutil.copyfile(src.parent / locations.pop(), out_dir / data_name)
        outputs.append(out_dir / data_name)
    onnx.save_model(model, str(onnx_out))
    onnx.checker.check_model(str(onnx_out))
    return outputs


def save_tokenizer(model_name: str, out_path: Path, max_length: int) -> dict[str, Any]:
    """The model's fast tokenizer with right padding/truncation to ``max_length`` built in, so
    ``tokenizers.Tokenizer.from_file`` alone reproduces the eval's token ids (after lowercasing)."""
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    hf = AutoTokenizer.from_pretrained(model_name)
    backend: Any = getattr(hf, "backend_tokenizer", None)
    if backend is None:
        backend = hf._tokenizer
    tok = Tokenizer.from_str(backend.to_str())
    tok.no_padding()
    tok.no_truncation()
    tok.enable_truncation(max_length=max_length)
    tok.enable_padding(
        direction="right", length=max_length, pad_id=int(hf.pad_token_id), pad_token=hf.pad_token
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    return {"pad_token": hf.pad_token, "pad_id": int(hf.pad_token_id), "max_length": max_length}


class BundleTextEncoder:
    """Text -> unit vector using only bundle files: tokenizers + onnxruntime on the CPU."""

    def __init__(self, text_dir: Path, threads: int | None = None) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(text_dir / "tokenizer.json"))
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = threads or len(os.sched_getaffinity(0))
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(text_dir / f"{TEXT_ENCODER_NAME}.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def token_ids(self, texts: Sequence[str]) -> np.ndarray:
        enc = self.tokenizer.encode_batch([t.lower() for t in texts])
        return np.asarray([e.ids for e in enc], dtype=np.int64)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = self.session.run(None, {self.input_name: self.token_ids(texts)})[0]
        out = np.asarray(out, dtype=np.float32)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def cosine_stats(ref: np.ndarray, out: np.ndarray) -> dict[str, float]:
    cos = np.sum(ref * out, axis=1) / (
        np.linalg.norm(ref, axis=1) * np.linalg.norm(out, axis=1) + 1e-12
    )
    return {
        "min_cosine": float(cos.min()),
        "mean_cosine": float(cos.mean()),
        "max_abs": float(np.abs(ref - out).max()),
    }


def top_k(queries: np.ndarray, vectors: np.ndarray, k: int) -> np.ndarray:
    """Exact inner-product top-``k`` row indices per query, best first."""
    scores = queries @ vectors.T
    part = np.argpartition(-scores, min(k, scores.shape[1] - 1), axis=1)[:, :k]
    order = np.take_along_axis(scores, part, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(part, order, axis=1)


def agreement(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Top-1 agreement and mean top-k overlap between two [Q, k] index arrays."""
    k = a.shape[1]
    overlap = [len(set(x) & set(y)) / k for x, y in zip(a.tolist(), b.tolist(), strict=True)]
    return {
        "top1_agreement": float(np.mean(a[:, 0] == b[:, 0])),
        f"top{k}_overlap": float(np.mean(overlap)),
    }


def cpu_latency(
    text_dir: str, texts: Sequence[str], threads: Sequence[int], n: int = 50, warmup: int = 5
) -> dict[str, Any]:
    """Batch-1 latency (tokenize + ONNX run) per thread count. Run it in a fresh process so
    ``peak_rss_mb`` covers only Python, onnxruntime and the model."""
    import resource

    out: dict[str, Any] = {"threads": {}}
    for th in threads:
        t0 = time.perf_counter()
        enc = BundleTextEncoder(Path(text_dir), threads=th)
        load_s = time.perf_counter() - t0
        for i in range(warmup):
            enc.encode([texts[i % len(texts)]])
        times = []
        for i in range(n):
            t0 = time.perf_counter()
            enc.encode([texts[i % len(texts)]])
            times.append((time.perf_counter() - t0) * 1000)
        times.sort()
        out["threads"][str(th)] = {
            "load_s": round(load_s, 2),
            "p50_ms": round(times[len(times) // 2], 1),
            "p95_ms": round(times[min(len(times) - 1, int(0.95 * len(times)))], 1),
            "n": n,
        }
        del enc
    out["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 0)
    out["cpu_model"] = cpu_model()
    return out


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


# ------------------------------------------------------------------------------------ geo
def sanitize(obj: Any) -> Any:
    """Replace absolute local paths with their file names (the bundle is public)."""
    if isinstance(obj, str):
        return _PATH_RE.sub(lambda m: Path(m.group(0)).name, obj)
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    return obj


def geo_entry(video: BundleVideo, result: Mapping[str, Any], provenance: str) -> dict[str, Any]:
    from vidquery.geo.geometry import haversine_km

    out: dict[str, Any] = {
        "video_id": video.video_id,
        "provenance": provenance,
        "result": sanitize(dict(result)),
    }
    est = result.get("estimate")
    if video.lat is not None and video.lon is not None:
        out["ground_truth"] = {"lat": video.lat, "lon": video.lon, "location": video.location}
        if est:
            err = float(haversine_km(est["lat"], est["lon"], video.lat, video.lon))
            out["error_km"] = round(err, 1)
            out["inside_radius"] = err <= float(est["radius_km"])
    else:
        out["ground_truth"] = None
        out["note"] = "Recording place not documented; there is no ground truth to score against."
    return out


# ---------------------------------------------------------------------------------- media
def transcode(
    ffmpeg: str, src: Path, dst: Path, height: int = VIDEO_HEIGHT, crf: int = VIDEO_CRF
) -> None:
    """480p H.264 (yuv420p, faststart), source frame timing kept, audio dropped."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.mp4")
    cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        "-map",
        "0:v:0",
        "-vf",
        f"scale=-2:{height}",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(tmp),
    ]
    subprocess.run(cmd, check=True)
    os.replace(tmp, dst)


def video_check(path: Path, expected_duration: float) -> dict[str, Any]:
    with open_video(path) as src:
        info = src.info
    diff = abs(info.duration - expected_duration)
    if diff > MAX_DURATION_DIFF_S:
        raise ValueError(
            f"{path}: duration {info.duration:.2f} s vs {expected_duration:.2f} s in the index"
        )
    return {
        "width": info.width,
        "height": info.height,
        "fps": round(info.fps, 3),
        "num_frames": info.num_frames,
        "duration_s": round(info.duration, 3),
        "duration_diff_s": round(diff, 3),
        "bytes": path.stat().st_size,
    }


# ------------------------------------------------------------------------- manifest, pack
def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def file_entries(root: Path, skip: Iterable[str] = ("manifest.json",)) -> list[dict[str, Any]]:
    skipped = set(skip)
    out = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_file() and rel not in skipped:
            out.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256(p)})
    return out


def model_slug(name: str) -> str:
    return name.replace("/", "--")


def hf_model_info(name: str, hf_home: Path, cards_dir: Path | None = None) -> dict[str, Any]:
    """Revision and licence (model card front matter) of a cached Hugging Face model. The card
    is read from the HF cache, else from ``cards_dir/<org>--<name>.md`` (fetched by the job)."""
    repo = hf_home / "hub" / f"models--{model_slug(name)}"
    rev = (repo / "refs" / "main").read_text().strip()
    lic = source = None
    cards = [repo / "snapshots" / rev / "README.md"]
    if cards_dir is not None:
        cards.append(cards_dir / f"{model_slug(name)}.md")
    for card in cards:
        if card.exists():
            m = re.search(r"^license:\s*(\S+)", card.read_text(errors="replace"), re.MULTILINE)
            if m:
                lic, source = m.group(1), card.name
                break
    return {
        "name": name,
        "revision": rev,
        "license": lic,
        "license_from": "model card front matter" if source else None,
        "card": f"https://huggingface.co/{name}",
    }


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} GB"


def pack(bundle_dir: Path, out_path: Path, zstd: str, level: int = 6) -> dict[str, Any]:
    """Stream ``bundle_dir`` into ``out_path`` (.tar.zst) with anonymous tar headers."""
    tmp = out_path.with_name(out_path.name + ".tmp")
    cmd = [zstd, f"-{level}", "-T0", "-q", "-f", "-o", str(tmp)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    base = bundle_dir.parent
    with tarfile.open(fileobj=proc.stdin, mode="w|", format=tarfile.PAX_FORMAT) as tar:
        tar.add(bundle_dir, arcname=bundle_dir.name, recursive=False, filter=anonymous)
        for p in sorted(bundle_dir.rglob("*")):
            tar.add(p, arcname=p.relative_to(base).as_posix(), recursive=False, filter=anonymous)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"zstd exited with {proc.returncode}")
    subprocess.run([zstd, "-t", "-q", str(tmp)], check=True)
    os.replace(tmp, out_path)
    return {"path": out_path.name, "bytes": out_path.stat().st_size, "sha256": sha256(out_path)}


@dataclass
class Stats:
    """Small JSON side files in the work dir, one per stage, read by the manifest stage."""

    root: Path

    def write(self, name: str, data: Any) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / f"{name}.json").write_text(json.dumps(data, indent=2, default=_json_default))

    def read(self, name: str) -> Any:
        path = self.root / f"{name}.json"
        return json.loads(path.read_text()) if path.exists() else None


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and math.isnan(obj):
        return None
    raise TypeError(f"Not JSON serialisable: {type(obj)}")
