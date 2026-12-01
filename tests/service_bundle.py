"""A tiny library bundle for the demo service tests: two videos, a random tiny text encoder whose
own embeddings are planted as row vectors (so "red jacket" really finds the red-jacket rows),
captions, thumbnails, mp4s and one geo result. Nothing is downloaded."""

from __future__ import annotations

import io
import json
import shutil
import tarfile
from pathlib import Path

import cv2
import numpy as np

from vidquery.config import Settings
from vidquery.export.onnx_export import export_component
from vidquery.video import write_video

WORDS = [
    "a", "man", "woman", "in", "red", "blue", "green", "jacket", "shirt", "walking", "person",
    "with", "backpack", "street", "dog", "warm", "up",
]  # fmt: skip
QUERIES = {
    "red jacket": ("vid-a", 2.0, 3.5),
    "blue shirt": ("vid-b", 5.0, 6.0),
}


def _tokenizer(path: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<pad>": 0, "<unk>": 1, **{w: i + 2 for i, w in enumerate(WORDS)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()  # type: ignore[assignment]
    tok.enable_truncation(max_length=16)
    tok.enable_padding(length=16, pad_id=0, pad_token="<pad>")
    tok.save(str(path))


def make_bundle(root: Path, tiny_settings: Settings) -> Path:
    import polars as pl

    from vidquery.service.textenc import OnnxTextEncoder

    text_dir = root / "text_encoder"
    text_dir.mkdir(parents=True)
    onnx_path = export_component(tiny_settings, "text_encoder", exporter="torchscript")
    shutil.copyfile(onnx_path, text_dir / "siglip2-text-fp32.onnx")
    _tokenizer(text_dir / "tokenizer.json")
    enc = OnnxTextEncoder(text_dir, threads=1)
    planted = {q: enc.encode([q])[0] for q in QUERIES}

    rng = np.random.default_rng(0)
    dim = next(iter(planted.values())).shape[0]
    rows: list[dict[str, object]] = []
    vectors: list[np.ndarray] = []
    captions: list[dict[str, object]] = []
    videos = []
    for vid in ("vid-a", "vid-b"):
        frames = []
        for i in range(16):  # 8 s at 2 fps
            t = i / 2.0
            frame_index = i * 5  # 10 fps source
            frames.append(frame_index)
            target = next(
                (planted[q] for q, (v, t0, t1) in QUERIES.items() if v == vid and t0 <= t <= t1),
                None,
            )
            for kind in ("frame", "crop"):
                if target is not None:
                    vec = target + 0.02 * rng.normal(size=dim)
                else:
                    vec = rng.normal(size=dim)
                vectors.append((vec / np.linalg.norm(vec)).astype(np.float32))
                rows.append(
                    {
                        "id": len(rows),
                        "video_id": vid,
                        "t": t,
                        "frame_index": frame_index,
                        "kind": kind,
                        "box": None if kind == "frame" else [0.1, 0.2, 0.3, 0.9],
                        "det_score": None if kind == "frame" else 0.9,
                    }
                )
            captions.append(
                {"video_id": vid, "frame_index": frame_index, "t": t,
                 "caption": f"{vid} frame {frame_index}: people on a street", "truncated": False,
                 "error": None}
            )  # fmt: skip
        vdir = root / "videos" / vid
        vdir.mkdir(parents=True)
        write_video((np.full((48, 64, 3), 40 * (i % 5), np.uint8) for i in range(80)),
                    vdir / "video.mp4", 10.0)  # fmt: skip
        with tarfile.open(vdir / "thumbs.tar", "w") as tar:
            for fi in frames:
                ok, buf = cv2.imencode(".jpg", np.full((24, 32, 3), 128, np.uint8))
                assert ok
                info = tarfile.TarInfo(f"{fi:06d}.jpg")
                info.size = len(buf.tobytes())
                tar.addfile(info, io.BytesIO(buf.tobytes()))
        videos.append(
            {
                "video_id": vid,
                "title": f"Test video {vid}",
                "source": "test",
                "page": "https://example.org/" + vid,
                "license": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "credit": f"Tester ({vid})",
                "changes": "re-encoded",
                "duration_s": 8.0,
                "sample_fps": 2.0,
                "source_size": [64, 48],
                "files": {
                    "video": f"videos/{vid}/video.mp4",
                    "thumbnails": f"videos/{vid}/thumbs.tar",
                    "geo": f"videos/{vid}/geo.json",
                },
            }
        )
    geo_result = {
        "video": "vid-a",
        "backend": "geoclip",
        "sample_fps": 1.0,
        "frames_sampled": 8,
        "frames_used": 7,
        "frames_skipped_people": 1,
        "estimate": {"lat": 48.9, "lon": 2.4, "radius_km": 31.0, "share": 0.8},
        "alternatives": [{"lat": 45.8, "lon": 4.8, "radius_km": 40.0, "share": 0.1}],
        "coverage_mass": 0.68,
        "notice": "Coarse estimate.",
    }
    (root / "videos" / "vid-a" / "geo.json").write_text(
        json.dumps(
            {"video_id": "vid-a", "provenance": "test", "result": geo_result, "ground_truth": None}
        )
    )
    pl.DataFrame(
        {
            "id": pl.Series([r["id"] for r in rows], dtype=pl.Int64),
            "video_id": pl.Series([r["video_id"] for r in rows], dtype=pl.String),
            "t": pl.Series([r["t"] for r in rows], dtype=pl.Float64),
            "frame_index": pl.Series([r["frame_index"] for r in rows], dtype=pl.Int32),
            "kind": pl.Series([r["kind"] for r in rows], dtype=pl.String),
            "box": pl.Series([r["box"] for r in rows], dtype=pl.Array(pl.Float32, 4)),
            "det_score": pl.Series([r["det_score"] for r in rows], dtype=pl.Float32),
            "vector": pl.Series(np.stack(vectors), dtype=pl.Array(pl.Float32, dim)),
        }
    ).write_parquet(root / "embeddings.parquet")
    (root / "captions.jsonl").write_text("".join(json.dumps(c) + "\n" for c in captions))
    (root / "manifest.json").write_text(
        json.dumps({"name": "test-bundle", "summary": {"videos": 2}, "videos": videos})
    )
    return root
