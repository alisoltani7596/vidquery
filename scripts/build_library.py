#!/usr/bin/env python
"""Build the CPU-only library bundle for the public demo (see vidquery.library).

Stages run in this order (``--stages`` picks a subset; each one reads what earlier ones wrote):

  ingest        Commons demo videos -> a separate index in the work dir (eval ingest settings)
  embeddings    MOT17 eval index (7 annotated train videos) + Commons index -> embeddings.parquet
  captions      one short VLM caption per sampled frame (needs a vLLM server: --vlm-url)
  text-encoder  FP32 ONNX text tower + tokenizer, CPU parity vs PyTorch, CPU latency
  thumbs        per video: thumbs.tar with one JPEG per sampled frame
  videos        per video: 480p H.264 mp4 (--ffmpeg)
  geo           per video: geo.json from the committed geolocation runs
  manifest      manifest.json, README.md, and the markdown report (--report)
  pack          <library>/vidquery-library.tar.zst (--zstd); updates the report

    python scripts/build_library.py --library-dir $SCRATCH/vidquery/library \
        --stages ingest embeddings
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import logging
import multiprocessing
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from vidquery import library as lib
from vidquery.config import Settings, load_config

log = logging.getLogger("build_library")

STAGES = [
    "ingest",
    "embeddings",
    "captions",
    "text-encoder",
    "thumbs",
    "videos",
    "geo",
    "manifest",
    "pack",
]
EXTRA_QUERIES = [
    "a person riding a bicycle",
    "people crossing the street at a crosswalk",
    "a woman pushing a stroller",
    "a crowded street at night",
    "a man in a red jacket",
]


def _parser() -> argparse.ArgumentParser:
    scratch = Path(os.environ.get("SCRATCH", "."))
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    p.add_argument("--config", "-c")
    p.add_argument("--set", dest="overrides", action="append", default=[])
    p.add_argument("--library-dir", type=Path, default=scratch / "vidquery" / "library")
    p.add_argument(
        "--queries",
        type=Path,
        default=Path("data/mot17_groot_queries.jsonl"),
        help="MOT17 videos = the ones with ground truth; val queries for parity",
    )
    p.add_argument("--geo-videos", type=Path, default=Path("data/geo_demo_videos.json"))
    p.add_argument("--geo-video-dir", type=Path, default=scratch / "vidquery" / "data" / "geo_demo")
    p.add_argument(
        "--results",
        type=Path,
        default=Path(os.environ.get("VQ_RESULTS", scratch / "vidquery" / "results")),
        help="holds geo-demo/<id>.json and geo-mot17.json",
    )
    p.add_argument("--vlm-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--vlm-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--zstd", default="zstd")
    p.add_argument("--zstd-level", type=int, default=6)
    p.add_argument("--git-commit", default="unknown")
    p.add_argument("--report", type=Path, help="markdown report (default: <results>/library.md)")
    return p


class Build:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.settings: Settings = load_config(args.config, args.overrides)
        self.root: Path = args.library_dir
        self.bundle = self.root / lib.BUNDLE_NAME
        self.work = self.root / "work"
        self.geo_index_dir = self.work / "index-commons"
        self.stats = lib.Stats(self.work / "stats")
        self.report_path: Path = args.report or args.results / "library.md"
        self.bundle.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------- helpers
    def mot17_ids(self) -> list[str]:
        from vidquery.evaluation import load_queries

        return sorted({v for s in load_queries(self.args.queries) for v in s.video_ids})

    def val_texts(self) -> list[str]:
        from vidquery.evaluation import load_queries

        val = [s.query for s in load_queries(self.args.queries) if s.split == "val"]
        return val + EXTRA_QUERIES

    def commons(self) -> list[lib.BundleVideo]:
        return lib.commons_videos(self.args.geo_videos, self.args.geo_video_dir)

    def videos_meta(self) -> dict[str, Any]:
        data = self.stats.read("videos-meta")
        if data is None:
            raise SystemExit("Run the embeddings stage first (work/stats/videos-meta.json)")
        return dict(data)

    def video_dir(self, video_id: str) -> Path:
        return self.bundle / "videos" / video_id

    # --------------------------------------------------------------------------- stages
    def ingest(self) -> None:
        from vidquery.pipeline import VidQuery

        settings = self.settings.model_copy(update={"index_dir": self.geo_index_dir})
        engine = VidQuery(settings)
        rows = []
        for v in self.commons():
            st = engine.ingest(v.path, video_id=v.video_id, replace=True)
            log.info("ingested %s: %d frames, %d crops", v.video_id, st.sampled_frames, st.crops)
            rows.append(st.model_dump(exclude={"path"}))
        self.stats.write("ingest", rows)

    def embeddings(self) -> None:
        from vidquery.index import VectorIndex

        mot_index = VectorIndex.load(self.settings.index_dir)
        geo_index = VectorIndex.load(self.geo_index_dir)
        mot_ids = self.mot17_ids()
        commons = self.commons()
        parts = [
            (mot_index, mot_ids, lib.mot17_videos(mot_index.videos, mot_ids)),
            (geo_index, [v.video_id for v in commons], commons),
        ]
        records, vectors, meta = [], [], {}
        for index, ids, videos in parts:
            recs, vecs = lib.export_records(index, ids)
            records.extend(recs)
            vectors.append(vecs)
            for v in videos:
                e = index.videos[v.video_id]
                frames = [
                    [r.frame_idx, r.timestamp]
                    for r in recs
                    if r.video_id == v.video_id and r.kind == "frame"
                ]
                meta[v.video_id] = {
                    "video": {**v.public(), "path": str(v.path)},
                    "fps": e.fps,
                    "num_frames": e.num_frames,
                    "width": e.width,
                    "height": e.height,
                    "duration": e.duration,
                    "sample_fps": e.sample_fps,
                    "frames": frames,
                    "crops": sum(1 for r in recs if r.video_id == v.video_id and r.kind == "crop"),
                    "index": "eval index (index/mot17)"
                    if index is mot_index
                    else "Commons index built by this script",
                }
        all_vecs = np.concatenate(vectors, axis=0)
        sizes = {vid: (m["width"], m["height"]) for vid, m in meta.items()}
        df = lib.embeddings_frame(records, all_vecs, sizes)
        out = self.bundle / "embeddings.parquet"
        df.write_parquet(out, compression="zstd", statistics=True)
        check = lib.check_embeddings(out, all_vecs)
        check["mot17_index_saved"] = dt.datetime.fromtimestamp(
            json.loads((self.settings.index_dir / "info.json").read_text())["saved_at"]
        ).isoformat(timespec="seconds")
        log.info("embeddings.parquet: %d rows, %s", check["rows"], check["vector_dtype"])
        self.stats.write("embeddings", check)
        self.stats.write("videos-meta", meta)

    def captions(self) -> None:
        cap = lib.Captioner(self.args.vlm_url, self.args.vlm_model)
        rows: list[dict[str, Any]] = []
        per_video = {}
        for vid, m in self.videos_meta().items():
            frames = lib.iter_sampled(
                Path(m["video"]["path"]), m["sample_fps"], [f[0] for f in m["frames"]]
            )
            out = cap.caption_frames(vid, frames)
            per_video[vid] = lib.caption_stats(out)
            log.info("captions %s: %s", vid, per_video[vid])
            rows.extend(out)
        path = self.bundle / "captions.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        self.stats.write(
            "captions",
            {
                "model": self.args.vlm_model,
                "prompt": cap.prompt,
                "max_tokens": cap.max_tokens,
                "image_max_side": cap.max_side,
                "total": lib.caption_stats(rows),
                "per_video": per_video,
            },
        )

    def text_encoder(self) -> None:
        import polars as pl

        from vidquery.backends.base import BackendSpec
        from vidquery.index import VectorIndex
        from vidquery.models.encoder import TextEncoder
        from vidquery.models.registry import (
            build_text_encoder,
            build_tokenizer,
            create_backend,
            onnx_path,
        )
        from vidquery.parity import DEFAULT_TOLERANCES

        s = self.settings
        text_dir = self.bundle / "text_encoder"
        src = onnx_path(s, "text_encoder")
        files = lib.copy_onnx_renamed(src, text_dir, lib.TEXT_ENCODER_NAME)
        tok_info = lib.save_tokenizer(
            s.encoder.model, text_dir / "tokenizer.json", s.encoder.max_text_length
        )
        texts = self.val_texts()

        hf_tok = build_tokenizer(s)
        bundle_enc = lib.BundleTextEncoder(text_dir)
        ids_equal = bool(np.array_equal(hf_tok(texts), bundle_enc.token_ids(texts)))
        if not ids_equal:
            raise SystemExit("tokenizer.json ids differ from the eval tokenizer")
        out_cpu = bundle_enc.encode(texts)
        del bundle_enc

        torch_cpu = TextEncoder(
            create_backend(s, "text_encoder", BackendSpec.parse("pytorch:fp32"), "cpu"), hf_tok
        ).encode(texts)
        refs = {"pytorch:fp32 (CPU)": torch_cpu}
        import torch

        if torch.cuda.is_available():
            refs["pytorch:fp32 (CUDA, eval path)"] = build_text_encoder(s, "cuda").encode(texts)
        tol = DEFAULT_TOLERANCES["fp32"]
        assert tol.atol is not None and tol.rtol is not None and tol.min_cosine is not None
        parity = {}
        for name, ref in refs.items():
            st = lib.cosine_stats(ref, out_cpu)
            st["allclose"] = bool(np.allclose(out_cpu, ref, atol=tol.atol, rtol=tol.rtol))
            st["passed"] = st["allclose"] and st["min_cosine"] >= tol.min_cosine
            parity[name] = st

        # Retrieval over the bundle's own vectors (val queries only; the test split is not used).
        df = pl.read_parquet(self.bundle / "embeddings.parquet")
        vecs = df["vector"].to_numpy()
        gpu_ref = refs.get("pytorch:fp32 (CUDA, eval path)", torch_cpu)
        retrieval = {
            "all rows": lib.agreement(lib.top_k(gpu_ref, vecs, 10), lib.top_k(out_cpu, vecs, 10))
        }
        # Same check against the eval engine's raw FAISS hits on the MOT17 index.
        mot_ids = self.mot17_ids()
        mot_index = VectorIndex.load(s.index_dir)
        # MOT17 rows come first in the Parquet, in export_records order: row i <-> record i.
        mot_recs, _ = lib.export_records(mot_index, mot_ids)
        n_mot = len(mot_recs)
        head = df.head(n_mot)
        rows = list(zip(head["video_id"].to_list(), head["frame_index"].to_list(), strict=True))
        if rows != [(r.video_id, r.frame_idx) for r in mot_recs]:
            raise SystemExit("Parquet MOT17 rows are not in export order")
        keys = [r.id for r in mot_recs]
        bundle_top = lib.top_k(out_cpu, vecs[:n_mot], 10)
        overlaps, top1 = [], []
        for qi in range(len(texts)):
            hits = mot_index.search(gpu_ref[qi], 10, video_ids=mot_ids)
            ref_keys = [h.id for h in hits]
            got = [keys[i] for i in bundle_top[qi]]
            overlaps.append(len(set(ref_keys) & set(got)) / 10)
            top1.append(ref_keys[0] == got[0])
        retrieval["vs eval engine FAISS hits (MOT17 rows)"] = {
            "top1_agreement": float(np.mean(top1)),
            "top10_overlap": float(np.mean(overlaps)),
        }

        n_cpu = len(os.sched_getaffinity(0))
        threads = sorted({t for t in (1, 4, 8, n_cpu) if t <= n_cpu})
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(1, mp_context=ctx) as pool:
            latency = pool.submit(lib.cpu_latency, str(text_dir), texts, threads).result()

        import onnx

        model = onnx.load(str(files[0]), load_external_data=False)
        self.stats.write(
            "text_encoder",
            {
                "source_onnx": src.name,
                "source_onnx_sha256": lib.sha256(src),
                "files": [f.name for f in files],
                "tokenizer": tok_info,
                "token_ids_equal_eval_tokenizer": ids_equal,
                "texts": len(texts),
                "opset": next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx")),
                "input": {
                    "name": model.graph.input[0].name,
                    "dtype": "int64",
                    "shape": ["batch", s.encoder.max_text_length],
                },
                "output": {
                    "name": model.graph.output[0].name,
                    "dtype": "float32",
                    "shape": ["batch", int(out_cpu.shape[1])],
                    "l2_normalised": True,
                },
                "tolerance": tol.model_dump(),
                "parity": parity,
                "retrieval": retrieval,
                "cpu_latency": latency,
            },
        )
        log.info("text encoder parity %s, retrieval %s", parity, retrieval)

    def thumbs(self) -> None:
        out = {}
        for vid, m in self.videos_meta().items():
            out[vid] = lib.write_thumbnails(
                Path(m["video"]["path"]),
                m["sample_fps"],
                [f[0] for f in m["frames"]],
                self.video_dir(vid) / "thumbs.tar",
            )
            log.info("thumbs %s: %s", vid, out[vid])
        self.stats.write("thumbs", out)

    def videos(self) -> None:
        version = subprocess.run(
            [self.args.ffmpeg, "-version"], check=True, capture_output=True, text=True
        ).stdout.splitlines()[0]
        out: dict[str, Any] = {"ffmpeg": version, "videos": {}}
        for vid, m in self.videos_meta().items():
            dst = self.video_dir(vid) / "video.mp4"
            lib.transcode(self.args.ffmpeg, Path(m["video"]["path"]), dst)
            out["videos"][vid] = lib.video_check(dst, m["duration"])
            log.info("video %s: %s", vid, out["videos"][vid])
        self.stats.write("videos", out)

    def geo(self) -> None:
        mot = {
            r["sequence"]: r for r in json.loads((self.args.results / "geo-mot17.json").read_text())
        }
        out = {}
        for vid, m in self.videos_meta().items():
            v = lib.BundleVideo(**{**m["video"], "path": Path(m["video"]["path"])})
            if v.source == "MOT17":
                result, prov = (
                    mot[vid]["result"],
                    ("scripts/geo_mot17.py with results/geo-params.yaml (README: MOT17 table)"),
                )
            else:
                result = json.loads((self.args.results / "geo-demo" / f"{vid}.json").read_text())
                prov = (
                    "vidquery locate --params results/geo-params.yaml "
                    "(README: demo videos with known locations)"
                )
            entry = lib.geo_entry(v, result, prov)
            path = self.video_dir(vid) / "geo.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(entry, indent=2, ensure_ascii=False))
            out[vid] = {k: entry.get(k) for k in ("error_km", "inside_radius")}
            out[vid]["estimate"] = entry["result"].get("estimate")
        self.stats.write("geo", out)

    def manifest(self) -> None:
        manifest = self._manifest()
        (self.bundle / "README.md").write_text(_bundle_readme(manifest))
        manifest["files"] = lib.file_entries(self.bundle)
        text = json.dumps(manifest, indent=2, ensure_ascii=False)
        if "/scratch/" in text or "/home/" in text:
            raise SystemExit("manifest.json contains a local path")
        (self.bundle / "manifest.json").write_text(text)
        self._report(manifest)

    def pack(self) -> None:
        info = lib.pack(
            self.bundle,
            self.root / f"{lib.BUNDLE_NAME}.tar.zst",
            self.args.zstd,
            self.args.zstd_level,
        )
        info["unpacked_bytes"] = sum(
            p.stat().st_size for p in self.bundle.rglob("*") if p.is_file()
        )
        self.stats.write("pack", info)
        log.info("packed %s: %s", info["path"], lib.human_bytes(info["bytes"]))
        self._report(json.loads((self.bundle / "manifest.json").read_text()))

    # ------------------------------------------------------------------- manifest, report
    def _manifest(self) -> dict[str, Any]:
        s = self.settings
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        cards = self.work / "model-cards"
        meta = self.videos_meta()
        emb = self.stats.read("embeddings") or {}
        vids_stats = (self.stats.read("videos") or {}).get("videos", {})
        thumbs = self.stats.read("thumbs") or {}
        caps = self.stats.read("captions") or {}
        geo = self.stats.read("geo") or {}
        text = self.stats.read("text_encoder") or {}
        det_path = Path(s.detector.model)
        videos = []
        for vid, m in meta.items():
            pv = emb.get("per_video", {}).get(vid, {})
            videos.append(
                {
                    **{k: v for k, v in m["video"].items() if k != "path"},
                    "source_size": [m["width"], m["height"]],
                    "source_fps": round(m["fps"], 3),
                    "duration_s": round(m["duration"], 3),
                    "sample_fps": m["sample_fps"],
                    "embedding_rows": pv,
                    "embeddings_from": m["index"],
                    "video_480p": vids_stats.get(vid),
                    "thumbnails": thumbs.get(vid),
                    "captions": caps.get("per_video", {}).get(vid),
                    "geo": geo.get(vid),
                    "files": {
                        "video": f"videos/{vid}/video.mp4",
                        "thumbnails": f"videos/{vid}/thumbs.tar",
                        "geo": f"videos/{vid}/geo.json",
                    },
                }
            )
        versions = {}
        for pkg in (
            "torch",
            "onnxruntime-gpu",
            "tensorrt",
            "transformers",
            "tokenizers",
            "polars",
            "opencv-python-headless",
            "ultralytics",
            "faiss-cpu",
        ):
            try:
                versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                continue
        try:
            umeta = importlib.metadata.metadata("ultralytics")
            yolo_license = umeta.get("License-Expression") or umeta.get("License")
        except importlib.metadata.PackageNotFoundError:
            yolo_license = None
        siglip = lib.hf_model_info(s.encoder.model, hf_home, cards)
        image_backend = f"{s.encoder.backend} {s.encoder.precision}"
        return {
            "name": lib.BUNDLE_NAME,
            "format_version": 1,
            "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "vidquery_commit": self.args.git_commit,
            "summary": {
                "videos": len(videos),
                "rows": emb.get("rows"),
                "frames": sum(v["embedding_rows"].get("frame", 0) for v in videos),
                "crops": sum(v["embedding_rows"].get("crop", 0) for v in videos),
            },
            "embeddings": {
                "file": "embeddings.parquet",
                "dim": emb.get("dim"),
                "columns": {
                    "id": "int64, row number",
                    "video_id": "string",
                    "t": "float64, seconds from the start of the video",
                    "frame_index": "int32, source frame number; joins thumbs.tar and captions",
                    "kind": "'frame' (whole frame) or 'crop' (one detected person)",
                    "box": "float32[4] or null: x1, y1, x2, y2 as fractions of the source "
                    "frame width/height (null for kind=frame)",
                    "det_score": "float32 or null: person detector confidence",
                    "vector": f"float32[{emb.get('dim')}], L2-normalised",
                },
                "metric": "inner product (= cosine, vectors are unit length); rank frames and "
                "crops together, as the eval does",
                "image_encoder": {**siglip, "backend": image_backend},
                "detector": {
                    "name": det_path.name,
                    "sha256": lib.sha256(det_path) if det_path.exists() else None,
                    "license": yolo_license,
                    "backend": f"{s.detector.backend} {s.detector.precision}",
                    "conf_threshold": s.detector.conf_threshold,
                    "input_size": s.detector.input_size,
                },
                "ingest": s.ingest.model_dump(),
                "mot17_index_saved": emb.get("mot17_index_saved"),
                "check": {
                    k: emb.get(k)
                    for k in ("max_abs_diff_vs_index", "norm_min", "norm_max", "vector_dtype")
                },
            },
            "text_encoder": {
                "dir": "text_encoder/",
                **{
                    k: text.get(k)
                    for k in (
                        "files",
                        "input",
                        "output",
                        "opset",
                        "tokenizer",
                        "parity",
                        "retrieval",
                        "cpu_latency",
                        "tolerance",
                        "token_ids_equal_eval_tokenizer",
                        "texts",
                        "source_onnx_sha256",
                    )
                },
                "model": siglip,
                "precision": "fp32",
                "preprocess": "lowercase the text, encode with tokenizer.json (it pads and "
                "truncates to 64 tokens itself), feed the int64 ids with no "
                "attention mask; the output is already L2-normalised",
            },
            "captions": {
                "file": "captions.jsonl",
                "columns": "video_id, frame_index, t, caption, truncated (hit max_tokens), error",
                "model": lib.hf_model_info(caps.get("model", self.args.vlm_model), hf_home, cards),
                **{k: caps.get(k) for k in ("prompt", "max_tokens", "image_max_side", "total")},
                "note": "Machine-written by a 4B VLM; can be wrong. Not checked by a person.",
            },
            "thumbnails": {
                "format": "JPEG",
                "max_side_px": lib.THUMB_MAX_SIDE,
                "quality": lib.THUMB_QUALITY,
                "naming": "videos/<id>/thumbs.tar member <frame_index:06d>.jpg",
            },
            "video_480p": {
                "codec": "H.264 (libx264, yuv420p, CRF 28, faststart)",
                "height": lib.VIDEO_HEIGHT,
                "audio": "none",
                "ffmpeg": (self.stats.read("videos") or {}).get("ffmpeg"),
            },
            "software": versions,
            "licensing": _LICENSING,
            "videos": videos,
        }

    def _report(self, manifest: dict[str, Any]) -> None:
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text(_report_md(manifest, self.stats.read("pack")))
        log.info("report: %s", self.report_path)


_LICENSING = (
    "Each video keeps its own licence (see videos[].license). Every file derived from a video "
    "(mp4, thumbnails, captions, embedding rows, geo result) is distributed under that video's "
    "licence: MOT17-derived content is CC BY-NC-SA 3.0 (non-commercial, share-alike), and "
    "content from the CC BY-SA 3.0 Commons video is share-alike. The SigLIP 2 text encoder and "
    "tokenizer keep the model's licence (text_encoder.model.license). The code that built the "
    "bundle is MIT (vidquery)."
)


def _bundle_readme(m: dict[str, Any]) -> str:
    te = m["text_encoder"]
    rows = "\n".join(
        f"| {v['video_id']} | [{v['source']}]({v['page']}) | {v['duration_s']:.0f} s | "
        f"[{v['license']}]({v['license_url']}) | {v['credit']} |"
        for v in m["videos"]
    )
    summ = m["summary"]
    counts = f"{summ['rows']} rows ({summ['frames']} frames, {summ['crops']} person crops)"
    onnx_file = te["files"][0] if te.get("files") else ""
    thumb_px = lib.THUMB_MAX_SIDE
    return f"""# vidquery library bundle

Precomputed search data for {m["summary"]["videos"]} videos, so a service can answer text queries
on a CPU: no GPU and no PyTorch needed. Built by `scripts/build_library.py` in vidquery
(commit {m["vidquery_commit"]}). `manifest.json` lists every file with its size and sha256.

## Layout

| Path | Contents |
|---|---|
| `embeddings.parquet` | {counts}: `video_id, t, frame_index, kind, box, det_score, vector` |
| `text_encoder/` | `{onnx_file}` (+ `.onnx.data`): FP32 SigLIP 2 text tower; `tokenizer.json` |
| `captions.jsonl` | one short VLM caption per sampled frame |
| `videos/<id>/video.mp4` | 480p H.264, no audio, same timing as the source |
| `videos/<id>/thumbs.tar` | `<frame_index:06d>.jpg` per sampled frame, max side {thumb_px} px |
| `videos/<id>/geo.json` | where the video was probably filmed (GeoCLIP estimate + VLM opinion) |

`frame_index` joins embedding rows, thumbnails and captions. `box` is x1, y1, x2, y2 as
fractions of the frame, so it works on the source, the 480p mp4 and the thumbnails alike.

## Query on a CPU

```python
import numpy as np, onnxruntime as ort, polars as pl
from tokenizers import Tokenizer

tok = Tokenizer.from_file("text_encoder/tokenizer.json")   # pads/truncates to 64 itself
sess = ort.InferenceSession("text_encoder/{lib.TEXT_ENCODER_NAME}.onnx",
                            providers=["CPUExecutionProvider"])
ids = np.array([tok.encode("a man pushing a stroller".lower()).ids], dtype=np.int64)
q = sess.run(None, {{"{te.get("input", {}).get("name", "input_ids")}": ids}})[0][0]  # unit vector

df = pl.read_parquet("embeddings.parquet")
scores = df["vector"].to_numpy() @ q              # cosine similarity
top = df.with_columns(score=scores).sort("score", descending=True).head(10)
```

Lowercase the text first, and pass no attention mask (SigLIP is trained that way). The vectors
load into any vector database as float32 arrays; use inner product or cosine.

## Licences and attribution

{m["licensing"]}

| Video | Source | Length | Licence | Credit |
|---|---|---|---|---|
{rows}

Changes from the originals: re-encoded at 480p H.264 (Commons videos without audio), JPEG
thumbnails, machine-written captions and embeddings. Captions come from a 4B VLM and may be
wrong.
"""


def _report_md(m: dict[str, Any], pack: dict[str, Any] | None) -> str:
    te = m["text_encoder"]
    lines = [
        "# Library bundle",
        "",
        f"{dt.date.today()}, job {m['slurm_job']}, vidquery {str(m['vidquery_commit'])[:7]}. "
        f"Built by `scripts/build_library.py` (`slurm/library.sbatch`); the bundle itself lives "
        "in `$SCRATCH/vidquery/library/` and is not committed.",
        "",
    ]
    if pack:
        lines += [
            f"Packed: `{pack['path']}`, **{lib.human_bytes(pack['bytes'])}** "
            f"({lib.human_bytes(pack['unpacked_bytes'])} unpacked), sha256 `{pack['sha256']}`.",
            "",
        ]
    groups: dict[str, int] = {}
    for f in m.get("files", []):
        p = f["path"]
        key = (
            "text encoder (ONNX + tokenizer)"
            if p.startswith("text_encoder/")
            else "480p mp4"
            if p.endswith(".mp4")
            else "thumbnails"
            if p.endswith(".tar")
            else "geo JSON"
            if p.endswith("geo.json")
            else p
        )
        groups[key] = groups.get(key, 0) + f["bytes"]
    lines += ["| Part | Size |", "|---|---|"]
    lines += [
        f"| {k} | {lib.human_bytes(v)} |" for k, v in sorted(groups.items(), key=lambda kv: -kv[1])
    ]
    lines += [
        "",
        f"{m['summary']['rows']} embedding rows: {m['summary']['frames']} frames and "
        f"{m['summary']['crops']} person crops; vectors are float32 × {m['embeddings']['dim']}. "
        "MOT17 rows are copied from the eval index (vectors identical: max abs diff "
        f"{m['embeddings']['check'].get('max_abs_diff_vs_index')}); Commons rows come from the "
        "same ingest config (TensorRT FP16 encoder and detector, 2 fps).",
        "",
        "| Video | Licence | Length | Frames | Crops | mp4 | Thumbs | Captions ok / truncated | "
        "Geo error |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for v in m["videos"]:
        cap = v.get("captions") or {}
        geo = v.get("geo") or {}
        err = geo.get("error_km")
        lines.append(
            f"| {v['video_id']} | {v['license']} | {v['duration_s']:.1f} s | "
            f"{v['embedding_rows'].get('frame', 0)} | {v['embedding_rows'].get('crop', 0)} | "
            f"{lib.human_bytes((v.get('video_480p') or {}).get('bytes', 0))} | "
            f"{lib.human_bytes((v.get('thumbnails') or {}).get('tar_bytes', 0))} | "
            f"{cap.get('captioned', '–')} / {cap.get('truncated', '–')} | "
            f"{'–' if err is None else f'{err:,.0f} km'} |"
        )
    lines += ["", "## Text encoder on the CPU", ""]
    opset = te.get("opset")
    if isinstance(opset, dict):  # older stats files
        opset = opset.get("ai.onnx")
    lines += [
        f"FP32 ONNX (opset {opset}), the same export as `results/parity.md`, run "
        f"with onnxruntime's CPU provider. {te.get('texts')} texts: the val GroOT queries plus "
        f"{len(EXTRA_QUERIES)} demo queries (the test split is not used). `tokenizer.json` "
        "alone reproduces the eval tokenizer's ids on all of them: "
        f"{'yes' if te.get('token_ids_equal_eval_tokenizer') else 'no'}.",
        "",
        "| Reference | min cosine | mean cosine | max abs | within fp32 tolerance |",
        "|---|---|---|---|---|",
    ]
    for name, p in (te.get("parity") or {}).items():
        lines.append(
            f"| {name} | {p['min_cosine']:.7f} | {p['mean_cosine']:.7f} | {p['max_abs']:.2e} | "
            f"{'yes' if p['passed'] else 'no'} |"
        )
    lines += [
        "",
        "| Retrieval check (top 10) | top-1 agreement | top-10 overlap |",
        "|---|---|---|",
    ]
    for name, r in (te.get("retrieval") or {}).items():
        lines.append(f"| {name} | {r['top1_agreement']:.3f} | {r['top10_overlap']:.3f} |")
    lat = te.get("cpu_latency") or {}
    lines += [
        "",
        f"Latency per query, batch 1, tokenization included ({lat.get('cpu_model')}; "
        f"peak RSS {lat.get('peak_rss_mb'):,.0f} MB for a process with onnxruntime, NumPy and "
        "OpenCV loaded):",
        "",
        "| Threads | p50 ms | p95 ms | load s |",
        "|---|---|---|---|",
    ]
    for th, r in (lat.get("threads") or {}).items():
        lines.append(f"| {th} | {r['p50_ms']} | {r['p95_ms']} | {r['load_s']} |")
    cap = m["captions"]
    tot = cap.get("total") or {}
    lines += [
        "",
        "## Captions",
        "",
        f"{cap['model'].get('name')} (revision {str(cap['model'].get('revision'))[:7]}), "
        f"thinking off, temperature 0, max {cap.get('max_tokens')} tokens. "
        f"{tot.get('captioned')}/{tot.get('frames')} frames captioned, {tot.get('truncated')} "
        f"truncated, {tot.get('errors')} errors; median {tot.get('words_median')} words.",
        "",
        f'Prompt: "{cap.get("prompt")}"',
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    args = _parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build = Build(args)
    for stage in STAGES:
        if stage in args.stages:
            log.info("== stage %s", stage)
            getattr(build, stage.replace("-", "_"))()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
