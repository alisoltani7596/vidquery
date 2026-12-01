from __future__ import annotations

import io
import json
import shutil
import tarfile
from pathlib import Path

import httpx
import numpy as np
import pytest

from vidquery import library as lib
from vidquery.config import Settings
from vidquery.pipeline import VidQuery
from vidquery.video import open_video


@pytest.fixture
def ingested(mock_settings: Settings, synthetic_video: Path) -> VidQuery:
    engine = VidQuery(mock_settings)
    engine.ingest(synthetic_video, video_id="synthetic")
    return engine


def test_embeddings_parquet_roundtrip(ingested: VidQuery, tmp_path: Path) -> None:
    pl = pytest.importorskip("polars")
    index = ingested.index
    assert index is not None
    recs, vecs = lib.export_records(index, ["synthetic"])
    assert len(recs) == len(index)
    assert [r.kind for r in recs[:1]] == ["frame"]
    entry = index.videos["synthetic"]
    df = lib.embeddings_frame(recs, vecs, {"synthetic": (entry.width, entry.height)})
    out = tmp_path / "embeddings.parquet"
    df.write_parquet(out)
    check = lib.check_embeddings(out, vecs)
    assert check["rows"] == len(recs)
    assert check["max_abs_diff_vs_index"] == 0.0
    back = pl.read_parquet(out)
    assert back.columns == [
        "id",
        "video_id",
        "t",
        "frame_index",
        "kind",
        "box",
        "det_score",
        "vector",
    ]
    frames = back.filter(pl.col("kind") == "frame")
    crops = back.filter(pl.col("kind") == "crop")
    assert frames["box"].null_count() == frames.height
    assert crops.height > 0 and crops["box"].null_count() == 0
    boxes = crops["box"].to_numpy()
    assert boxes.min() >= 0.0 and boxes.max() <= 1.0
    assert np.all(boxes[:, 2] > boxes[:, 0]) and np.all(boxes[:, 3] > boxes[:, 1])
    assert check["per_video"]["synthetic"] == {"frame": frames.height, "crop": crops.height}


def test_export_records_unknown_video(ingested: VidQuery) -> None:
    assert ingested.index is not None
    with pytest.raises(ValueError, match="not in the index"):
        lib.export_records(ingested.index, ["nope"])


def test_thumbnails_cover_sampled_frames(ingested: VidQuery, tmp_path: Path) -> None:
    index = ingested.index
    assert index is not None
    entry = index.videos["synthetic"]
    frames = sorted(r.frame_idx for r in index.records.values() if r.kind == "frame")
    out = tmp_path / "thumbs.tar"
    stats = lib.write_thumbnails(Path(entry.path), entry.sample_fps, frames, out, max_side=64)
    assert stats["thumbnails"] == len(frames)
    with tarfile.open(out) as tar:
        members = tar.getmembers()
        assert [m.name for m in members] == [lib.thumb_name(i) for i in frames]
        assert {m.uname for m in members} == {""} and {m.uid for m in members} == {0}
        data = tar.extractfile(members[0])
        assert data is not None
        from PIL import Image

        img = Image.open(io.BytesIO(data.read()))
        assert img.format == "JPEG" and max(img.size) <= 64
    with pytest.raises(ValueError, match="differ from the index"):
        lib.write_thumbnails(Path(entry.path), entry.sample_fps, frames[:-1], tmp_path / "x.tar")


def test_sanitize_strips_local_paths() -> None:
    obj = {
        "video": "/scratch/someone/vidquery/data/geo_demo/tokyo.ogv",
        "nested": [{"p": "see /home/someone/x/y.json for details"}],
        "n": 3,
        "url": "https://commons.wikimedia.org/wiki/File:X.ogv",
    }
    out = lib.sanitize(obj)
    assert out["video"] == "tokyo.ogv"
    assert out["nested"][0]["p"] == "see y.json for details"
    assert out["url"] == obj["url"] and out["n"] == 3


def test_geo_entry_scores_known_location() -> None:
    video = lib.BundleVideo(
        video_id="v",
        path=Path("/scratch/u/v.webm"),
        source="Wikimedia Commons",
        title="t",
        page="p",
        license="CC BY 4.0",
        license_url="u",
        credit="c",
        changes="x",
        location="Somewhere",
        lat=35.66,
        lon=139.70,
    )
    result = {
        "video": "/scratch/u/v.webm",
        "estimate": {"lat": 35.7, "lon": 139.7, "radius_km": 30.0},
    }
    entry = lib.geo_entry(video, result, "test")
    assert entry["result"]["video"] == "v.webm"
    assert 0 < entry["error_km"] < 10 and entry["inside_radius"] is True
    unknown = lib.geo_entry(
        lib.BundleVideo(**{**video.public(), "path": video.path, "lat": None, "lon": None}),
        result,
        "test",
    )
    assert unknown["ground_truth"] is None and "error_km" not in unknown


def test_captioner_request_and_truncation(synthetic_video: Path) -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        finish = "length" if len(seen) == 2 else "stop"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": ' "Two people walk  across a square." '},
                        "finish_reason": finish,
                    }
                ]
            },
        )

    client = httpx.Client(base_url="http://vlm/v1", transport=httpx.MockTransport(handler))
    cap = lib.Captioner("http://vlm/v1", "m", client=client, concurrency=1)
    with open_video(synthetic_video) as src:
        frames = [(f.frame_idx, f.timestamp, f.image) for f in src.iter_frames(1.0)][:3]
    rows = cap.caption_frames("synthetic", frames)
    assert [r["frame_index"] for r in rows] == [f[0] for f in frames]
    assert rows[0]["caption"] == "Two people walk across a square."
    assert [r["truncated"] for r in rows] == [False, True, False]
    body = seen[0]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg")
    stats = lib.caption_stats(rows)
    assert stats == {
        "frames": 3,
        "captioned": 3,
        "truncated": 1,
        "errors": 0,
        "words_median": 6,
        "words_max": 6,
    }


def test_captioner_reports_errors() -> None:
    client = httpx.Client(
        base_url="http://vlm/v1", transport=httpx.MockTransport(lambda r: httpx.Response(500))
    )
    cap = lib.Captioner("http://vlm/v1", "m", client=client)
    text, finish, error = cap.caption({"model": "m"})
    assert text is None and finish is None and error and "HTTPStatusError" in error


def test_copy_onnx_renamed(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    w = np.arange(12, dtype=np.float32).reshape(3, 4)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["b", 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["b", 4])],
        [numpy_helper.from_array(w, "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    onnx.save_model(
        model,
        str(src_dir / "orig.onnx"),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="orig.onnx.data",
        size_threshold=0,
    )
    files = lib.copy_onnx_renamed(src_dir / "orig.onnx", tmp_path / "out", "renamed")
    assert [f.name for f in files] == ["renamed.onnx", "renamed.onnx.data"]
    shutil.rmtree(src_dir)  # the copy must not depend on the source files
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(files[0]), opts, providers=["CPUExecutionProvider"])
    x = np.ones((2, 3), dtype=np.float32)
    np.testing.assert_allclose(sess.run(None, {"x": x})[0], x @ w)


def test_top_k_and_agreement() -> None:
    vecs = np.eye(5, dtype=np.float32)
    q = np.array([[0.1, 0.9, 0.0, 0.5, 0.0], [1.0, 0.0, 0.2, 0.0, 0.0]], dtype=np.float32)
    top = lib.top_k(q, vecs, 2)
    assert top.tolist() == [[1, 3], [0, 2]]
    agree = lib.agreement(top, np.array([[1, 0], [2, 0]]))
    assert agree == {"top1_agreement": 0.5, "top2_overlap": 0.75}


def test_file_entries_and_pack(tmp_path: Path) -> None:
    bundle = tmp_path / "lib" / lib.BUNDLE_NAME
    (bundle / "videos" / "a").mkdir(parents=True)
    (bundle / "videos" / "a" / "geo.json").write_text("{}")
    (bundle / "manifest.json").write_text("{}")
    entries = lib.file_entries(bundle)
    assert [e["path"] for e in entries] == ["videos/a/geo.json"]
    assert entries[0]["bytes"] == 2 and len(entries[0]["sha256"]) == 64
    zstd = shutil.which("zstd")
    if zstd is None:
        pytest.skip("zstd binary not available")
    info = lib.pack(bundle, tmp_path / "lib" / "b.tar.zst", zstd, level=1)
    assert info["bytes"] > 0


def test_transcode_keeps_duration(synthetic_video: Path, tmp_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg not available")
    out = tmp_path / "v.mp4"
    lib.transcode(ffmpeg, synthetic_video, out, height=120)
    with open_video(synthetic_video) as src:
        duration = src.info.duration
    check = lib.video_check(out, duration)
    assert check["height"] == 120 and check["duration_diff_s"] <= lib.MAX_DURATION_DIFF_S
