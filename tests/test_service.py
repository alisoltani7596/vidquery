"""The CPU demo service on a tiny fake bundle: vector stores, search, geo, media, guardrails."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("prometheus_client")
pytest.importorskip("opentelemetry")
pytest.importorskip("tokenizers")
pytest.importorskip("polars")
pytest.importorskip("pyarrow")

from fastapi.testclient import TestClient

from service_bundle import QUERIES, make_bundle
from vidquery.config import Settings
from vidquery.service.app import build_components, create_app
from vidquery.service.guard import DailyCap, RateLimiter, client_ip
from vidquery.service.settings import ServiceSettings
from vidquery.service.telemetry import JsonFormatter
from vidquery.service.vectorstore import InMemoryStore, read_parquet


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("bundle")
    tiny = Settings.model_validate(
        {
            "device": "cpu",
            "artifacts_dir": str(root.parent / "artifacts"),
            "detector": {"model": "tiny"},
            "encoder": {"model": "tiny"},
        }
    )
    return make_bundle(root / "library", tiny)


def settings_for(bundle: Path, **kw: object) -> ServiceSettings:
    return ServiceSettings.model_validate(
        {"library_uri": str(bundle), "log_json": False, "threads": 1, **kw}
    )


@pytest.fixture(scope="module")
def client(bundle: Path) -> TestClient:
    s = settings_for(bundle)
    app = create_app(s, build_components(s))
    with TestClient(app) as c:
        yield c  # type: ignore[misc]


def test_search_finds_planted_segments(client: TestClient) -> None:
    for query, (vid, t0, t1) in QUERIES.items():
        r = client.get("/search", params={"q": query})
        assert r.status_code == 200, r.text
        body = r.json()
        top = body["segments"][0]
        assert top["video_id"] == vid
        assert top["start"] <= t0 + 0.3 and top["end"] >= t1 - 0.3
        assert top["clip_url"].startswith(f"/media/videos/{vid}.mp4#t=")
        assert top["thumbnail_url"].endswith(f"{top['best_frame_index']:06d}.jpg")
        assert top["boxes"] and all(len(b["box"]) == 4 for b in top["boxes"])
        assert top["caption"].startswith(vid) and top["license"] == "CC BY 4.0"
        assert set(body["timings_ms"]) == {"encode_text", "vector_search", "merge", "track"}
        # One box per sampled frame of the planted person (2 fps), in time order, inside the
        # segment, never a random crop in the same place.
        assert [b["t"] for b in top["boxes"]] == [
            t / 2 for t in range(int(t0 * 2), int(t1 * 2) + 1)
        ]
        assert all(top["start"] <= b["t"] <= top["end"] and b["score"] > 0.9 for b in top["boxes"])
    r = client.get("/search", params={"q": "red jacket", "video_id": "vid-b"})
    assert all(s["video_id"] == "vid-b" for s in r.json()["segments"])
    assert client.get("/search", params={"q": "x", "video_id": "nope"}).status_code == 404
    assert client.get("/search", params={"q": "a" * 400}).status_code == 422


def test_score_floor_returns_nothing_rather_than_the_nearest_rows(bundle: Path) -> None:
    s = settings_for(bundle, min_score=1.5)  # above any cosine
    with TestClient(create_app(s, build_components(s))) as c:
        body = c.get("/search", params={"q": "red jacket"}).json()
    assert body["segments"] == [] and body["min_score"] == 1.5
    assert 0.9 < body["best_score"] <= 1.0  # how close it came, for the empty-state message


def test_health_videos_locate_media_metrics(client: TestClient) -> None:
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["videos"] == 2
    assert h["startup"]["store"] == {"backend": "faiss", "rows": 64, "crops": 32}
    assert h["startup"]["text_encoder"]["load_s"] >= 0
    vids = client.get("/videos").json()
    assert [v["video_id"] for v in vids] == ["vid-a", "vid-b"]
    assert vids[0]["has_geo"] and not vids[1]["has_geo"]
    loc = client.get("/locate/vid-a").json()
    assert loc["result"]["estimate"]["radius_km"] == 31.0 and loc["map_url"] == "/locate/vid-a/map"
    page = client.get("/locate/vid-a/map")
    assert page.status_code == 200 and "L.circle" in page.text
    assert client.get("/locate/vid-b").status_code == 404
    assert client.get("/locate/nope").status_code == 404
    thumb = client.get("/media/thumbs/vid-a/000010.jpg")
    assert thumb.status_code == 200 and thumb.content[:2] == b"\xff\xd8"
    video = client.get("/media/videos/vid-a.mp4")
    assert video.status_code == 200 and len(video.content) > 1000
    m = client.get("/metrics").text
    assert "vq_http_requests_total" in m and 'route="/search"' in m


def test_guardrails(bundle: Path) -> None:
    s = settings_for(bundle, rate_limit_search_per_min=2, max_body_bytes=100)
    app = create_app(s, build_components(s))
    with TestClient(app) as c:
        codes = [c.get("/search", params={"q": "dog"}).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        r = c.get("/search", params={"q": "dog"}, headers={"x-forwarded-for": "9.9.9.9"})
        assert r.status_code == 200  # another client has its own bucket
        big = c.post("/agent", content=b"x" * 500, headers={"content-type": "application/json"})
        assert big.status_code == 413


def test_lancedb_matches_faiss(bundle: Path, tmp_path: Path) -> None:
    pytest.importorskip("lancedb")
    from vidquery.service.vectorstore import LanceStore, build_lance

    rows, vectors = read_parquet(bundle / "embeddings.parquet")
    mem = InMemoryStore(rows, vectors)
    assert build_lance(bundle / "embeddings.parquet", str(tmp_path / "ldb")) == len(rows)
    lance = LanceStore(str(tmp_path / "ldb"))
    assert len(lance) == len(mem) == 64
    rng = np.random.default_rng(1)
    for _ in range(5):
        q = rng.normal(size=vectors.shape[1]).astype(np.float32)
        q /= np.linalg.norm(q)
        a, b = mem.search(q, 10), lance.search(q, 10)
        assert [r.id for r, _ in a] == [r.id for r, _ in b]
        assert np.allclose([s for _, s in a], [s for _, s in b], atol=1e-5)
        filt = lance.search(q, 5, ["vid-b"])
        assert filt and all(r.video_id == "vid-b" for r, _ in filt)
        assert [r.id for r, _ in filt] == [r.id for r, _ in mem.search(q, 5, ["vid-b"])]
    with pytest.raises(ValueError):
        lance.search(q, 5, ["x'; drop table"])
    # Both stores hand over the same person crops (with vectors) for the tracker.
    (mr, mv), (lr, lv) = mem.crops(), lance.crops()
    assert len(mr) == len(lr) == 32 and all(r.kind == "crop" for r in lr)
    order = np.argsort([r.id for r in lr])
    assert [r.id for r in mr] == [lr[i].id for i in order]
    assert np.allclose(mv, lv[order], atol=1e-6)
    s = settings_for(bundle, vector_backend="lancedb", lancedb_uri=str(tmp_path / "ldb"))
    with TestClient(create_app(s, build_components(s))) as c:
        top = c.get("/search", params={"q": "red jacket"}).json()["segments"][0]
        assert top["video_id"] == "vid-a"
        assert c.get("/health").json()["startup"]["store"]["backend"] == "lancedb"


def test_lancedb_gcs_is_queried_from_a_local_copy(
    bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("lancedb")
    from vidquery.service import storage, vectorstore

    build_ok = vectorstore.build_lance(bundle / "embeddings.parquet", str(tmp_path / "remote"))
    assert build_ok == 64
    copied: list[tuple[str, Path]] = []

    def fake_local_dir(uri: str, cache_dir: str | Path) -> tuple[Path, dict[str, float]]:
        copied.append((uri, Path(cache_dir)))  # stands in for the GCS download
        return tmp_path / "remote", {"download_s": 0.0, "bytes": 1.0}

    monkeypatch.setattr(storage, "local_dir", fake_local_dir)
    store = vectorstore.open_store(
        "lancedb", None, "gs://lib/lancedb/", local_copy_dir=tmp_path / "cache"
    )
    assert copied == [("gs://lib/lancedb", tmp_path / "cache")]
    assert isinstance(store, vectorstore.LanceStore) and len(store) == 64
    assert store.uri == str(tmp_path / "remote")


def test_query_embeddings_are_cached(bundle: Path) -> None:
    s = settings_for(bundle)
    comps = build_components(s)
    engine = comps.engine
    calls: list[list[str]] = []
    real = engine.encoder.encode

    def counting(texts: list[str]) -> np.ndarray:
        calls.append(list(texts))
        return real(texts)

    engine.encoder.encode = counting  # type: ignore[method-assign]
    a = engine.search("red jacket")
    b = engine.search("red jacket")
    assert calls == [["red jacket"]]  # the second search reused the embedding
    assert [x.video_id for x in a.segments] == [x.video_id for x in b.segments]
    with pytest.raises(ValueError):
        engine.encode("red jacket")[0] = 1.0  # shared, so read-only


def test_rate_limiter_daily_cap_and_logs() -> None:
    rl = RateLimiter(per_minute=60, burst=2)
    assert rl.check("a", now=0.0) == 0.0 and rl.check("a", now=0.0) == 0.0
    assert rl.check("a", now=0.0) == pytest.approx(1.0)
    assert rl.check("a", now=1.0) == 0.0  # one token refilled after a second
    assert client_ip("1.2.3.4, 10.0.0.1", "10.0.0.2") == "1.2.3.4"
    assert client_ip(None, "10.0.0.2") == "10.0.0.2"
    cap = DailyCap(2)
    assert cap.take() == (True, 1) and cap.take() == (True, 2) and cap.take() == (False, 2)
    rec = logging.LogRecord("x", logging.INFO, __file__, 1, "hello %s", ("you",), None)
    rec.json_fields = {"event": "request", "latency_ms": 3.0}
    entry = json.loads(JsonFormatter().format(rec))
    assert entry["severity"] == "INFO" and entry["message"] == "hello you"
    assert entry["event"] == "request" and entry["latency_ms"] == 3.0


def test_publish_library(bundle: Path, tmp_path: Path) -> None:
    pytest.importorskip("lancedb")
    import importlib.util
    import sys

    script = Path(__file__).resolve().parents[1] / "scripts" / "publish_library.py"
    spec = importlib.util.spec_from_file_location("publish_library", script)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["publish_library"] = mod
    spec.loader.exec_module(mod)
    summary = mod.publish(bundle, tmp_path / "out")
    assert summary["lance_rows"] == 64
    assert (tmp_path / "out" / "media" / "videos" / "vid-a.mp4").exists()
    thumbs = sorted((tmp_path / "out" / "media" / "thumbs" / "vid-b").glob("*.jpg"))
    assert len(thumbs) == 16 and thumbs[0].name == "000000.jpg"
    assert not list((tmp_path / "out" / "media").rglob("*.parquet"))  # media tree is media only


def test_index_page(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "/agent/stream" in r.text and "Model warming up" in r.text
    assert "Responsible use" in r.text
    assert r.headers["x-content-type-options"] == "nosniff"
