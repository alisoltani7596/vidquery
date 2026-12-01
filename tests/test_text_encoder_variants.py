"""scripts/text_encoder_variants.py on the tiny text encoder: build INT8/FP16 variants, measure
them in child processes and pick the smallest one whose top-10 hits match FP32."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from vidquery.config import Settings
from vidquery.export.onnx_export import export_component

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "text_encoder_variants.py"
spec = importlib.util.spec_from_file_location("text_encoder_variants", SCRIPT)
assert spec and spec.loader
tev = importlib.util.module_from_spec(spec)
sys.modules["text_encoder_variants"] = tev
spec.loader.exec_module(tev)


@pytest.fixture
def bundle(tiny_settings: Settings, tmp_path: Path) -> Path:
    """A bundle-like dir: text_encoder/ (tiny ONNX + word-level tokenizer), embeddings.parquet
    with random unit vectors, and a queries file with val and test rows."""
    pl = pytest.importorskip("polars")
    from tokenizers import Tokenizer, models, pre_tokenizers

    onnx_path = export_component(tiny_settings, "text_encoder", exporter="torchscript")
    text_dir = tmp_path / "text_encoder"
    text_dir.mkdir()
    shutil.copyfile(onnx_path, text_dir / "siglip2-text-fp32.onnx")
    words = [
        "a",
        "man",
        "woman",
        "in",
        "red",
        "blue",
        "black",
        "jacket",
        "shirt",
        "walking",
        "person",
        "with",
        "backpack",
    ]
    vocab = {"<pad>": 0, "<unk>": 1, **{w: i + 2 for i, w in enumerate(words)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()  # type: ignore[assignment]
    tok.enable_truncation(max_length=16)
    tok.enable_padding(length=16, pad_id=0, pad_token="<pad>")
    tok.save(str(text_dir / "tokenizer.json"))
    rng = np.random.default_rng(0)
    vec = rng.normal(size=(200, 32)).astype(np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    pl.DataFrame([pl.Series("vector", vec, dtype=pl.Array(pl.Float32, 32))]).write_parquet(
        tmp_path / "embeddings.parquet"
    )
    queries = ["a man in red", "woman with backpack", "person in blue jacket", "black shirt"]
    with open(tmp_path / "queries.jsonl", "w") as fh:
        for i, q in enumerate(queries):
            fh.write(json.dumps({"query": q, "split": "test" if i == 3 else "val"}) + "\n")
    return tmp_path


def test_build_compare_and_choose(bundle: Path) -> None:
    variants = ["fp32", "int8", "int8-matmul"]
    if importlib.util.find_spec("onnxconverter_common") is not None:
        variants.append("fp16")
    out = bundle / "variants"
    assert (
        tev.main(
            [
                "build",
                "--text-dir",
                str(bundle / "text_encoder"),
                "--out",
                str(out),
                "--variants",
                *variants,
            ]
        )
        == 0
    )
    for name in variants:
        assert (out / name / "model.onnx").exists() and (out / name / "tokenizer.json").exists()
    report = bundle / "report.json"
    md = bundle / "report.md"
    code = tev.main(
        [
            "compare",
            "--variants",
            str(out),
            "--embeddings",
            str(bundle / "embeddings.parquet"),
            "--queries",
            str(bundle / "queries.jsonl"),
            "--split",
            "val",
            "--n",
            "3",
            "--threads",
            "1",
            "--md",
            str(md),
            "--json",
            str(report),
        ]
    )
    assert code == 0
    data = json.loads(report.read_text())
    assert data["meta"]["queries"] == 3  # val only; the test query is never used
    rows = data["rows"]
    assert set(rows) == set(variants)
    assert rows["fp32"]["topk_overlap"] == 1.0 and rows["fp32"]["min_cosine"] > 0.9999
    assert all(r["peak_rss_mb"] > 0 and r["load_s"] >= 0 for r in rows.values())
    passing = [n for n, r in rows.items() if r["topk_overlap"] >= 0.95]
    assert data["winner"] == min(passing, key=lambda n: rows[n]["size_bytes"])
    assert "passes" in md.read_text() and f"**{data['winner']}**" in md.read_text()


def test_choose_falls_back_to_fp32() -> None:
    rows = {
        "fp32": {"topk_overlap": 1.0, "size_bytes": 100},
        "int8": {"topk_overlap": 0.80, "size_bytes": 25},
        "fp16": {"topk_overlap": 0.96, "size_bytes": 50},
    }
    assert tev.choose(rows, 0.95) == "fp16"
    rows["fp16"]["topk_overlap"] = 0.9
    assert tev.choose(rows, 0.95) == "fp32"


def test_agreement_and_queries(tmp_path: Path) -> None:
    ref = np.array([[1, 2, 3], [4, 5, 6]])
    out = np.array([[1, 3, 9], [7, 8, 9]])
    a = tev.agreement(ref, out)
    assert a["top1_agreement"] == 0.5 and a["topk_overlap"] == pytest.approx(1 / 3)
    q = tmp_path / "q.jsonl"
    q.write_text('{"query": "x", "split": "val"}\n# c\n{"query": "y", "split": "test"}\n')
    assert tev.load_queries(q, "val") == ["x"]
    with pytest.raises(SystemExit):
        tev.load_queries(q, "train")


def test_large_models_are_saved_with_external_data(
    tiny_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import onnx
    import onnxruntime as ort

    model = onnx.load(str(export_component(tiny_settings, "text_encoder", exporter="torchscript")))
    assert not tev.too_big_for_protobuf(model)
    assert tev.too_big_for_protobuf(model, limit=1000)  # the initializer bytes alone exceed it

    class Huge:
        graph = model.graph

        def ByteSize(self) -> int:
            raise RuntimeError("Failed to serialize proto")  # protobuf's > 2 GB behaviour

    assert tev.too_big_for_protobuf(Huge(), limit=10**12)

    monkeypatch.setattr(tev, "too_big_for_protobuf", lambda m, limit=0: True)
    out = tmp_path / "big" / "model.onnx"
    tev.save_model(model, out)
    assert (tmp_path / "big" / "model.onnx.data").exists()
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    assert sess.get_inputs()[0].name
