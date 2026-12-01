"""SigLIP 2 text encoder on the CPU: tokenizer.json + ONNX Runtime, loaded from local disk or
downloaded from GCS at startup (never baked into the image)."""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vidquery.service import storage

log = logging.getLogger(__name__)


def _model_file(text_dir: Path) -> Path:
    for name in ("model.onnx", "siglip2-text-fp32.onnx"):
        if (text_dir / name).exists():
            return text_dir / name
    models = sorted(text_dir.glob("*.onnx"))
    if len(models) != 1:
        raise FileNotFoundError(f"Expected one .onnx model in {text_dir}, found {models}")
    return models[0]


class OnnxTextEncoder:
    """Text -> unit vector. Lowercases, tokenizes with the bundle's tokenizer.json (it pads and
    truncates itself) and feeds int64 ids, as the bundle manifest specifies."""

    def __init__(self, text_dir: Path, threads: int | None = None) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        t0 = time.perf_counter()
        self.tokenizer = Tokenizer.from_file(str(text_dir / "tokenizer.json"))
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = threads or len(os.sched_getaffinity(0))
        opts.inter_op_num_threads = 1
        self.model_path = _model_file(text_dir)
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.load_s = round(time.perf_counter() - t0, 2)
        meta = text_dir / "variant.json"
        self.variant: dict[str, Any] = json.loads(meta.read_text()) if meta.exists() else {}
        self.size_bytes = sum(f.stat().st_size for f in text_dir.iterdir() if f.is_file())

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        enc = self.tokenizer.encode_batch([t.lower() for t in texts])
        ids = np.asarray([e.ids for e in enc], dtype=np.int64)
        out = np.asarray(self.session.run(None, {self.input_name: ids})[0], dtype=np.float32)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def load_text_encoder(
    uri: str, cache_dir: str, threads: int | None = None
) -> tuple[OnnxTextEncoder, dict[str, Any]]:
    """Download (if gs://) and load. Returns the encoder and startup timings for /health."""
    path, fetch = storage.local_dir(uri, cache_dir)
    enc = OnnxTextEncoder(path, threads)
    info = {
        "uri": uri,
        "variant": enc.variant.get("variant", enc.model_path.stem),
        "size_mb": round(enc.size_bytes / 1e6, 1),
        "download_s": fetch["download_s"],
        "load_s": enc.load_s,
    }
    log.info("text encoder ready: %s", info)
    return enc, info
