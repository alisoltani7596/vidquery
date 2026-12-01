#!/usr/bin/env python
"""Shrink the library's SigLIP 2 text encoder for the CPU api, and pick the smallest variant
that still retrieves what the full model retrieves.

    # 1. Build variants next to each other (fp32 copy, dynamic INT8, INT8 MatMul-only, FP16)
    python scripts/text_encoder_variants.py build --text-dir library/text_encoder --out variants
    # 2. Measure each in a fresh process and compare top-10 hits on the VAL queries
    python scripts/text_encoder_variants.py compare --variants variants \
        --embeddings library/embeddings.parquet --queries data/mot17_groot_queries.jsonl \
        --split val --md results/text-encoder.md --json results/text-encoder.json

A variant passes when its top-10 hits over every library row (exact inner product, frames and
crops) overlap the FP32 model's on at least ``--threshold`` (0.95) of hits, averaged over the
queries. Only the val split is used; the test split is never touched. The winner is the
smallest passing variant on disk. Each variant is measured in its own process (onnxruntime,
tokenizers and NumPy only), so ``peak RSS`` is the model plus the runtime, not the whole api.

Only onnx, onnxruntime, tokenizers, numpy and polars are needed (onnxconverter-common for FP16).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

MODEL_FILE = "model.onnx"
TOKENIZER = "tokenizer.json"
VARIANTS = ("fp32", "int8", "int8-matmul", "fp16")


# ------------------------------------------------------------------------------- helpers
def find_model(text_dir: Path) -> Path:
    models = sorted(p for p in text_dir.glob("*.onnx"))
    if len(models) != 1:
        raise SystemExit(f"Expected one .onnx in {text_dir}, found {[m.name for m in models]}")
    return models[0]


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.iterdir() if f.is_file())


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.2f} TB"


def too_big_for_protobuf(model: Any, limit: int = 2_000_000_000) -> bool:
    """True when the model cannot be serialised as one protobuf. ``ByteSize()`` itself raises
    for messages over 2 GB, so count the initializers' bytes first."""
    raw = sum(len(t.raw_data) for t in model.graph.initializer)
    if raw >= limit * 0.9:
        return True
    try:
        return bool(model.ByteSize() >= limit)
    except Exception:  # google.protobuf.message.EncodeError for > 2 GB messages
        return True


def save_model(model: Any, path: Path) -> None:
    """Save as one file when it fits in a protobuf (< 2 GB), else with one external data file."""
    import onnx

    path.parent.mkdir(parents=True, exist_ok=True)
    if not too_big_for_protobuf(model):
        onnx.save_model(model, str(path))
    else:
        onnx.save_model(
            model,
            str(path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=path.name + ".data",
        )


# --------------------------------------------------------------------------------- build
def build_fp32(src: Path, out: Path) -> dict[str, Any]:
    """Copy the reference model under the common file name (data file renamed with it)."""
    import onnx

    model = onnx.load(str(src), load_external_data=True)
    save_model(model, out / MODEL_FILE)
    return {}


def build_int8(src: Path, out: Path, ops: list[str]) -> dict[str, Any]:
    """ONNX Runtime dynamic quantization: INT8 weights, activations quantized on the fly."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(src),
        model_output=str(out / MODEL_FILE),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=ops,
        per_channel=True,
        use_external_data_format=True,
        extra_options={"MatMulConstBOnly": True},
    )
    # Repack: a < 2 GB result goes back into a single file.
    import onnx

    model = onnx.load(str(out / MODEL_FILE), load_external_data=True)
    for f in out.glob("*"):
        f.unlink()
    save_model(model, out / MODEL_FILE)
    return {"op_types": ops, "per_channel": True}


_MISSING_KERNEL = re.compile(r"Could not find an implementation for (\w+)\(")


def build_fp16(src: Path, out: Path, max_retries: int = 8) -> dict[str, Any]:
    """FP16 weights and compute, inputs/outputs kept FP32. Ops the CPU provider has no FP16
    kernel for are kept in FP32 (found by trying to load the model, one op type at a time)."""
    import onnx
    import onnxruntime as ort
    from onnxconverter_common import float16

    blocked: list[str] = []
    for _ in range(max_retries + 1):
        model = onnx.load(str(src), load_external_data=True)
        model16 = float16.convert_float_to_float16(
            model,
            keep_io_types=True,
            disable_shape_infer=True,
            op_block_list=list(float16.DEFAULT_OP_BLOCK_LIST) + blocked,
        )
        if out.exists():
            shutil.rmtree(out)
        save_model(model16, out / MODEL_FILE)
        del model, model16
        try:
            ort.InferenceSession(str(out / MODEL_FILE), providers=["CPUExecutionProvider"])
            return {"kept_fp32_ops": blocked}
        except Exception as exc:  # onnxruntime raises a plain RuntimeError/Fail here
            match = _MISSING_KERNEL.search(str(exc))
            if not match or match.group(1) in blocked:
                raise
            blocked.append(match.group(1))
    raise RuntimeError(f"FP16 model still not loadable after keeping {blocked} in FP32")


def cmd_build(args: argparse.Namespace) -> int:
    src = find_model(args.text_dir)
    tokenizer = args.text_dir / TOKENIZER
    if not tokenizer.exists():
        raise SystemExit(f"No {TOKENIZER} in {args.text_dir}")
    info: dict[str, Any] = {}
    for name in args.variants:
        out = args.out / name
        t0 = time.perf_counter()
        if name == "fp32":
            extra = build_fp32(src, out)
        elif name == "int8":
            extra = build_int8(src, out, ["MatMul", "Gather"])
        elif name == "int8-matmul":
            extra = build_int8(src, out, ["MatMul"])
        elif name == "fp16":
            extra = build_fp16(src, out)
        else:
            raise SystemExit(f"Unknown variant {name}")
        shutil.copyfile(tokenizer, out / TOKENIZER)
        meta = {"variant": name, "source": src.name, "build_s": round(time.perf_counter() - t0, 1)}
        meta.update(extra)
        (out / "variant.json").write_text(json.dumps(meta, indent=2))
        info[name] = meta
        print(f"built {name}: {human(dir_size(out))} in {meta['build_s']} s", flush=True)
    return 0


# ------------------------------------------------------------------------------- measure
def cmd_measure(args: argparse.Namespace) -> int:
    """Child process: load one variant, encode the queries, time batch-1 queries. JSON out."""
    import resource

    import onnxruntime as ort
    from tokenizers import Tokenizer

    texts = json.loads(Path(args.texts).read_text())
    variant = Path(args.variant)
    tokenizer = Tokenizer.from_file(str(variant / TOKENIZER))

    def session(threads: int) -> ort.InferenceSession:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        return ort.InferenceSession(
            str(variant / MODEL_FILE), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def encode(sess: ort.InferenceSession, batch: list[str]) -> np.ndarray:
        ids = np.asarray([e.ids for e in tokenizer.encode_batch([t.lower() for t in batch])])
        out = np.asarray(sess.run(None, {sess.get_inputs()[0].name: ids.astype(np.int64)})[0])
        out = out.astype(np.float32)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)

    result: dict[str, Any] = {"threads": {}}
    vectors = None
    for th in args.threads:
        t0 = time.perf_counter()
        sess = session(th)
        load_s = time.perf_counter() - t0
        if vectors is None:
            vectors = np.concatenate(
                [encode(sess, texts[i : i + 16]) for i in range(0, len(texts), 16)]
            )
            result["load_s"] = round(load_s, 2)
        for i in range(args.warmup):
            encode(sess, [texts[i % len(texts)]])
        times = []
        for i in range(args.n):
            t0 = time.perf_counter()
            encode(sess, [texts[i % len(texts)]])
            times.append((time.perf_counter() - t0) * 1000)
        times.sort()
        result["threads"][str(th)] = {
            "load_s": round(load_s, 2),
            "p50_ms": round(times[len(times) // 2], 1),
            "p95_ms": round(times[min(len(times) - 1, int(0.95 * len(times)))], 1),
        }
        del sess
    assert vectors is not None
    np.save(args.vectors_out, vectors)
    result["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    print(json.dumps(result))
    return 0


# ------------------------------------------------------------------------------- compare
def load_queries(path: Path, split: str) -> list[str]:
    texts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        row = json.loads(line)
        if row.get("split") == split:
            texts.append(row["query"])
    if not texts:
        raise SystemExit(f"No queries with split={split!r} in {path}")
    return texts


def load_vectors(path: Path) -> np.ndarray:
    import polars as pl

    vec = pl.read_parquet(path, columns=["vector"])["vector"].to_numpy()
    return np.ascontiguousarray(vec, dtype=np.float32)


def top_k(queries: np.ndarray, vectors: np.ndarray, k: int) -> np.ndarray:
    scores = queries @ vectors.T
    part = np.argpartition(-scores, min(k, scores.shape[1] - 1), axis=1)[:, :k]
    order = np.take_along_axis(scores, part, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(part, order, axis=1)


def agreement(ref: np.ndarray, out: np.ndarray) -> dict[str, float]:
    k = ref.shape[1]
    overlap = [len(set(a) & set(b)) / k for a, b in zip(ref.tolist(), out.tolist(), strict=True)]
    return {
        "top1_agreement": float(np.mean(ref[:, 0] == out[:, 0])),
        "topk_overlap": float(np.mean(overlap)),
        "topk_overlap_min": float(np.min(overlap)),
    }


def choose(rows: dict[str, dict[str, Any]], threshold: float) -> str:
    passing = [name for name, r in rows.items() if r["topk_overlap"] >= threshold]
    if "fp32" not in passing:
        passing.append("fp32")
    return min(passing, key=lambda n: rows[n]["size_bytes"])


def markdown(rows: dict[str, dict[str, Any]], winner: str, meta: dict[str, Any]) -> str:
    threads = meta["threads"]
    head = ["variant", "size", "peak RSS", "load s"]
    head += [f"p50/p95 ms ({t} thr)" for t in threads]
    head += ["top-1 agree", f"top-{meta['k']} overlap (min)", "min cosine", "passes"]
    lines = [
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    for name, r in rows.items():
        cells = [
            f"**{name}**" if name == winner else name,
            human(r["size_bytes"]),
            f"{r['peak_rss_mb']:,} MB",
            f"{r['load_s']:.2f}",
        ]
        cells += [
            f"{r['threads'][str(t)]['p50_ms']:.1f} / {r['threads'][str(t)]['p95_ms']:.1f}"
            for t in threads
        ]
        cells += [
            f"{r['top1_agreement']:.3f}",
            f"{r['topk_overlap']:.3f} ({r['topk_overlap_min']:.1f})",
            f"{r['min_cosine']:.4f}",
            "yes" if r["topk_overlap"] >= meta["threshold"] else "no",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    notes = [
        "",
        f"{meta['queries']} val queries (split `{meta['split']}`; the test split is not used), "
        f"top-{meta['k']} exact inner-product hits over all {meta['rows']} library rows. A variant "
        f"passes at mean top-{meta['k']} overlap >= {meta['threshold']} with FP32; the winner "
        "(bold) is the smallest passing variant on disk.",
        "Peak RSS: a fresh process with onnxruntime, tokenizers and NumPy only. Load s: "
        "InferenceSession creation from local disk (the GCS download comes on top; it is measured "
        "on Cloud Run).",
        f"CPU: {meta['cpu']}, onnxruntime {meta['onnxruntime']}.",
    ]
    for name, r in rows.items():
        extra = {k: v for k, v in r.get("build", {}).items() if k not in ("variant", "source")}
        if extra:
            notes.append(f"- {name}: {json.dumps(extra)}")
    return "\n".join(lines + notes)


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip() + f" ({os.cpu_count()} CPUs)"
    except OSError:
        pass
    return "unknown"


def cmd_compare(args: argparse.Namespace) -> int:
    import onnxruntime as ort

    texts = load_queries(args.queries, args.split)
    vectors = load_vectors(args.embeddings)
    work = args.variants / "_measure"
    work.mkdir(parents=True, exist_ok=True)
    (work / "texts.json").write_text(json.dumps(texts))
    names = [n for n in VARIANTS if (args.variants / n / MODEL_FILE).exists()]
    if "fp32" not in names:
        raise SystemExit("The fp32 variant is the reference; build it first")
    rows: dict[str, dict[str, Any]] = {}
    encoded: dict[str, np.ndarray] = {}
    for name in names:
        vec_path = work / f"{name}.npy"
        cmd = [
            sys.executable,
            __file__,
            "measure",
            "--variant",
            str(args.variants / name),
            "--texts",
            str(work / "texts.json"),
            "--vectors-out",
            str(vec_path),
            "--n",
            str(args.n),
            "--threads",
            *[str(t) for t in args.threads],
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(proc.stderr[-3000:], file=sys.stderr)
            raise SystemExit(f"measuring {name} failed")
        r = json.loads(proc.stdout.strip().splitlines()[-1])
        r["size_bytes"] = dir_size(args.variants / name)
        meta_path = args.variants / name / "variant.json"
        r["build"] = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        rows[name] = r
        encoded[name] = np.load(vec_path)
        print(f"measured {name}: {json.dumps(r)}", flush=True)

    ref_hits = top_k(encoded["fp32"], vectors, args.k)
    for name, r in rows.items():
        r.update(agreement(ref_hits, top_k(encoded[name], vectors, args.k)))
        cos = np.sum(encoded["fp32"] * encoded[name], axis=1)
        r["min_cosine"] = float(cos.min())
        r["mean_cosine"] = float(cos.mean())
    winner = choose(rows, args.threshold)
    meta = {
        "split": args.split,
        "queries": len(texts),
        "rows": int(vectors.shape[0]),
        "k": args.k,
        "threshold": args.threshold,
        "threads": args.threads,
        "cpu": cpu_model(),
        "onnxruntime": ort.__version__,
    }
    md = markdown(rows, winner, meta)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(md + "\n")
    if args.json:
        Path(args.json).write_text(
            json.dumps({"winner": winner, "meta": meta, "rows": rows}, indent=2)
        )
    print(md)
    print(f"WINNER={winner}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("build", help="Write the variants")
    sp.add_argument("--text-dir", type=Path, required=True, help="Bundle text_encoder/ dir")
    sp.add_argument("--out", type=Path, required=True)
    sp.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    sp.set_defaults(func=cmd_build)

    sp = sub.add_parser("compare", help="Measure and compare the variants")
    sp.add_argument("--variants", type=Path, required=True)
    sp.add_argument("--embeddings", type=Path, required=True)
    sp.add_argument("--queries", type=Path, required=True)
    sp.add_argument("--split", default="val")
    sp.add_argument("--k", type=int, default=10)
    sp.add_argument("--threshold", type=float, default=0.95)
    sp.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    sp.add_argument("--n", type=int, default=50)
    sp.add_argument("--md")
    sp.add_argument("--json")
    sp.set_defaults(func=cmd_compare)

    sp = sub.add_parser("measure", help=argparse.SUPPRESS)
    sp.add_argument("--variant", required=True)
    sp.add_argument("--texts", required=True)
    sp.add_argument("--vectors-out", required=True)
    sp.add_argument("--threads", type=int, nargs="+", default=[4])
    sp.add_argument("--n", type=int, default=50)
    sp.add_argument("--warmup", type=int, default=5)
    sp.set_defaults(func=cmd_measure)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
