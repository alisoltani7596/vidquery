#!/usr/bin/env python
"""Describe a library bundle: file tree with sizes, Parquet schemas and row counts, ONNX
inputs/outputs, and the first lines of JSON/YAML/text manifests. Prints markdown to stdout; no
media is decoded or printed.

    python scripts/inspect_library.py data/library
    python scripts/inspect_library.py gs://vidquery-demo-library/library --dest /tmp/lib

For a gs:// root the tree and sizes come from the bucket listing, and only metadata files under
``--max-mb`` (Parquet, ONNX graphs, manifests) are downloaded to ``--dest`` for inspection.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

TEXT_SUFFIXES = {".json", ".jsonl", ".yaml", ".yml", ".txt", ".md", ".csv"}
FETCH_SUFFIXES = TEXT_SUFFIXES | {".parquet", ".onnx", ".model", ".npz"}


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def list_local(root: Path) -> list[tuple[str, int]]:
    return sorted(
        (str(f.relative_to(root)), f.stat().st_size) for f in root.rglob("*") if f.is_file()
    )


def list_and_fetch_gcs(uri: str, dest: Path, max_mb: float) -> list[tuple[str, int]]:
    from google.cloud import storage

    bucket_name, _, prefix = uri.removeprefix("gs://").partition("/")
    prefix = prefix.rstrip("/") + "/" if prefix else ""
    client = storage.Client()
    entries = []
    for blob in client.list_blobs(bucket_name, prefix=prefix):
        rel = blob.name[len(prefix) :]
        if not rel or rel.endswith("/"):
            continue
        size = int(blob.size or 0)
        entries.append((rel, size))
        if Path(rel).suffix.lower() in FETCH_SUFFIXES and size <= max_mb * 1e6:
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            blob.download_to_filename(str(target))
    return sorted(entries)


def describe_parquet(path: Path) -> list[str]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    lines = [f"rows={pf.metadata.num_rows} row_groups={pf.metadata.num_row_groups}"]
    for field in pf.schema_arrow:
        lines.append(f"  - {field.name}: {field.type}")
    if pf.metadata.num_row_groups:
        for row in pf.read_row_group(0).slice(0, 2).to_pylist():
            short = {
                k: (f"<{type(v).__name__} len={len(v)}>" if isinstance(v, list | bytes) else v)
                for k, v in row.items()
            }
            lines.append(f"  example: {json.dumps(short, default=str)[:800]}")
    return lines


def describe_onnx(path: Path) -> list[str]:
    import onnx

    model = onnx.load(str(path), load_external_data=False)

    def shape(v: onnx.ValueInfoProto) -> str:
        dims = [d.dim_param or str(d.dim_value) for d in v.type.tensor_type.shape.dim]
        return f"{v.name}[{','.join(dims)}] elem_type={v.type.tensor_type.elem_type}"

    opsets = {o.domain or "ai.onnx": o.version for o in model.opset_import}
    ops = Counter(n.op_type for n in model.graph.node).most_common(12)
    return [
        f"opsets={opsets} nodes={len(model.graph.node)} "
        f"initializers={len(model.graph.initializer)}",
        "  inputs: " + "; ".join(shape(i) for i in model.graph.input),
        "  outputs: " + "; ".join(shape(o) for o in model.graph.output),
        f"  top ops: {ops}",
    ]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", help="Local directory or gs://bucket/prefix")
    p.add_argument("--dest", type=Path, help="Download directory for a gs:// root")
    p.add_argument("--max-mb", type=float, default=200.0)
    args = p.parse_args()

    if args.root.startswith("gs://"):
        local = args.dest or Path(tempfile.mkdtemp(prefix="library-"))
        entries = list_and_fetch_gcs(args.root, local, args.max_mb)
    else:
        local = Path(args.root)
        entries = list_local(local)

    by_suffix: Counter[str] = Counter()
    size_by_suffix: Counter[str] = Counter()
    for rel, size in entries:
        by_suffix[Path(rel).suffix.lower()] += 1
        size_by_suffix[Path(rel).suffix.lower()] += size
    print(f"# Library bundle at {args.root}\n")
    print(f"{len(entries)} files, {human(sum(size_by_suffix.values()))}\n")
    print("| suffix | files | size |\n|---|---|---|")
    for suffix, n in by_suffix.most_common():
        print(f"| {suffix or '(none)'} | {n} | {human(size_by_suffix[suffix])} |")

    print("\n## Tree (up to 8 files per directory)\n")
    per_dir: Counter[str] = Counter()
    for rel, size in entries:
        parent = str(Path(rel).parent)
        per_dir[parent] += 1
        if per_dir[parent] <= 8:
            print(f"- {rel} ({human(size)})")
        elif per_dir[parent] == 9:
            print(f"- {parent}/... (more files)")

    shown: Counter[str] = Counter()
    for rel, _ in entries:
        f = local / rel
        if not f.is_file():
            continue
        suffix = f.suffix.lower()
        parent = str(Path(rel).parent)
        shown[parent] += 1
        try:
            if suffix == ".parquet":
                print(f"\n## {rel}\n")
                print("\n".join(describe_parquet(f)))
            elif suffix == ".onnx":
                print(f"\n## {rel}\n")
                print("\n".join(describe_onnx(f)))
            elif suffix in TEXT_SUFFIXES and shown[parent] <= 4 and f.stat().st_size < 5_000_000:
                print(f"\n## {rel} (head)\n")
                with open(f, encoding="utf-8", errors="replace") as fh:
                    print("".join(fh.readlines()[:15])[:2000])
        except Exception as exc:  # a diagnostic: report and keep going
            print(f"  (could not read {rel}: {exc})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
