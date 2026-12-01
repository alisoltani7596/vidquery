#!/usr/bin/env python
"""Prepare the library bundle for serving: a Lance table of the embeddings and a public media
tree (480p mp4s + one JPEG thumbnail per sampled frame). Writes only to ``--out``; the publish
workflow syncs the result to GCS.

    python scripts/publish_library.py --bundle data/library --out build/publish
    #   build/publish/lancedb/library.lance/...     -> gs://<library bucket>/lancedb/
    #   build/publish/media/videos/<id>.mp4         -> gs://<media bucket>/videos/
    #   build/publish/media/thumbs/<id>/<frame>.jpg -> gs://<media bucket>/thumbs/

Only the demo media goes to the media tree (the public bucket); embeddings, captions, the text
encoder and the manifest stay in the private library bucket.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from pathlib import Path


def publish(bundle: Path, out: Path, table: str = "library") -> dict[str, object]:
    from vidquery.service.vectorstore import build_lance

    manifest = json.loads((bundle / "manifest.json").read_text())
    rows = build_lance(bundle / "embeddings.parquet", str(out / "lancedb"), table)
    media = out / "media"
    summary: dict[str, object] = {"lance_rows": rows, "videos": {}}
    for v in manifest["videos"]:
        vid = v["video_id"]
        files = v.get("files") or {}
        src_video = bundle / files.get("video", f"videos/{vid}/video.mp4")
        dst_video = media / "videos" / f"{vid}.mp4"
        dst_video.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_video, dst_video)
        thumbs_dir = media / "thumbs" / vid
        thumbs_dir.mkdir(parents=True, exist_ok=True)
        n = 0
        with tarfile.open(bundle / files.get("thumbnails", f"videos/{vid}/thumbs.tar")) as tar:
            for m in tar.getmembers():
                name = Path(m.name).name
                if not m.isfile() or not name.endswith(".jpg") or "/" in m.name.strip("./"):
                    continue  # flat JPEG members only; never follow paths out of the tar
                f = tar.extractfile(m)
                if f is not None:
                    (thumbs_dir / name).write_bytes(f.read())
                    n += 1
        summary["videos"][vid] = {  # type: ignore[index]
            "mp4_bytes": dst_video.stat().st_size,
            "thumbnails": n,
            "license": v.get("license"),
        }
    (out / "publish.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--table", default="library")
    args = p.parse_args()
    print(json.dumps(publish(args.bundle, args.out, args.table), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
