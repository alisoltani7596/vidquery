#!/usr/bin/env python
"""Build data/mot17_groot_queries.jsonl from GroOT captions on the 7 MOT17 train sequences.

    scripts/download_groot.sh                       # GroOT annotations into $SCRATCH (login node)
    python scripts/groot_queries.py \
        --groot $SCRATCH/vidquery/data/groot/mot17_train_coco.json \
        --mot-train $SCRATCH/vidquery/data/MOT17/train \
        --out data/mot17_groot_queries.jsonl --md results/groot-queries.md

See vidquery.groot for the rules (track matching, caption filtering, ranges, split).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from vidquery.groot import build_queries, read_camera_motion, summary_markdown


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--groot", type=Path, required=True, help="GroOT mot17_train_coco.json")
    p.add_argument("--mot-train", type=Path, required=True, help="MOT17/train with gt/ and seqinfo")
    p.add_argument("--out", type=Path, default=Path("data/mot17_groot_queries.jsonl"))
    p.add_argument("--md", type=Path, default=Path("results/groot-queries.md"))
    p.add_argument("--max-tracks", type=int, default=3, help="Max tracks a caption may match")
    p.add_argument("--min-words", type=int, default=5, help="Drop captions with fewer words")
    p.add_argument(
        "--locations",
        type=Path,
        default=Path("data/mot17_locations.json"),
        help="Camera motion per sequence (MOT16 paper table), used to balance the split",
    )
    p.add_argument("--cap", type=int, default=25, help="Max queries per video")
    p.add_argument("--val-videos", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--examples", type=int, default=10, help="Random examples to print")
    args = p.parse_args()

    queries, report = build_queries(
        args.groot,
        args.mot_train,
        max_tracks=args.max_tracks,
        min_words=args.min_words,
        per_video_cap=args.cap,
        n_val_videos=args.val_videos,
        seed=args.seed,
        camera=read_camera_motion(args.locations),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for q in queries:
            fh.write(json.dumps(q) + "\n")
    md = summary_markdown(queries, report)
    args.md.parent.mkdir(parents=True, exist_ok=True)
    args.md.write_text(md, encoding="utf-8")
    print(md)
    print(f"Wrote {len(queries)} queries to {args.out}\n")
    for q in random.Random(args.seed).sample(queries, min(args.examples, len(queries))):
        print(json.dumps(q))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
