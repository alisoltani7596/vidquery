#!/bin/bash
# Download the GroOT (Type-to-Track, Nguyen et al., NeurIPS 2023) MOT17 train-split captions into
# $SCRATCH/vidquery/data/groot. Project page: https://uark-cviu.github.io/projects/Type-to-Track/
# License: CC BY-NC-SA 3.0 (as for MOT17 itself). Do not commit these files; data/
# mot17_groot_queries.jsonl is derived from them by scripts/groot_queries.py.
# Only the train split is fetched: GroOT's MOT17 test captions sit on tracker output
# (BoT-SORT), not on ground-truth tracks. Run on a login node (download only).
set -euo pipefail
BASE="https://uark-cviu.github.io/projects/Type-to-Track/annotations/v1.0"
DEST="${1:-${SCRATCH:?}/vidquery/data/groot}"
mkdir -p "$DEST"
for f in mot17_train_coco.json categories.json; do
    curl -fL --retry 3 -o "$DEST/$f.tmp" "$BASE/$f"
    mv "$DEST/$f.tmp" "$DEST/$f"
done
sha256sum "$DEST"/*.json | tee "$DEST/SHA256SUMS"
echo "GroOT annotations in $DEST (CC BY-NC-SA 3.0)"
