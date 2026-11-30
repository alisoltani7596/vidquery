#!/bin/bash
# Download the geo demo videos listed in data/geo_demo_videos.json (Wikimedia Commons, CC BY /
# CC BY-SA; author and license per file in the JSON) into $SCRATCH. Never commit them.
# Run on a login node (download only).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-${SCRATCH:?}/vidquery/data/geo_demo}"
UA="vidquery-research/0.1 (geolocation demo; https://github.com/alisoltani7596/vidquery)"
mkdir -p "$DEST"
jq -r '.videos[] | [.id, .url] | @tsv' "$REPO/data/geo_demo_videos.json" | while IFS=$'\t' read -r id url; do
    ext="${url##*.}"
    out="$DEST/$id.$ext"
    if [[ -s "$out" ]]; then echo "skip $out (exists)"; continue; fi
    curl -fL --retry 3 -A "$UA" -o "$out.tmp" "$url"
    mv "$out.tmp" "$out"
    echo "$out"
done
