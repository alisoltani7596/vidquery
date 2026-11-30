#!/bin/bash
#SBATCH --job-name=vq-geo-demo
#SBATCH --account=def-branzana
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/vidquery/logs/%x-%j.out
# `vidquery locate` on the demo videos of data/geo_demo_videos.json (download them first with
# scripts/download_geo_demo.sh on a login node), with the settings frozen on OSV-5M val and a VLM
# second opinion (VLM=0 to skip). JSON + HTML maps in $VQ_RESULTS/geo-demo, table in
# $VQ_RESULTS/geo-demo.md.
set -euo pipefail
source "${VQ_REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
vq_banner

DEMO="${DEMO:-$VQ_DATA/geo_demo}"
OUT="$VQ_RESULTS/geo-demo"
PARAMS="$VQ_RESULTS/geo-params.yaml"
mkdir -p "$OUT"
ARGS=(--set detector.backend=pytorch --set detector.precision=fp32)
[[ -f "$PARAMS" ]] && ARGS+=(--params "$PARAMS")
if [[ "${VLM:-1}" == "1" ]]; then
    trap vq_stop_vllm EXIT
    vq_start_vllm "${VLLM_MEM:-0.45}"
    ARGS+=(--vlm --set "verifier.base_url=http://127.0.0.1:$VQ_VLLM_PORT/v1"
        --set "verifier.model=$VQ_VLM_MODEL")
fi
while IFS= read -r id; do
    video=$(compgen -G "$DEMO/$id.*" | head -n1 || true)
    [[ -n "$video" ]] || { echo "missing $DEMO/$id.* (run scripts/download_geo_demo.sh)" >&2; exit 1; }
    vq_exec vidquery locate "$video" "${ARGS[@]}" --out "$OUT/$id.json" --map "$OUT/$id.html" \
        >/dev/null
    echo "located $id"
done < <(jq -r '.videos[].id' data/geo_demo_videos.json)
vq_exec python scripts/geo_demo_report.py --manifest data/geo_demo_videos.json \
    --results "$OUT" --md "$VQ_RESULTS/geo-demo.md"
