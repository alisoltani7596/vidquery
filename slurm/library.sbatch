#!/bin/bash
#SBATCH --job-name=vq-library
#SBATCH --account=def-branzana
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/vidquery/logs/%x-%j.out
# Build the CPU-only library bundle for the public demo (scripts/build_library.py):
#   $LIB/vidquery-library/        the bundle (embeddings.parquet, text_encoder/, captions.jsonl,
#                                 videos/<id>/{video.mp4,thumbs.tar,geo.json}, manifest.json)
#   $LIB/vidquery-library.tar.zst the packed bundle
#   $LIB/work/                    Commons index and per-stage stats (not packed)
#   $VQ_RESULTS/library.md        report: sizes, CPU parity and latency, caption coverage
# Needs the MOT17 eval index, the Commons videos (scripts/download_geo_demo.sh) and the geo
# results (geo_eval.sbatch, geo_demo.sbatch). vLLM runs only for the captions stage.
#
#   sbatch slurm/library.sbatch
#   STAGES="manifest pack" sbatch slurm/library.sbatch
set -euo pipefail
source "${VQ_REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
vq_banner

read -ra STAGE_LIST <<<"${STAGES:-ingest embeddings captions text-encoder thumbs videos geo manifest pack}"
LIB="${LIB:-$VQ_ROOT/library}"
mkdir -p "$LIB"

# ffmpeg (libx264) and zstd come from CVMFS, which the container does not see by default.
export VQ_EXTRA_BINDS="/cvmfs"
FFMPEG=$(command -v ffmpeg)
ZSTD=$(command -v zstd)
vq_exec "$FFMPEG" -hide_banner -version | head -n1
vq_exec "$ZSTD" --version

COMMIT=$(git -C "$VQ_REPO" rev-parse HEAD)
if [[ -n "$(git -C "$VQ_REPO" status --porcelain --untracked-files=no)" ]]; then
    COMMIT="$COMMIT-dirty"
fi
ARGS=(--library-dir "$LIB" --ffmpeg "$FFMPEG" --zstd "$ZSTD" --git-commit "$COMMIT"
    --vlm-model "$VQ_VLM_MODEL" --vlm-url "http://127.0.0.1:$VQ_VLLM_PORT/v1"
    --report "$VQ_RESULTS/library.md")
run() { vq_exec python scripts/build_library.py "${ARGS[@]}" --stages "$@"; }

PRE=() POST=() CAPTIONS=0
for s in "${STAGE_LIST[@]}"; do
    case "$s" in
        ingest | embeddings) PRE+=("$s") ;;
        captions) CAPTIONS=1 ;;
        *) POST+=("$s") ;;
    esac
done

if [[ ${#PRE[@]} -gt 0 ]]; then run "${PRE[@]}"; fi
if [[ $CAPTIONS -eq 1 ]]; then
    trap vq_stop_vllm EXIT
    vq_start_vllm "${VLLM_MEM:-0.45}"
    run captions
    vq_stop_vllm
    trap - EXIT
fi
# Model licences come from the model cards; the HF cache may hold only the weights, so fetch
# any missing card (at the cached revision) into $LIB/work/model-cards.
CARDS="$LIB/work/model-cards"
mkdir -p "$CARDS"
for m in "$VQ_SIGLIP_MODEL" "$VQ_VLM_MODEL"; do
    slug="${m//\//--}"
    rev=$(cat "$HF_HOME/hub/models--$slug/refs/main")
    if [[ ! -s "$HF_HOME/hub/models--$slug/snapshots/$rev/README.md" && ! -s "$CARDS/$slug.md" ]]; then
        curl -sSfL -A "model-card-fetch/0.1 (research script)" -o "$CARDS/$slug.md" \
            "https://huggingface.co/$m/resolve/$rev/README.md" || echo "No model card for $m"
    fi
done

# The CPU latency in text-encoder is measured with vLLM stopped.
if [[ ${#POST[@]} -gt 0 ]]; then run "${POST[@]}"; fi

ls -la "$LIB"
[[ -f "$VQ_RESULTS/library.md" ]] && cat "$VQ_RESULTS/library.md"
