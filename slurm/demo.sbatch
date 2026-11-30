#!/bin/bash
#SBATCH --job-name=vq-demo
#SBATCH --account=def-branzana
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/%u/vidquery/logs/%x-%j.out
# README demo GIFs: `vidquery demo` with the retrieval and verifier settings frozen on val
# (results/eval-params.yaml), searching the 7 labelled MOT17 train videos like the eval.
# One GIF per line of DEMOS ("name|query"), written to $VQ_RESULTS/demo/<name>.gif.
#   DEMOS=$'hit|woman wearing red shirt' sbatch slurm/demo.sbatch
set -euo pipefail
source "${VQ_REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
vq_banner

: "${DEMOS:?set DEMOS to lines of name|query}"
OUT="${OUT:-$VQ_RESULTS/demo}"
mkdir -p "$OUT"
ARGS=(--set query.top_k=100 --set query.merge_gap_s=3.0
    --set verifier.enabled=true --set verifier.mode=rerank --set verifier.alpha=0.5
    --set "verifier.model=$VQ_VLM_MODEL" --set "verifier.base_url=http://127.0.0.1:$VQ_VLLM_PORT/v1")
for v in 02 04 05 09 10 11 13; do ARGS+=(--video "MOT17-$v"); done
trap vq_stop_vllm EXIT
vq_start_vllm "${VLLM_MEM:-0.45}"
while IFS='|' read -r name query; do
    [[ -n "$name" ]] || continue
    vq_exec vidquery demo "$query" "${ARGS[@]}" --out "$OUT/$name.gif"
done <<<"$DEMOS"
ls -la "$OUT"
