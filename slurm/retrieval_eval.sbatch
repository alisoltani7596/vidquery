#!/bin/bash
#SBATCH --job-name=vq-retrieval-eval
#SBATCH --account=def-branzana
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/vidquery/logs/%x-%j.out
# Step 4 retrieval eval on the GroOT queries (STEPS="check tune test" by default):
#   check  vLLM checks (logprobs, one token, no thinking) and measured GPU memory for the
#          fallback model ($FALLBACK, Qwen/Qwen3.5-2B) and then $VQ_VLM_MODEL, which stays up
#   tune   val split only: retrieval sweep + verifier sweep -> results/eval-params.yaml, eval-val.md
#   test   test split once with the frozen settings -> results/eval.md (refuses to overwrite)
#
#   sbatch slurm/retrieval_eval.sbatch
#   STEPS="tune" VERIFIER=off sbatch slurm/retrieval_eval.sbatch
set -euo pipefail
source "${VQ_REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
vq_banner

read -ra STEP_LIST <<<"${STEPS:-check tune test}"
QUERIES="${QUERIES:-$VQ_REPO/data/mot17_groot_queries.jsonl}"
FALLBACK="${FALLBACK:-Qwen/Qwen3.5-2B}"
PARAMS="$VQ_RESULTS/eval-params.yaml"
MEM="$VQ_RESULTS/vllm-memory.json"
VLLM_MEM="${VLLM_MEM:-0.45}"
has() { [[ " ${STEP_LIST[*]} " == *" $1 "* ]]; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1; }
[[ -f "$QUERIES" ]] || { echo "No queries at $QUERIES" >&2; exit 1; }

# Start vLLM with model $1 and append its measured memory to $MEM (one JSON object per model).
start_and_measure() {
    local model="$1" before after log weights kv
    before=$(gpu_used)
    VQ_VLM_MODEL="$model" vq_start_vllm "$VLLM_MEM"
    after=$(gpu_used)
    log="$VQ_LOGS/vllm-${SLURM_JOB_ID}.log"
    weights=$(grep -oP 'Model loading took \K[0-9.]+ ?GiB' "$log" | tail -n1 || true)
    kv=$(grep -oP 'Available KV cache memory: \K[0-9.]+ ?GiB' "$log" | tail -n1 || true)
    printf '"%s": "%s MiB in use at gpu-memory-utilization %s (weights %s, KV cache %s)"' \
        "$model" "$((after - before))" "$VLLM_MEM" "${weights:-?}" "${kv:-?}" >>"$MEM.parts"
    echo "" >>"$MEM.parts"
}

URL="http://127.0.0.1:$VQ_VLLM_PORT/v1"
VERIFIER_ARGS=()
if [[ "${VERIFIER:-on}" == "off" ]]; then
    VERIFIER_ARGS=(--no-verifier)
else
    trap vq_stop_vllm EXIT
    rm -f "$MEM.parts"
    if has check; then
        # The fallback is checked first and stopped; its weights may need a download.
        export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
        start_and_measure "$FALLBACK"
        vq_exec python scripts/vlm_check.py --base-url "$URL" --model "$FALLBACK" \
            --out "$VQ_RESULTS/vlm-check-2b.json" || echo "fallback check failed (reported only)"
        vq_stop_vllm
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    fi
    start_and_measure "$VQ_VLM_MODEL"
    if has check; then
        vq_exec python scripts/vlm_check.py --base-url "$URL" --model "$VQ_VLM_MODEL" \
            --out "$VQ_RESULTS/vlm-check-4b.json"
    fi
    { echo "{"; paste -sd, "$MEM.parts"; echo "}"; } >"$MEM"
    VERIFIER_ARGS=(--set "verifier.base_url=$URL" --set "verifier.model=$VQ_VLM_MODEL"
        --vlm-memory "$MEM")
fi

if has tune; then
    vq_exec python scripts/tune_retrieval.py tune --queries "$QUERIES" --split val \
        --params-out "$PARAMS" --md "$VQ_RESULTS/eval-val.md" --json "$VQ_RESULTS/eval-val.json" \
        "${VERIFIER_ARGS[@]}"
fi
if has test; then
    vq_exec python scripts/tune_retrieval.py test --queries "$QUERIES" --split test \
        --params "$PARAMS" --md "$VQ_RESULTS/eval.md" --json "$VQ_RESULTS/eval.json" \
        "${VERIFIER_ARGS[@]}"
fi
echo "retrieval_eval done: ${STEP_LIST[*]}"
