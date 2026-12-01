#!/usr/bin/env bash
# Load infra/deploy.env into the GitHub Actions job environment, plus derived values
# (registry path, Terraform TF_VAR_*). Usage in a workflow step: bash infra/load-config.sh
set -euo pipefail
cfg="$(dirname "$0")/deploy.env"
out="${GITHUB_ENV:-/dev/stdout}"
while IFS='=' read -r key value; do
    [[ -z "$key" || "$key" == \#* ]] && continue
    printf '%s=%s\n' "$key" "$value" >>"$out"
    export "$key=$value"
done <"$cfg"
{
    echo "REGISTRY=${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT}/vidquery"
    echo "TF_VAR_project_id=${GCP_PROJECT}"
    echo "TF_VAR_region=${GCP_REGION}"
    echo "TF_VAR_state_bucket=${TF_STATE_BUCKET}"
    echo "TF_VAR_library_bucket=${LIBRARY_BUCKET}"
    echo "TF_VAR_library_uri=${LIBRARY_ROOT}"
    echo "TF_VAR_enable_api=${ENABLE_API}"
    echo "TF_VAR_llm_mode=${LLM_MODE}"
    echo "TF_VAR_text_encoder_variant=${TEXT_ENCODER_VARIANT}"
    echo "TF_VAR_api_cpu=${API_CPU}"
    echo "TF_VAR_api_memory=${API_MEMORY}"
} >>"$out"
