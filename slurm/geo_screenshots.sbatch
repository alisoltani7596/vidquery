#!/bin/bash
#SBATCH --job-name=vq-geo-shots
#SBATCH --account=def-branzana
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/vidquery/logs/%x-%j.out
# PNG screenshots of the geo demo map pages ($VQ_RESULTS/geo-demo/*.html) with headless Chromium
# from the official Playwright container (one SIF in $VQ_CONTAINERS, pulled on first use).
# Pages fetch Leaflet from unpkg and a few OpenStreetMap tiles, so this needs internet.
set -euo pipefail
source "${VQ_REPO:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
PW_TAG="${PW_TAG:-v1.49.1-noble}"
PW_SIF="$VQ_CONTAINERS/playwright-python_$PW_TAG.sif"
[[ -f "$PW_SIF" ]] || apptainer pull "$PW_SIF" "docker://mcr.microsoft.com/playwright/python:$PW_TAG"
mapfile -t PAGES < <(ls "${PAGES_DIR:-$VQ_RESULTS/geo-demo}"/*.html)
# The image ships Chromium (/ms-playwright) but not a Python package the job user can import;
# install the matching playwright wheel into node-local storage, nothing lands on /scratch.
PW_PY="${SLURM_TMPDIR:?}/pw-python"
PW_VERSION="${PW_TAG#v}"
PW_VERSION="${PW_VERSION%%-*}"
apptainer exec --cleanenv --bind "$VQ_ROOT,$VQ_REPO,$SLURM_TMPDIR" "$PW_SIF" \
    python3 -m pip install --quiet --no-cache-dir --target "$PW_PY" "playwright==$PW_VERSION"
apptainer exec --cleanenv --env "PYTHONPATH=$PW_PY" --bind "$VQ_ROOT,$VQ_REPO,$SLURM_TMPDIR" \
    --pwd "$VQ_REPO" "$PW_SIF" \
    python3 scripts/screenshot_maps.py "${OUT:-$VQ_RESULTS/geo-demo/png}" "${PAGES[@]}"
