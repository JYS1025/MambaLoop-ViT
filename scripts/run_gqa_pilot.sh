#!/usr/bin/env bash
# Run each reviewed condition in its own process. No final evaluation occurs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

pilot_config="${1:-configs/gqa_pilot.json}"
pilot_output="${2:-artifacts/runs/gqa_pilot_seed42}"
pilot_seed="${3:-42}"
pilot_preflight="${4:-artifacts/gqa_preflight}"
mkdir -p artifacts/locks
exec 9>artifacts/locks/qwen35_gpu0.lock
if ! flock -n 9; then
    echo "Another experiment holds the GPU lock; no duplicate job started." >&2
    exit 73
fi
mkdir -p "${pilot_output}/logs"

for pilot_case in P0 P1 P2 P3 P4; do
    .venv/bin/python scripts/preflight_gqa.py --config "$pilot_config" --output "$pilot_preflight" --verify-ready
    pilot_run="${pilot_output}/${pilot_case}"
    pilot_arguments=(train --config "$pilot_config" --case "$pilot_case" --seed "$pilot_seed" --output "$pilot_run")
    if [[ -f "${pilot_run}/checkpoints/latest.pt" ]]; then
        pilot_arguments+=(--resume "${pilot_run}/checkpoints/latest.pt")
    fi
    PYTHONUNBUFFERED=1 .venv/bin/python -m looped_vision.train_vqa "${pilot_arguments[@]}" \
        2>&1 | tee -a "${pilot_output}/logs/${pilot_case}.console.log"
done
