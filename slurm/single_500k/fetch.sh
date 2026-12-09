#!/bin/bash
# Run on the LOCAL machine (one Duo prompt). Pulls the final single-type results from CHPC into their own local folders:
#   CHPC $RUNS_ROOT/runs/single_500k/  -> runs/single_500k/        (log.csv, config.yaml, training_complete, git_hash.txt only)
#   CHPC slurm/single_500k/logs/       -> slurm/single_500k/logs/  (job and per-run logs)
# then checks and scores them, next to the paper figure's current numbers (--old). Safe to re-run anytime.
#   bash slurm/single_500k/fetch.sh
# Env: CHPC_HOST (chpc-notch), CHPC_REPO (/uufs/chpc.utah.edu/common/home/u1472210/cpl),
#      RUNS_ROOT (/scratch/general/vast/u1472210/single_500k)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
CHPC_HOST="${CHPC_HOST:-chpc-notch}"
CHPC_REPO="${CHPC_REPO:-/uufs/chpc.utah.edu/common/home/u1472210/cpl}"
RUNS_ROOT="${RUNS_ROOT:-/scratch/general/vast/u1472210/single_500k}"

CP="$HOME/.ssh/cm-s500k-%r@%h:%p"
echo "Opening one SSH connection to ${CHPC_HOST} (Duo prompt) ..."
ssh -o ControlMaster=yes -o ControlPath="$CP" -o ControlPersist=30m -fN "$CHPC_HOST"
trap 'ssh -o ControlPath="$CP" -O exit "$CHPC_HOST" 2>/dev/null || true' EXIT

mkdir -p runs/single_500k slurm/single_500k/logs
rsync -av --prune-empty-dirs -e "ssh -o ControlPath=$CP" \
    --include='*/' --include='log.csv' --include='config.yaml' --include='training_complete' --include='git_hash.txt' \
    --exclude='*' "${CHPC_HOST}:${RUNS_ROOT}/runs/single_500k/" runs/single_500k/
rsync -av -e "ssh -o ControlPath=$CP" "${CHPC_HOST}:${CHPC_REPO}/slurm/single_500k/logs/" slurm/single_500k/logs/ || true

echo
/home/alilarian/enter/envs/mujoco_cap/bin/python scripts/check_local_single_runs.py runs --manifest slurm/single_500k/manifest.tsv --old || true
