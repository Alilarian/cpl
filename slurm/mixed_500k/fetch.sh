#!/bin/bash
# Run on the LOCAL machine (one password + Duo). Pulls the 500k mixing-sweep results from CHPC scratch:
#   $RUNS_ROOT/runs/mw_mixed_500k/  -> runs/mw_mixed_500k/          (log.csv, config.yaml, training_complete, git_hash.txt)
#   $RUNS_ROOT/logs/                -> slurm/mixed_500k/logs/
# Safe to re-run anytime.   bash slurm/mixed_500k/fetch.sh
# Env: CHPC_HOST (chpc-notch), RUNS_ROOT (/scratch/general/vast/u1472210/mixed_500k)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
CHPC_HOST="${CHPC_HOST:-chpc-notch}"
RUNS_ROOT="${RUNS_ROOT:-/scratch/general/vast/u1472210/mixed_500k}"

CP="$HOME/.ssh/cm-m500k-%r@%h:%p"
echo "Opening one SSH connection to ${CHPC_HOST} (password + Duo) ..."
ssh -o ControlMaster=yes -o ControlPath="$CP" -o ControlPersist=30m -fN "$CHPC_HOST"
trap 'ssh -o ControlPath="$CP" -O exit "$CHPC_HOST" 2>/dev/null || true' EXIT

mkdir -p runs/mw_mixed_500k slurm/mixed_500k/logs
rsync -av --prune-empty-dirs -e "ssh -o ControlPath=$CP" \
    --include='*/' --include='log.csv' --include='config.yaml' --include='training_complete' --include='git_hash.txt' \
    --exclude='*' "${CHPC_HOST}:${RUNS_ROOT}/runs/mw_mixed_500k/" runs/mw_mixed_500k/
rsync -av -e "ssh -o ControlPath=$CP" "${CHPC_HOST}:${RUNS_ROOT}/logs/" slurm/mixed_500k/logs/ || true

echo "complete: $(find runs/mw_mixed_500k -name training_complete | wc -l) of $(grep -c . slurm/mixed_500k/manifest.tsv) runs"
