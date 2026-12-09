#!/bin/bash
# Run on the LOCAL machine (one Duo prompt). Pulls the IPL tuning results from CHPC:
#   CHPC $RUNS_ROOT/runs/lr_tune/   -> runs/lr_tune/             (log.csv, config.yaml, training_complete, git_hash.txt
#                                                                 only; the IPL runs sit next to the ARIC/PIQL tuning runs)
#   CHPC slurm/lr_tune_ipl/logs/    -> slurm/lr_tune_ipl/logs/   (job and per-run logs)
# then checks the IPL runs and draws ARIC, PIQL and IPL side by side: results/lr_tune_ipl/{curves,summary,
# summary_last10}.png + scores.csv. Safe to re-run anytime.
#   bash slurm/lr_tune_ipl/fetch.sh
# Env: CHPC_HOST (chpc-notch), CHPC_REPO (/uufs/chpc.utah.edu/common/home/u1472210/cpl),
#      RUNS_ROOT (/scratch/general/vast/u1472210/lr_tune)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
CHPC_HOST="${CHPC_HOST:-chpc-notch}"
CHPC_REPO="${CHPC_REPO:-/uufs/chpc.utah.edu/common/home/u1472210/cpl}"
RUNS_ROOT="${RUNS_ROOT:-/scratch/general/vast/u1472210/lr_tune}"
PY=/home/alilarian/enter/envs/mujoco_cap/bin/python

CP="$HOME/.ssh/cm-lrtune-ipl-%r@%h:%p"
echo "Opening one SSH connection to ${CHPC_HOST} (Duo prompt) ..."
ssh -o ControlMaster=yes -o ControlPath="$CP" -o ControlPersist=30m -fN "$CHPC_HOST"
trap 'ssh -o ControlPath="$CP" -O exit "$CHPC_HOST" 2>/dev/null || true' EXIT

mkdir -p runs/lr_tune slurm/lr_tune_ipl/logs
rsync -av --prune-empty-dirs -e "ssh -o ControlPath=$CP" \
    --include='*/' --include='log.csv' --include='config.yaml' --include='training_complete' --include='git_hash.txt' \
    --exclude='*' "${CHPC_HOST}:${RUNS_ROOT}/runs/lr_tune/" runs/lr_tune/
rsync -av -e "ssh -o ControlPath=$CP" "${CHPC_HOST}:${CHPC_REPO}/slurm/lr_tune_ipl/logs/" slurm/lr_tune_ipl/logs/ || true

echo
$PY scripts/check_local_single_runs.py runs --manifest slurm/lr_tune_ipl/manifest.tsv || true
$PY scripts/plot_lr_tune.py --manifest slurm/lr_tune/manifest.tsv slurm/lr_tune_ipl/manifest.tsv \
    --out results/lr_tune_ipl || true
