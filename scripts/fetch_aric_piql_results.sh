#!/bin/bash
# Pull every ARIC (cpl) and RRC-IQL (piql) result behind the paper figures/tables from CHPC.
# Run from your own terminal on this machine (needs your Duo login; one prompt, the connection
# is reused). Safe to re-run: rsync only transfers what changed.
#
# Fetches, per run dir, only the small files (log.csv, config.yaml, training_complete,
# git_hash.txt, wandb_run_id.txt); checkpoints and tfevents are skipped.
#   runs/mw_mixed_sweep        mixing-ratio sweep (Sec. 6.2)           -> make_mixing_results.py
#   runs/mw_mixed_endpoints    matched 0%/100% endpoint reruns (skipped until they exist on CHPC)
#   runs/mw_b10k               Rating / Highlight, 10k labels          -> plot_aric_vs_piql_six.py
# IPL results (ipl_s<seed> in the sweep / endpoints, and runs/mw_cum_estop_oracle_ipl) are on CHPC scratch,
# under CHPC_IPL_ROOT (IPL_RUNS_ROOT of slurm/pack_gpu_submit.sh); they merge into the same local runs/ folders.
# Not on CHPC (the local copies are the originals): Intervention (runs/mw_cum_estop_oracle_{cpl,piql},
# trained on this machine) and Comparison / Demonstration / Correction (Sept W&B exports in
# runs/most recent results/).
#
# Usage:  bash scripts/fetch_aric_piql_results.sh [all|sweep|main]     (default: all)
# Env overrides: CHPC_HOST (default chpc-notch), CHPC_REPO (default /uufs/chpc.utah.edu/common/home/u1472210/cpl),
#   CHPC_IPL_ROOT (default /scratch/general/vast/u1472210/cpl_runs)

set -euo pipefail

WHICH="${1:-all}"
[[ "$WHICH" =~ ^(all|sweep|main)$ ]] || { echo "Usage: bash scripts/fetch_aric_piql_results.sh [all|sweep|main]"; exit 1; }

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHPC_HOST="${CHPC_HOST:-chpc-notch}"
CHPC_REPO="${CHPC_REPO:-/uufs/chpc.utah.edu/common/home/u1472210/cpl}"

DIRS=()
[[ "$WHICH" =~ ^(all|sweep)$ ]] && DIRS+=(runs/mw_mixed_sweep runs/mw_mixed_endpoints)
[[ "$WHICH" =~ ^(all|main)$  ]] && DIRS+=(runs/mw_b10k)
CHPC_IPL_ROOT="${CHPC_IPL_ROOT:-/scratch/general/vast/u1472210/cpl_runs}"
IPL_DIRS=()
[[ "$WHICH" =~ ^(all|sweep)$ ]] && IPL_DIRS+=(runs/mw_mixed_sweep runs/mw_mixed_endpoints)
[[ "$WHICH" =~ ^(all|main)$  ]] && IPL_DIRS+=(runs/mw_cum_estop_oracle_ipl)

FILTER=(--include='*/' --include='log.csv' --include='config.yaml' --include='training_complete'
        --include='git_hash.txt' --include='wandb_run_id.txt' --exclude='*')

CP="$HOME/.ssh/cm-aric-piql-%r@%h:%p"
echo "Opening one SSH connection to ${CHPC_HOST} (Duo prompt) ..."
ssh -o ControlMaster=yes -o ControlPath="$CP" -o ControlPersist=30m -fN "$CHPC_HOST"
trap 'ssh -o ControlPath="$CP" -O exit "$CHPC_HOST" 2>/dev/null || true' EXIT

pull() {   # pull REMOTE_ROOT DIR
    mkdir -p "${REPO_ROOT}/$2"
    echo "== $1/$2"
    rsync -av --prune-empty-dirs -e "ssh -o ControlPath=$CP" "${FILTER[@]}" \
        "${CHPC_HOST}:$1/$2/" "${REPO_ROOT}/$2/" \
        || echo "   (rsync failed for $2 -- not on CHPC yet? continuing)"
}
for d in "${DIRS[@]}"; do pull "$CHPC_REPO" "$d"; done
for d in "${IPL_DIRS[@]}"; do pull "$CHPC_IPL_ROOT" "$d"; done

echo
echo "Next (see scripts/sweep_progress.py to check what is still unfinished):"
echo "  python scripts/aggregate_mixed_sweep.py        # -> results/mw_mixed_sweep/ (+ the runs CSV)"
echo "  python scripts/make_mixing_results.py --csv results/mw_mixed_sweep_runs.csv --out results"
echo "  python scripts/plot_aric_vs_piql_six.py && python scripts/make_aric_table.py"
