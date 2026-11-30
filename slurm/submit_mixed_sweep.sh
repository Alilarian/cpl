#!/bin/bash
# Submits the mixing-ratio sweep (base x {demo,corr} at 1/5/10/30% expert, 10k labels,
# 250k steps, 3 seeds, 4 envs) for ARIC (MixedCPL) and PIQL (MixedPIQL), packed 4 runs
# per GPU on soc-gpu-class-grn (--qos=soc-gpu-students-grn --account=dbrown).
#
#   cpl  : manifest slurm/manifests/mixed_sweep_cpl,  tasks 1-288 -> 72 GPU jobs
#   piql : manifest slurm/manifests/mixed_sweep_piql, tasks 1-288 -> 72 GPU jobs
#   task order: base (scalar_window, credit_s11, pref) x expert (demo, corr) x
#               ratio (1,5,10,30%) x env (button, door, drawer, plate) x seed (0,1,2)
#   i.e. block of 12 tasks = one (base,expert,ratio); 48 tasks per base+expert pair.
#
# Usage (repo root on CHPC, after `git pull` and uploading the label files):
#   bash slurm/submit_mixed_sweep.sh [cpl|piql|all]        (default: all)
#   ARRAY=1-48 bash slurm/submit_mixed_sweep.sh cpl         (only scalar_window+demo)
#
# Labels needed on CHPC:
#   /scratch/general/vast/u1472210/mw_de_labels/<env>/{credit_stride11,pref,corr}_labels.npz, demo_labels_K9.npz
#   /scratch/general/vast/u1472210/scalar_window_labels/<env>/scalar_window_labels.npz
# Regenerate manifests (only if you change the design):
#   python scripts/generate_mixed_sweep_manifest.py
#
# Walltime per GPU job: CPL 06:00:00, PIQL 12:00:00 (guesses for 4 packed runs at 250k
# steps; override CPL_TIME / PIQL_TIME, and lower them if the QOS caps walltime).
# Env overrides: ARRAY, PACK, CPUS, MEM, WANDB_MODE (default offline; `wandb sync` later),
#   CPL_WANDB_PROJECT (mw-cpl-mixed-sweep), PIQL_WANDB_PROJECT (mw-piql-mixed-sweep).

set -euo pipefail
WHICH="${1:-all}"
[[ "$WHICH" =~ ^(cpl|piql|all)$ ]] || { echo "Usage: bash slurm/submit_mixed_sweep.sh [cpl|piql|all]"; exit 1; }
[[ -f setup_shell.sh ]] || { echo "ERROR: run from the repo root"; exit 1; }
mkdir -p slurm/logs

export PARTITION="${PARTITION:-soc-gpu-class-grn}"   # -> qos soc-gpu-students-grn, account dbrown, env cpl_gpu_bw
. slurm/pack_gpu_submit.sh

export DEVICE=cuda
export WANDB_MODE="${WANDB_MODE:-offline}"

if [[ "$WHICH" == "cpl" || "$WHICH" == "all" ]]; then
    MANIFEST=slurm/manifests/mixed_sweep_cpl/manifest.tsv WANDB_PROJECT="${CPL_WANDB_PROJECT:-mw-cpl-mixed-sweep}" \
        submit_packed mixsweep_cpl "${ARRAY:-1-288}" "${CPL_TIME:-06:00:00}" slurm/mixed_sweep.sbatch
fi
if [[ "$WHICH" == "piql" || "$WHICH" == "all" ]]; then
    MANIFEST=slurm/manifests/mixed_sweep_piql/manifest.tsv WANDB_PROJECT="${PIQL_WANDB_PROJECT:-mw-piql-mixed-sweep}" \
        submit_packed mixsweep_piql "${ARRAY:-1-288}" "${PIQL_TIME:-12:00:00}" slurm/mixed_sweep.sbatch
fi
