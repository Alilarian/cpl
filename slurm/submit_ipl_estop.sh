#!/bin/bash
# IPL (MixedIPL) single-feedback runs on the E-stop data (cum_estop), packed PACK runs per GPU through
# slurm/mixed_sweep.sbatch (the same inner launcher as the mixing sweep: one manifest line = config + run dir).
#
#   manifest slurm/manifests/ipl_estop (scripts/generate_ipl_estop_manifest.py), 12 runs, 250k steps:
#   tasks 1-12  cum_estop : the oracle-correction Cumulative E-stop ("Intervention"), 4 envs x 3 seeds
#                           -> runs/mw_cum_estop_oracle_ipl/<env>/cum_estop_s<seed>
# The other five single-feedback types are the IPL endpoints: slurm/submit_mixed_endpoints.sh ipl.
#
# Labels needed on CHPC (check first: bash slurm/check_ipl_labels.sh):
#   /scratch/general/vast/u1472210/cum_estop_labels_oracle/<env>/cum_estop_mix10000.npz
#       NOT on CHPC as of 2026-11-12: ARIC / PIQL were trained on these locally. Upload from the machine that
#       generated them with `bash scripts/upload_cum_estop_oracle_to_chpc.sh` (Duo) before submitting.
#
# Usage (repo root on CHPC, after `git pull`):
#   bash slurm/submit_ipl_estop.sh
#   PARTITION=granite-gpu bash slurm/submit_ipl_estop.sh           (any partition of slurm/pack_gpu_submit.sh)
# Resume: resubmit the same tasks -- finished runs (training_complete) are skipped, unfinished ones
# continue from final_model.pt.
# Env overrides: ARRAY, PARTITION, WANDB_MODE (default offline; `wandb sync` later), IPL_TIME (default 12:00:00),
#   IPL_PACK / IPL_CPUS / IPL_MEM (default: PACK / CPUS / MEM of pack_gpu_submit.sh), IPL_WANDB_PROJECT (mw-ipl-estop),
#   IPL_TAG (default ipl; ipl_reg10 = the manifest made with `generate_ipl_estop_manifest.py --reg-coef 10`).

set -euo pipefail
[[ -f setup_shell.sh ]] || { echo "ERROR: run from the repo root"; exit 1; }
mkdir -p slurm/logs

export PARTITION="${PARTITION:-soc-gpu-class-grn}"   # -> qos soc-gpu-students-grn, account dbrown, env cpl_gpu_bw
. slurm/pack_gpu_submit.sh

export DEVICE=cuda
export WANDB_MODE="${WANDB_MODE:-offline}"

TAG="${IPL_TAG:-ipl}"                                      # ipl, or e.g. ipl_reg10 (generate_ipl_estop_manifest.py --reg-coef 10)
[[ -f "slurm/manifests/${TAG}_estop/manifest.tsv" ]] || { echo "ERROR: no manifest slurm/manifests/${TAG}_estop"; exit 1; }
RUNS_ROOT="$IPL_RUNS_ROOT" MANIFEST="slurm/manifests/${TAG}_estop/manifest.tsv" WANDB_PROJECT="${IPL_WANDB_PROJECT:-mw-${TAG//_/-}-estop}" \
    PACK="${IPL_PACK:-$PACK}" CPUS="${IPL_CPUS:-$CPUS}" MEM="${IPL_MEM:-$MEM}" \
    submit_packed "${TAG}_estop" "${ARRAY:-1-12}" "${IPL_TIME:-12:00:00}" slurm/mixed_sweep.sbatch
