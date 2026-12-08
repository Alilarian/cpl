#!/bin/bash
# Matched 0% / 100% endpoints for the mixing sweep (scripts/generate_mixed_sweep_manifest.py --endpoints).
# Same MixedCPL / MixedPIQL / MixedIPL class, 250k-step config and 10k labels as the sweep, but ONE
# feedback type (component weight 1.0), so the endpoints and the 1-30% points differ only in the mix.
# For IPL these are also its single-feedback runs for the five sweep types (comparison, correction,
# demonstration, rating, highlight); its E-stop single-feedback runs are slurm/submit_ipl_estop.sh.
#
#   cpl  : manifest slurm/manifests/mixed_endpoints_cpl,  60 runs
#   piql : manifest slurm/manifests/mixed_endpoints_piql, 60 runs
#   ipl  : manifest slurm/manifests/mixed_endpoints_ipl,  60 runs
#   all  = cpl + piql only (ipl is submitted on its own, as in slurm/submit_mixed_sweep.sh)
#   tasks  1-24  100% expert-only : demo (1-12), corr (13-24)           x env (button, door, drawer, plate) x seed 0,1,2
#   tasks 25-60    0% base-only   : scalar_window, credit_s11, pref     (12 tasks each, same env/seed order)
#
# Usage (repo root on CHPC, after `git pull`):
#   ARRAY=1-24 bash slurm/submit_mixed_endpoints.sh [cpl|piql|ipl|all]   (100% endpoints only; default ARRAY=1-24)
#   ARRAY=1-60 bash slurm/submit_mixed_endpoints.sh ipl                   (all five single-feedback IPL types)
# Results land in runs/mw_mixed_endpoints/<env>/<type>_only/<alg>_s<seed>/.
# Env overrides: ARRAY, PACK, CPUS, MEM, PARTITION, WANDB_MODE (default offline), CPL_TIME, PIQL_TIME, IPL_TIME,
#   IPL_PACK / IPL_CPUS / IPL_MEM (IPL jobs only),
#   CPL_WANDB_PROJECT (mw-cpl-mixed-endpoints), PIQL_WANDB_PROJECT (mw-piql-mixed-endpoints),
#   IPL_WANDB_PROJECT (mw-ipl-mixed-endpoints), IPL_TAG (default ipl; see slurm/submit_mixed_sweep.sh).

set -euo pipefail
WHICH="${1:-all}"
[[ "$WHICH" =~ ^(cpl|piql|ipl|all)$ ]] || { echo "Usage: bash slurm/submit_mixed_endpoints.sh [cpl|piql|ipl|all]"; exit 1; }
[[ -f setup_shell.sh ]] || { echo "ERROR: run from the repo root"; exit 1; }
mkdir -p slurm/logs

export PARTITION="${PARTITION:-soc-gpu-class-grn}"   # -> qos soc-gpu-students-grn, account dbrown, env cpl_gpu_bw
. slurm/pack_gpu_submit.sh

export DEVICE=cuda
export WANDB_MODE="${WANDB_MODE:-offline}"

if [[ "$WHICH" == "cpl" || "$WHICH" == "all" ]]; then
    MANIFEST=slurm/manifests/mixed_endpoints_cpl/manifest.tsv WANDB_PROJECT="${CPL_WANDB_PROJECT:-mw-cpl-mixed-endpoints}" \
        submit_packed mixend_cpl "${ARRAY:-1-24}" "${CPL_TIME:-06:00:00}" slurm/mixed_sweep.sbatch
fi
if [[ "$WHICH" == "piql" || "$WHICH" == "all" ]]; then
    MANIFEST=slurm/manifests/mixed_endpoints_piql/manifest.tsv WANDB_PROJECT="${PIQL_WANDB_PROJECT:-mw-piql-mixed-endpoints}" \
        submit_packed mixend_piql "${ARRAY:-1-24}" "${PIQL_TIME:-12:00:00}" slurm/mixed_sweep.sbatch
fi
if [[ "$WHICH" == "ipl" ]]; then
    TAG="${IPL_TAG:-ipl}"                                  # ipl, or e.g. ipl_reg10 (generate_mixed_sweep_manifest.py --endpoints --reg-coef 10)
    [[ -f "slurm/manifests/mixed_endpoints_${TAG}/manifest.tsv" ]] || { echo "ERROR: no manifest slurm/manifests/mixed_endpoints_${TAG}"; exit 1; }
    RUNS_ROOT="$IPL_RUNS_ROOT" MANIFEST="slurm/manifests/mixed_endpoints_${TAG}/manifest.tsv" WANDB_PROJECT="${IPL_WANDB_PROJECT:-mw-${TAG//_/-}-mixed-endpoints}" \
        PACK="${IPL_PACK:-$PACK}" CPUS="${IPL_CPUS:-$CPUS}" MEM="${IPL_MEM:-$MEM}" \
        submit_packed "mixend_${TAG}" "${ARRAY:-1-24}" "${IPL_TIME:-12:00:00}" slurm/mixed_sweep.sbatch
fi
