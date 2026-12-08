#!/bin/bash
# Submits the mixing-ratio sweep (base x {demo,corr} at 1/5/10/30% expert, 10k labels,
# 250k steps, 3 seeds, 4 envs) for ARIC (MixedCPL), PIQL (MixedPIQL) and IPL (MixedIPL), packed
# 4 runs per GPU on soc-gpu-class-grn (--qos=soc-gpu-students-grn --account=dbrown).
#
#   cpl  : manifest slurm/manifests/mixed_sweep_cpl,  tasks 1-288 -> 72 GPU jobs
#   piql : manifest slurm/manifests/mixed_sweep_piql, tasks 1-288 -> 72 GPU jobs
#   ipl  : manifest slurm/manifests/mixed_sweep_ipl,  tasks 1-288 -> 72 GPU jobs   (research/algs/ipl_iql.py)
#          IPL run folders go to $IPL_RUNS_ROOT/runs/... on scratch (slurm/pack_gpu_submit.sh), not the repo
#   all  : cpl + piql only, as before -- ipl is submitted on its own, so finished ARIC/PIQL tasks are not requeued
#   task order: base (scalar_window, credit_s11, pref) x expert (demo, corr) x
#               ratio (1,5,10,30%) x env (button, door, drawer, plate) x seed (0,1,2)
#   i.e. block of 12 tasks = one (base,expert,ratio); 48 tasks per base+expert pair.
#
# Usage (repo root on CHPC, after `git pull` and uploading the label files):
#   bash slurm/submit_mixed_sweep.sh [cpl|piql|ipl|all]     (default: all = cpl + piql)
#   ARRAY=1-48 bash slurm/submit_mixed_sweep.sh cpl         (only scalar_window+demo)
#   bash slurm/submit_mixed_sweep.sh ipl                    (the IPL baseline, 288 runs)
#   PARTITION=granite-gpu bash slurm/submit_mixed_sweep.sh ipl   (any partition of slurm/pack_gpu_submit.sh)
#
# Labels needed on CHPC:
#   /scratch/general/vast/u1472210/mw_de_labels/<env>/{credit_stride11,pref,corr}_labels.npz, demo_labels_K9.npz
#   /scratch/general/vast/u1472210/scalar_window_labels/<env>/scalar_window_labels.npz
# Regenerate manifests (only if you change the design):
#   python scripts/generate_mixed_sweep_manifest.py [--alg ipl]
#
# Walltime per GPU job: CPL 06:00:00, PIQL 12:00:00, IPL 12:00:00 (4 packed runs at 250k steps;
# override CPL_TIME / PIQL_TIME / IPL_TIME, and lower them if the QOS caps walltime).
# IPL does every update on the pooled transitions of all K candidates from step 0 (no cheap reward-
# net phase), so it is sized like PIQL, not CPL; IPL_PACK / IPL_CPUS / IPL_MEM override PACK / CPUS /
# MEM for the IPL jobs only (default: the same as the others).
# Env overrides: ARRAY, PACK, CPUS, MEM, WANDB_MODE (default offline; `wandb sync` later),
#   CPL_WANDB_PROJECT (mw-cpl-mixed-sweep), PIQL_WANDB_PROJECT (mw-piql-mixed-sweep),
#   IPL_WANDB_PROJECT (mw-ipl-mixed-sweep), IPL_TAG (default ipl; ipl_reg10 runs the manifest made with
#   `generate_mixed_sweep_manifest.py --alg ipl --reg-coef 10`, results in .../ipl_reg10_s<seed>).

set -euo pipefail
WHICH="${1:-all}"
[[ "$WHICH" =~ ^(cpl|piql|ipl|all)$ ]] || { echo "Usage: bash slurm/submit_mixed_sweep.sh [cpl|piql|ipl|all]"; exit 1; }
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
if [[ "$WHICH" == "ipl" ]]; then
    TAG="${IPL_TAG:-ipl}"                                  # ipl, or e.g. ipl_reg10 (generate_mixed_sweep_manifest.py --reg-coef 10)
    [[ -f "slurm/manifests/mixed_sweep_${TAG}/manifest.tsv" ]] || { echo "ERROR: no manifest slurm/manifests/mixed_sweep_${TAG}"; exit 1; }
    RUNS_ROOT="$IPL_RUNS_ROOT" MANIFEST="slurm/manifests/mixed_sweep_${TAG}/manifest.tsv" WANDB_PROJECT="${IPL_WANDB_PROJECT:-mw-${TAG//_/-}-mixed-sweep}" \
        PACK="${IPL_PACK:-$PACK}" CPUS="${IPL_CPUS:-$CPUS}" MEM="${IPL_MEM:-$MEM}" \
        submit_packed "mixsweep_${TAG}" "${ARRAY:-1-288}" "${IPL_TIME:-12:00:00}" slurm/mixed_sweep.sbatch
fi
