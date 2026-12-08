#!/bin/bash
# Quick pre-flight for the mixing sweep: 1 GPU job x 4 packed tasks per algorithm,
# 2000 steps each (eval every 1000, 2 episodes), written to runs/_smoke_mixed_sweep/<partition>/
# (the real run dirs are untouched). Tasks cover all 3 bases, both experts, ratios 1/5/10/30:
#   1   scalar_window+demo r01 button     64  scalar_window+corr r05 door
#   190 credit_s11+corr r30 plate         223 pref+demo r10 drawer
# PIQL runs reward_steps=500 so both its reward phase and policy phase are exercised.
# IPL (mixed_sweep_ipl, same four tasks) has no reward phase; it is NOT part of `all` -- run `ipl` on its own.
# PARTITION=soc-gpu-kp|dbrown-gpu-np|... picks the partition; each gets its own output folder.
# Usage (repo root on CHPC):  bash slurm/smoke_mixed_sweep.sh [cpl|piql|ipl|all]
set -euo pipefail
WHICH="${1:-all}"
[[ "$WHICH" =~ ^(cpl|piql|ipl|all)$ ]] || { echo "Usage: bash slurm/smoke_mixed_sweep.sh [cpl|piql|ipl|all]"; exit 1; }
[[ -f setup_shell.sh ]] || { echo "ERROR: run from the repo root"; exit 1; }
mkdir -p slurm/logs
export PARTITION="${PARTITION:-soc-gpu-class-grn}"
. slurm/pack_gpu_submit.sh
export DEVICE=cuda WANDB_MODE=offline SMOKE="$PARTITION"
SM="trainer_kwargs.total_steps=2000 trainer_kwargs.eval_freq=1000 trainer_kwargs.eval_kwargs.num_ep=2"
if [[ "$WHICH" == cpl || "$WHICH" == all ]]; then
    MANIFEST=slurm/manifests/mixed_sweep_cpl/manifest.tsv WANDB_PROJECT=smoke TRAIN_SETS="$SM" \
        submit_packed smoke_mix_cpl "1,64,190,223" 00:30:00 slurm/mixed_sweep.sbatch
fi
if [[ "$WHICH" == piql || "$WHICH" == all ]]; then
    MANIFEST=slurm/manifests/mixed_sweep_piql/manifest.tsv WANDB_PROJECT=smoke TRAIN_SETS="$SM alg_kwargs.reward_steps=500" \
        submit_packed smoke_mix_piql "1,64,190,223" 00:30:00 slurm/mixed_sweep.sbatch
fi
if [[ "$WHICH" == ipl ]]; then
    RUNS_ROOT="$IPL_RUNS_ROOT" MANIFEST=slurm/manifests/mixed_sweep_ipl/manifest.tsv WANDB_PROJECT=smoke TRAIN_SETS="$SM" \
        PACK="${IPL_PACK:-$PACK}" CPUS="${IPL_CPUS:-$CPUS}" MEM="${IPL_MEM:-$MEM}" \
        submit_packed smoke_mix_ipl "1,64,190,223" 00:30:00 slurm/mixed_sweep.sbatch
fi
