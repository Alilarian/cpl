#!/bin/bash
# One GPU job of the IPL 500k single-feedback runs: runs a group of manifest lines side by side on one GPU.
# Submitted only by slurm/single_500k_ipl/submit.sh, which passes --output/--error (slurm/single_500k_ipl/logs/) and sets:
#   TASK_GROUPS     space-separated groups of comma-separated manifest line numbers; array index i runs group i
#   RUNS_ROOT       run folders are $RUNS_ROOT/<manifest run path>; W&B files go to $RUNS_ROOT/wandb
#   CONDA_ENV_NAME  cpl_gpu (rai-gpu-grn H200, granite-gpu H100/L40S, soc-gpu-kp P100) or cpl_gpu_bw (soc-gpu-class-grn, Blackwell)
#   WANDB_MODE, WANDB_PROJECT
# Per run: log slurm/single_500k_ipl/logs/<job>_<arrayjob>_t<line>.out; on a clean exit the run folder gets training_complete.
# A run that hits the walltime resumes from its final_model.pt (saved every 5k steps) when submit.sh is run again.
# GPU use is sampled every minute into slurm/single_500k_ipl/logs/<job>_<arrayjob>_g<i>.gpu.csv.

#SBATCH --nodes=1
#SBATCH --ntasks=1

set -uo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?}"
HERE="${REPO_ROOT}/slurm/single_500k_ipl"
MANIFEST="${HERE}/manifest.tsv"
LOGS="${HERE}/logs"
: "${TASK_GROUPS:?}" "${RUNS_ROOT:?}" "${SLURM_ARRAY_TASK_ID:?}"

read -r -a GROUPS_ARR <<< "$TASK_GROUPS"
IFS=, read -r -a TASKS <<< "${GROUPS_ARR[$(( SLURM_ARRAY_TASK_ID - 1 ))]}"
N=${#TASKS[@]}
THREADS=$(( ${SLURM_CPUS_PER_TASK:-$N} / N )); (( THREADS < 1 )) && THREADS=1
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
export WANDB_DIR="${RUNS_ROOT}/wandb"
mkdir -p "$WANDB_DIR"
PREFIX="${LOGS}/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}"

echo "TASKS  = ${TASKS[*]}  (group ${SLURM_ARRAY_TASK_ID} of ${#GROUPS_ARR[@]})"
echo "NODE   = $(hostname)   GPU = $(nvidia-smi -L 2>/dev/null | head -1)"
echo "CPUS   = ${SLURM_CPUS_PER_TASK:-?} (${THREADS} per run)   ENV = ${CONDA_ENV_NAME:-?}   RUNS_ROOT = ${RUNS_ROOT}"

set +u; export REPO_ROOT; . "${REPO_ROOT}/setup_shell.sh" </dev/null; set -u
if ! python -c "import torch; torch.nn.functional.dropout(torch.ones(8, device='cuda'), 0.5).sum().item()" ; then
    echo "ERROR: PyTorch in '${CONDA_ENV_NAME}' cannot run on this GPU (Blackwell needs cpl_gpu_bw)."; exit 1
fi

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv -l 60 \
    > "${PREFIX}_g${SLURM_ARRAY_TASK_ID}.gpu.csv" 2>/dev/null &
SMI_PID=$!

run_task() {   # run_task <manifest line>
    local t="$1" cfg rel run
    IFS=$'\t' read -r cfg rel <<< "$(sed -n "${t}p" "$MANIFEST")"
    run="${RUNS_ROOT}/${rel}"
    echo "line ${t}: ${rel}"
    if [[ -f "${run}/training_complete" ]]; then echo "already complete -- skipping"; return 0; fi
    mkdir -p "$run"
    WANDB_RUN_NAME="${rel#runs/}" WANDB_GROUP="$(dirname "${rel#runs/}")" \
        python "${REPO_ROOT}/scripts/train.py" --config "${REPO_ROOT}/${cfg}" --path "$run" --device cuda \
        && touch "${run}/training_complete"
}

PIDS=()
for t in "${TASKS[@]}"; do
    run_task "$t" > "${PREFIX}_t${t}.out" 2>&1 &
    PIDS+=($!)
    echo "line ${t}: started (pid ${PIDS[-1]}), log ${PREFIX}_t${t}.out"
    sleep 5      # stagger start-up (label loading, MuJoCo)
done

FAILED=()
for i in "${!PIDS[@]}"; do
    if wait "${PIDS[$i]}"; then echo "line ${TASKS[$i]}: OK"; else echo "line ${TASKS[$i]}: FAILED -- ${PREFIX}_t${TASKS[$i]}.out"; FAILED+=("${TASKS[$i]}"); fi
done
kill "$SMI_PID" 2>/dev/null || true
(( ${#FAILED[@]} )) && { echo "Failed lines: ${FAILED[*]}"; exit 1; }
echo "All ${N} runs finished."
