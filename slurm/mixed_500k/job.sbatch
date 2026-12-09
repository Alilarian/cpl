#!/bin/bash
# One GPU job of the 500k mixing sweep: runs a group of manifest lines side by side on one GPU.
# Submitted only by slurm/mixed_500k/submit.sh, which passes --output/--error and sets:
#   TASK_GROUPS     space-separated groups of comma-separated manifest line numbers; array index i runs group i
#   RUNS_ROOT       run folders are $RUNS_ROOT/<manifest run path>; logs and W&B files go there too (scratch)
#   CONDA_ENV_NAME  cpl_gpu (rai-gpu-grn, granite-gpu, soc-gpu-kp) or cpl_gpu_bw (soc-gpu-class-grn, Blackwell)
#   WANDB_MODE, WANDB_PROJECT
# A manifest line with a resume folder (the finished 250k ARIC run, in the repo) starts by COPYING its log.csv and
# final_model.pt into the new run folder; the 250k folder itself is only read. A run cut by the walltime resumes
# from its own final_model.pt (saved every 5k steps) when submit.sh is run again.
# Local test overrides: MANIFEST, RESUME_ROOT, SETUP_SHELL, TRAIN_SETS ("k=v k=v" passed to train.py as --set).

#SBATCH --nodes=1
#SBATCH --ntasks=1

set -uo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?}"
HERE="${REPO_ROOT}/slurm/mixed_500k"
MANIFEST="${MANIFEST:-${HERE}/manifest.tsv}"
RESUME_ROOT="${RESUME_ROOT:-$REPO_ROOT}"
: "${TASK_GROUPS:?}" "${RUNS_ROOT:?}" "${SLURM_ARRAY_TASK_ID:?}"
LOGS="${RUNS_ROOT}/logs"

read -r -a GROUPS_ARR <<< "$TASK_GROUPS"
IFS=, read -r -a TASKS <<< "${GROUPS_ARR[$(( SLURM_ARRAY_TASK_ID - 1 ))]}"
N=${#TASKS[@]}
THREADS=$(( ${SLURM_CPUS_PER_TASK:-$N} / N )); (( THREADS < 1 )) && THREADS=1
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
export WANDB_DIR="${RUNS_ROOT}/wandb"
mkdir -p "$WANDB_DIR" "$LOGS"
PREFIX="${LOGS}/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}"
SET_ARGS=(); for kv in ${TRAIN_SETS:-}; do SET_ARGS+=(--set "$kv"); done

echo "TASKS  = ${TASKS[*]}  (group ${SLURM_ARRAY_TASK_ID} of ${#GROUPS_ARR[@]})"
echo "NODE   = $(hostname)   GPU = $(nvidia-smi -L 2>/dev/null | head -1)"
echo "CPUS   = ${SLURM_CPUS_PER_TASK:-?} (${THREADS} per run)   ENV = ${CONDA_ENV_NAME:-?}   RUNS_ROOT = ${RUNS_ROOT}"

set +u; export REPO_ROOT; . "${SETUP_SHELL:-${REPO_ROOT}/setup_shell.sh}" </dev/null; set -u
if ! python -c "import torch; torch.nn.functional.dropout(torch.ones(8, device='cuda'), 0.5).sum().item()" ; then
    echo "ERROR: PyTorch in '${CONDA_ENV_NAME:-?}' cannot run on this GPU (Blackwell needs cpl_gpu_bw)."; exit 1
fi

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv -l 60 \
    > "${PREFIX}_g${SLURM_ARRAY_TASK_ID}.gpu.csv" 2>/dev/null &
SMI_PID=$!

run_task() {   # run_task <manifest line>
    local t="$1" cfg rel old run src
    IFS=$'\t' read -r cfg rel old <<< "$(sed -n "${t}p" "$MANIFEST")"
    [[ "$cfg" == /* ]] || cfg="${REPO_ROOT}/${cfg}"
    run="${RUNS_ROOT}/${rel}"
    echo "line ${t}: ${rel}"
    if [[ -f "${run}/training_complete" ]]; then echo "already complete -- skipping"; return 0; fi
    mkdir -p "$run"
    if [[ "$old" != "-" && ! -f "${run}/final_model.pt" ]]; then
        src="${RESUME_ROOT}/${old}"
        if [[ ! -f "$src/final_model.pt" || ! -f "$src/log.csv" || ! -f "$src/training_complete" ]]; then
            echo "ERROR: no finished run to resume from in ${src}"; return 1
        fi
        # checkpoint last and by rename: if it is there, the log was copied completely
        cp "$src/log.csv" "$run/log.csv" && cp "$src/final_model.pt" "$run/final_model.pt.tmp" \
            && mv "$run/final_model.pt.tmp" "$run/final_model.pt" || return 1
        echo "resuming from ${src}"
    fi
    WANDB_RUN_NAME="${rel#runs/}" WANDB_GROUP="$(dirname "${rel#runs/}")" \
        python "${REPO_ROOT}/scripts/train.py" --config "$cfg" --path "$run" --device cuda ${SET_ARGS[@]+"${SET_ARGS[@]}"} \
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
