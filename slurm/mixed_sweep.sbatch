#!/bin/bash
# One run of the mixing-ratio sweep (scripts/generate_mixed_sweep_manifest.py).
# Run through slurm/pack_gpu.sbatch (4 tasks per GPU) by slurm/submit_mixed_sweep.sh,
# which sets MANIFEST; SLURM_ARRAY_TASK_ID is the manifest line (config <tab> run path).
# Resume: resubmit the same task -- the trainer resumes from final_model.pt, wandb
# continues via wandb_run_id.txt, and runs with a training_complete sentinel are skipped.

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/uufs/chpc.utah.edu/common/home/u1472210/cpl/slurm/logs/%x_%A_%a.out
#SBATCH --error=/uufs/chpc.utah.edu/common/home/u1472210/cpl/slurm/logs/%x_%A_%a.err

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f "${REPO_ROOT}/setup_shell.sh" ]] || { echo "ERROR: no setup_shell.sh in ${REPO_ROOT}"; exit 1; }
: "${MANIFEST:?set MANIFEST (see slurm/submit_mixed_sweep.sh)}"
: "${SLURM_ARRAY_TASK_ID:?}"

LINE="$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${REPO_ROOT}/${MANIFEST}")"
[[ -n "$LINE" ]] || { echo "No manifest entry for task ${SLURM_ARRAY_TASK_ID}"; exit 1; }
IFS=$'\t' read -r CONFIG_REL RUN_REL <<< "$LINE"
CONFIG_PATH="${REPO_ROOT}/${CONFIG_REL}"
# RUNS_ROOT=<dir>: write the run folders (and W&B files) under <dir> instead of the repo, e.g. on scratch.
OUT_ROOT="${RUNS_ROOT:-$REPO_ROOT}"
[[ -n "${RUNS_ROOT:-}" ]] && export WANDB_DIR="${WANDB_DIR:-$RUNS_ROOT}"
RUN_PATH="${OUT_ROOT}/${RUN_REL}"
# SMOKE=<tag>: write under runs/_smoke_mixed_sweep/<tag>/ so no real run dir/sentinel is touched
# and smoke tests of different partitions never share a folder.
[[ -n "${SMOKE:-}" ]] && RUN_PATH="${OUT_ROOT}/runs/_smoke_mixed_sweep/${SMOKE}/${RUN_REL#runs/}"
# TRAIN_SETS: extra "--set k=v" overrides for train.py (space-separated k=v list).
SET_ARGS=(); for kv in ${TRAIN_SETS:-}; do SET_ARGS+=(--set "$kv"); done
DEVICE="${DEVICE:-cuda}"

NAME="${RUN_REL#runs/}"                    # mw_mixed_sweep/<env>/<base>+<expert>_rNN/<alg>_s<seed>
[[ -n "${SMOKE:-}" ]] && NAME="smoke/${NAME}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-$NAME}"
export WANDB_GROUP="${WANDB_GROUP:-$(dirname "$NAME")}"

echo "TASK=${SLURM_ARRAY_TASK_ID}  CONFIG=${CONFIG_PATH}  RUN=${RUN_PATH}  DEVICE=${DEVICE}"
if [[ -f "${RUN_PATH}/training_complete" ]]; then
    echo "Already completed -- skipping."; exit 0
fi
[[ -f "$CONFIG_PATH" ]] || { echo "ERROR: config not found: ${CONFIG_PATH}"; exit 1; }

. "${REPO_ROOT}/setup_shell.sh"
mkdir -p "$RUN_PATH"
python3 "${REPO_ROOT}/scripts/train.py" --config "$CONFIG_PATH" --path "$RUN_PATH" --device "$DEVICE" ${SET_ARGS[@]+"${SET_ARGS[@]}"}
touch "${RUN_PATH}/training_complete"
echo "Training complete -- sentinel written."
