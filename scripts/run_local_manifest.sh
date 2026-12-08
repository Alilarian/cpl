#!/bin/bash
# Run every line of a manifest (config <tab> run path) on this machine, N_WORKERS at a time on the local GPU.
# Resumable: runs with a training_complete sentinel are skipped; an interrupted run resumes from its
# final_model.pt (saved every eval, 5k steps) when the script is started again.
#
#   bash scripts/run_local_manifest.sh configs/local_single_250k/manifest.tsv [N_WORKERS=8]
#
# Env overrides:
#   ONLY='regex'        run only manifest lines whose run path matches (grep -E), e.g. ONLY='/demo/' or ONLY='drawer.*cpl_s0'
#   SMOKE=<tag>         write under runs/_smoke_local/<tag>/... instead of the real run dir (no real sentinel is touched)
#   TRAIN_SETS="k=v .." extra train.py --set overrides, e.g. "trainer_kwargs.total_steps=3000 trainer_kwargs.eval_freq=3000"
#   STAGE_STEPS=N       stop every run at step N (writes stage_N_complete, not training_complete). Running the
#                       script again without STAGE_STEPS resumes the runs to their full length from final_model.pt
#                       (optimizer, LR schedule and step restored; log.csv is appended), e.g. for successive halving.
#   THREADS             torch/OMP threads per run (default 2; 8 runs x 2 = 16 cores)
#   WANDB_MODE          default offline (the local key 401s; `wandb sync` later). WANDB_PROJECT default mw-local-single-250k.
# Per-run output: <run dir>/train.out. Queue events: <manifest dir>/queue.log
set -uo pipefail

MANIFEST="${1:?usage: bash scripts/run_local_manifest.sh <manifest.tsv> [N_WORKERS]}"
N_WORKERS="${2:-8}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
[[ -f "$MANIFEST" ]] || { echo "ERROR: no manifest $MANIFEST"; exit 1; }

export PY="${PY:-/home/alilarian/enter/envs/mujoco_cap/bin/python}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO_ROOT"
export THREADS="${THREADS:-2}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_PROJECT="${WANDB_PROJECT:-mw-local-single-250k}"
export SMOKE="${SMOKE:-}" TRAIN_SETS="${TRAIN_SETS:-}" STAGE_STEPS="${STAGE_STEPS:-}"
export QUEUE_LOG="$(dirname "$MANIFEST")/queue${SMOKE:+_smoke_$SMOKE}.log"
[[ -z "$STAGE_STEPS" || "$STAGE_STEPS" =~ ^[0-9]+$ ]] || { echo "ERROR: STAGE_STEPS must be an integer"; exit 1; }

run_one() {   # run_one <config> <run path>
    local cfg="$1" run="$2" name
    name="${run#runs/}"
    [[ -n "$SMOKE" ]] && run="runs/_smoke_local/${SMOKE}/${run#runs/}"
    local sentinel="training_complete"
    [[ -n "$STAGE_STEPS" ]] && sentinel="stage_${STAGE_STEPS}_complete"
    if [[ -f "$run/training_complete" || -f "$run/$sentinel" ]]; then echo "$(date '+%F %T') SKIP  $run (complete)" >> "$QUEUE_LOG"; return 0; fi
    mkdir -p "$run"
    local sets=(); for kv in $TRAIN_SETS; do sets+=(--set "$kv"); done
    [[ -n "$STAGE_STEPS" ]] && sets+=(--set "trainer_kwargs.total_steps=$STAGE_STEPS")   # PIQL T_max stays 250k
    echo "$(date '+%F %T') START $run${STAGE_STEPS:+ (to step $STAGE_STEPS)}" >> "$QUEUE_LOG"
    if WANDB_RUN_NAME="$name" WANDB_GROUP="$(dirname "$name")" \
        "$PY" scripts/train.py --config "$cfg" --path "$run" --device cuda ${sets[@]+"${sets[@]}"} >> "$run/train.out" 2>&1; then
        touch "$run/$sentinel"
        echo "$(date '+%F %T') DONE  $run${STAGE_STEPS:+ (stage $STAGE_STEPS)}" >> "$QUEUE_LOG"
    else
        echo "$(date '+%F %T') FAIL  $run (see $run/train.out)" >> "$QUEUE_LOG"
    fi
}
export -f run_one

LINES=$(grep -E "${ONLY:-.}" "$MANIFEST" | grep -v '^\s*$') || { echo "no manifest line matches ONLY='${ONLY:-}'"; exit 1; }
echo "$(echo "$LINES" | wc -l) runs, $N_WORKERS at a time, $THREADS threads each -> log $QUEUE_LOG"
echo "$LINES" | tr '\t' '\n' | xargs -d '\n' -n 2 -P "$N_WORKERS" bash -c 'run_one "$0" "$1"'
echo "queue finished: $(grep -c ' DONE ' "$QUEUE_LOG") done, $(grep -c ' FAIL ' "$QUEUE_LOG") failed (cumulative in $QUEUE_LOG)"
