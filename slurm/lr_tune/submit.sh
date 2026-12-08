#!/bin/bash
# Learning-rate tuning for the matched single-type runs (ARIC = CPL vs PIQL), on CHPC.
# Everything for it lives in slurm/lr_tune/ (this script, job.sbatch, manifest.tsv, configs/, labels.sha256, logs/);
# run folders and W&B files go to RUNS_ROOT on scratch, not to the repo's runs/ or slurm/logs/.
#
#   60 runs = lr {3e-5, 1e-4, 1e-3} x {CPL, PIQL} x {demo, corr, pref, scalar_window, credit_s11}
#             x {door-open, drawer-open} x tuning seed 100; 10k labels (random draw, seed 0), no warm-up,
#             100k steps: the first 100k of a final 250k run (PIQL cosine T_max stays 250k; resumable to 250k).
#   (made by scripts/generate_local_single_manifest.py; see its docstring)
#
# Usage, from the repo root on CHPC:
#   bash slurm/lr_tune/submit.sh            submit every run that has no training_complete yet
#   bash slurm/lr_tune/submit.sh status     progress per run, and this tuning's jobs in the queue
#   DRY_RUN=1 bash slurm/lr_tune/submit.sh  show the GPU groups and sbatch commands without submitting
# Rerunning submit.sh after jobs end (e.g. a walltime kill) resubmits only the unfinished runs; they resume from
# their final_model.pt. Don't rerun it while this tuning's jobs are still queued or running (the script refuses).
#
# Packing: PACK runs per GPU (default 5; 4-6), grouped so every GPU gets a mix of slow PIQL and fast CPL runs
# (the manifest is ordered slowest first and dealt out in a snake pattern), and the GPU jobs alternate between
# the partitions in PARTITIONS:
#   rai-gpu-grn        qos rai-gpu-grn,          account rai,    env cpl_gpu     (H200)
#   soc-gpu-class-grn  qos soc-gpu-students-grn, account dbrown, env cpl_gpu_bw  (Blackwell)
# Env overrides: PACK, CPUS (default 2 x PACK), MEM (64G), TIME (default 12:00:00, lowered to each QOS's MaxWall),
#   PARTITIONS ("rai-gpu-grn soc-gpu-class-grn"), RUNS_ROOT (/scratch/general/vast/u1472210/lr_tune),
#   WANDB_MODE (offline; `wandb sync $RUNS_ROOT/wandb/wandb/offline-run-*` later), WANDB_PROJECT (mw-lr-tune),
#   SKIP_HASH=1 (skip the label checksum check), DRY_RUN=1.

set -euo pipefail
[[ -f setup_shell.sh && -f slurm/lr_tune/job.sbatch ]] || { echo "ERROR: run from the repo root"; exit 1; }
HERE=slurm/lr_tune
MANIFEST="${HERE}/manifest.tsv"
RUNS_ROOT="${RUNS_ROOT:-/scratch/general/vast/u1472210/lr_tune}"
PACK="${PACK:-5}"
CPUS="${CPUS:-$(( 2 * PACK ))}"
MEM="${MEM:-64G}"
TIME="${TIME:-12:00:00}"
read -r -a PARTS <<< "${PARTITIONS:-rai-gpu-grn soc-gpu-class-grn}"
NLINES=$(grep -c . "$MANIFEST")

run_path() { sed -n "${1}p" "$MANIFEST" | cut -f2; }

if [[ "${1:-submit}" == status ]]; then
    done_n=0; run_n=0; wait_n=0
    for (( t = 1; t <= NLINES; t++ )); do
        r="${RUNS_ROOT}/$(run_path "$t")"
        if [[ -f "$r/training_complete" ]]; then s="done"; done_n=$((done_n + 1))
        elif [[ -f "$r/log.csv" ]]; then
            s="step $(awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="step") c=i; next} {v=$c} END{print v}' "$r/log.csv")"
            run_n=$((run_n + 1))
        else s="-"; wait_n=$((wait_n + 1)); fi
        printf "%3d  %-62s %s\n" "$t" "$(run_path "$t")" "$s"
    done
    echo "done ${done_n}, started ${run_n}, not started ${wait_n} (of ${NLINES})"
    squeue -u "$USER" -o "%.12i %.14j %.10P %.8T %.10M %.10l %R" | grep -E "JOBID|lrtune_" || true
    exit 0
fi

(( PACK >= 1 )) || { echo "ERROR: PACK must be >= 1"; exit 1; }
(( PACK >= 4 && PACK <= 6 )) || echo "NOTE: PACK=${PACK} is outside the planned 4-6 runs per GPU"
if [[ -z "${DRY_RUN:-}" ]] && squeue -u "$USER" -h -o "%j" 2>/dev/null | grep -q '^lrtune_'; then
    echo "ERROR: lrtune_ jobs are still queued/running (bash slurm/lr_tune/submit.sh status); resubmit after they end."; exit 1
fi

# 1. CHPC's label files must be the local files the final runs will use.
if [[ -z "${SKIP_HASH:-}" ]]; then
    echo "Checking $(grep -c . "${HERE}/labels.sha256") label files against the local copies (sha256) ..."
    sha256sum --quiet -c "${HERE}/labels.sha256" || { echo "ERROR: label files differ from the local copies (see above)"; exit 1; }
    echo "  all identical"
fi

# 2. Unfinished runs, dealt into GPU groups in a snake pattern (manifest order = slowest first).
TASKS=()
for (( t = 1; t <= NLINES; t++ )); do
    [[ -f "${RUNS_ROOT}/$(run_path "$t")/training_complete" ]] || TASKS+=("$t")
done
n=${#TASKS[@]}
(( n > 0 )) || { echo "All ${NLINES} runs are complete."; exit 0; }
G=$(( (n + PACK - 1) / PACK ))
declare -a GRP=()
for (( k = 0; k < n; k++ )); do
    r=$(( k / G )); p=$(( k % G ))
    if (( r % 2 )); then g=$(( G - 1 - p )); else g=$p; fi
    GRP[$g]="${GRP[$g]:+${GRP[$g]},}${TASKS[$k]}"
done
echo "${n} unfinished run(s) -> ${G} GPU job(s) of up to ${PACK}, ${CPUS} CPUs and ${MEM} each"

# 3. One array job per partition; GPU groups alternate between partitions.
to_min() {   # D-HH:MM:SS or HH:MM:SS -> minutes ("" if unreadable)
    local s="$1" d=0 h m x
    [[ "$s" == *-* ]] && { d="${s%%-*}"; s="${s#*-}"; }
    IFS=: read -r h m x <<< "$s"
    if [[ "$d" =~ ^[0-9]+$ && "$h" =~ ^[0-9]+$ && "$m" =~ ^[0-9]+$ ]]; then echo $(( 10#$d * 1440 + 10#$h * 60 + 10#$m )); fi
}
[[ -n "${DRY_RUN:-}" ]] || mkdir -p "${HERE}/logs" "$RUNS_ROOT"
for (( pi = 0; pi < ${#PARTS[@]}; pi++ )); do
    part="${PARTS[$pi]}"
    case "$part" in
        rai-gpu-grn)       qos=rai-gpu-grn;          acct=rai;    env=cpl_gpu;    short=rai ;;
        soc-gpu-class-grn) qos=soc-gpu-students-grn; acct=dbrown; env=cpl_gpu_bw; short=soc ;;
        granite-gpu)       qos=granite-gpu;          acct=dbrown; env=cpl_gpu;    short=granite ;;
        *) echo "ERROR: no qos/account known for partition ${part}"; exit 1 ;;
    esac
    groups=()
    for (( g = pi; g < G; g += ${#PARTS[@]} )); do groups+=("${GRP[$g]}"); done
    (( ${#groups[@]} )) || continue
    t="$TIME"
    maxwall=$(sacctmgr -nP show qos "$qos" format=MaxWall 2>/dev/null | head -1 || true)
    if [[ -n "$maxwall" && -n "$(to_min "$maxwall")" && -n "$(to_min "$TIME")" ]] && (( $(to_min "$maxwall") < $(to_min "$TIME") )); then
        t="$maxwall"; echo "  ${part}: walltime lowered to the QOS MaxWall ${maxwall}"
    fi
    echo "== ${part} (${qos}/${acct}, env ${env}, time ${t}): ${#groups[@]} GPU job(s)"
    for (( i = 0; i < ${#groups[@]}; i++ )); do
        names=""
        IFS=, read -r -a members <<< "${groups[$i]}"
        for l in "${members[@]}"; do x=$(run_path "$l"); x="${x#runs/lr_tune/mw_}"; names+=" ${x/-v2/}"; done
        echo "   g$((i + 1)): lines ${groups[$i]} ->${names}"
    done
    cmd=(sbatch --job-name="lrtune_${short}" --array="1-${#groups[@]}" --time="$t"
         --partition="$part" --qos="$qos" --account="$acct" --gres=gpu:1 --cpus-per-task="$CPUS" --mem="$MEM"
         --output="${PWD}/${HERE}/logs/%x_%A_g%a.out" --error="${PWD}/${HERE}/logs/%x_%A_g%a.err"
         "${HERE}/job.sbatch")
    if [[ -n "${DRY_RUN:-}" ]]; then
        echo "   DRY_RUN: ${cmd[*]}"
    else
        TASK_GROUPS="${groups[*]}" RUNS_ROOT="$RUNS_ROOT" CONDA_ENV_NAME="$env" DEVICE=cuda \
            WANDB_MODE="${WANDB_MODE:-offline}" WANDB_PROJECT="${WANDB_PROJECT:-mw-lr-tune}" "${cmd[@]}"
    fi
done
echo "Logs: ${HERE}/logs/   Runs: ${RUNS_ROOT}/runs/lr_tune/   Progress: bash ${HERE}/submit.sh status"
