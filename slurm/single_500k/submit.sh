#!/bin/bash
# Final matched single-type runs, ARIC (= CPL) vs PIQL, on CHPC.
# Everything for them lives in slurm/single_500k/ (this script, job.sbatch, manifest.tsv, configs/, labels.sha256, logs/);
# run folders and W&B files go to RUNS_ROOT on scratch, not to the repo's runs/ or slurm/logs/.
#
#   120 runs = {ARIC, PIQL} x {demo, corr, pref, scalar_window, credit_s11}
#              x {button-press, door-open, drawer-open, plate-slide} x seeds {0, 1, 2}; Intervention is not rerun.
#   Every run: 500k steps, 10k labels (random draw, subsample seed 0; the same rows for ARIC and PIQL), no warm-up,
#   tuned learning rates (slurm/lr_tune): ARIC 1e-4 constant, PIQL 1e-3 on a 500k cosine (actor; the critic, value
#   and reward optimizers keep 1e-3).
#   (made by scripts/generate_local_single_manifest.py --out slurm/single_500k --run-root runs/single_500k
#    --seeds 0 1 2 --lr-cpl 1e-4 --lr-piql 1e-3 --steps 500000 --labels-dir /scratch/general/vast/u1472210/mw_de_labels
#    --scalar-window-dir /scratch/general/vast/u1472210/scalar_window_labels --write-sha256)
#
# Usage, from the repo root on CHPC:
#   bash slurm/single_500k/submit.sh            submit every run that has no training_complete yet
#   bash slurm/single_500k/submit.sh status     progress per run, and these runs' jobs in the queue
#   DRY_RUN=1 bash slurm/single_500k/submit.sh  show the GPU groups and sbatch commands without submitting
# Rerunning submit.sh after jobs end (e.g. a walltime kill) resubmits only the unfinished runs; they resume from
# their final_model.pt. Don't rerun it while these jobs are still queued or running (the script refuses).
#
# Packing: PACK runs per GPU (default 5; 4-6), grouped so every GPU gets a mix of slow PIQL and fast CPL runs
# (the manifest is ordered slowest first and dealt out in a snake pattern: at most one PIQL-demo run per GPU),
# and the GPU jobs alternate between the partitions in PARTITIONS:
#   rai-gpu-grn        qos rai-gpu-grn,          account rai,    env cpl_gpu     (H200)
#   soc-gpu-class-grn  qos soc-gpu-students-grn, account dbrown, env cpl_gpu_bw  (Blackwell)
#   granite-gpu        qos granite-gpu,          account dbrown, env cpl_gpu     (H100 / L40S)
# and SHORT_GPUS GPU jobs (default 4, i.e. 20 runs) on SHORT_PARTITION take only short ARIC runs (Rating, Comparison,
# Correction, Highlight; 5 of each by default):
#   soc-gpu-kp         qos soc-gpu-kp,           account soc-gpu-kp, env cpl_gpu (P100, kingspeak cluster: submitted
#                      with --clusters=kingspeak; squeue looks at CLUSTERS="granite,kingspeak"). Speed not measured.
# Timing from the tuning (5 runs per GPU, 100k steps): PIQL demo 2.7-3.0 h, other PIQL 1.0-1.7 h, CPL 0.6-1.5 h,
# so about 15 h for the slowest 500k run (PIQL demo). A run cut by the walltime resumes when submit.sh is rerun.
# Env overrides: PACK, CPUS (default 2 x PACK), MEM (64G), TIME (default 24:00:00, lowered to each QOS's MaxWall),
#   PARTITIONS ("rai-gpu-grn soc-gpu-class-grn granite-gpu"), SHORT_PARTITION (soc-gpu-kp), SHORT_GPUS (4; 0 = none),
#   CLUSTERS (granite,kingspeak), RUNS_ROOT (/scratch/general/vast/u1472210/single_500k),
#   WANDB_MODE (offline; `wandb sync $RUNS_ROOT/wandb/wandb/offline-run-*` later), WANDB_PROJECT (mw-single-500k),
#   SKIP_HASH=1 (skip the label checksum check), DRY_RUN=1.

set -euo pipefail
[[ -f setup_shell.sh && -f slurm/single_500k/job.sbatch ]] || { echo "ERROR: run from the repo root"; exit 1; }
HERE=slurm/single_500k
MANIFEST="${HERE}/manifest.tsv"
RUNS_ROOT="${RUNS_ROOT:-/scratch/general/vast/u1472210/single_500k}"
PACK="${PACK:-5}"
CPUS="${CPUS:-$(( 2 * PACK ))}"
MEM="${MEM:-64G}"
TIME="${TIME:-24:00:00}"
read -r -a PARTS <<< "${PARTITIONS:-rai-gpu-grn soc-gpu-class-grn granite-gpu}"
SHORT_PARTITION="${SHORT_PARTITION:-soc-gpu-kp}"
SHORT_GPUS="${SHORT_GPUS:-4}"
CLUSTERS="${CLUSTERS:-granite,kingspeak}"       # where squeue looks for these jobs
NLINES=$(grep -c . "$MANIFEST")

run_path() { sed -n "${1}p" "$MANIFEST" | cut -f2; }
sq() { squeue -M "$CLUSTERS" "$@" 2>/dev/null || squeue "$@" 2>/dev/null || true; }   # both clusters' queues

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
    sq -u "$USER" -o "%.12i %.14j %.10P %.8T %.10M %.10l %R" | grep -E "CLUSTER|JOBID|s500k_" || true
    exit 0
fi

(( PACK >= 1 )) || { echo "ERROR: PACK must be >= 1"; exit 1; }
(( PACK >= 4 && PACK <= 6 )) || echo "NOTE: PACK=${PACK} is outside the planned 4-6 runs per GPU"
if [[ -z "${DRY_RUN:-}" ]] && sq -u "$USER" -h -o "%j" | grep -q '^s500k_'; then
    echo "ERROR: s500k_ jobs are still queued/running (bash slurm/single_500k/submit.sh status); resubmit after they end."; exit 1
fi

# 1. CHPC's label files must be the local files (the same ones the tuning used for door-open/drawer-open).
if [[ -z "${SKIP_HASH:-}" ]]; then
    echo "Checking $(grep -c . "${HERE}/labels.sha256") label files against the local copies (sha256) ..."
    sha256sum --quiet -c "${HERE}/labels.sha256" || { echo "ERROR: label files differ from the local copies (see above)"; exit 1; }
    echo "  all identical"
fi

# 2. Unfinished runs.
TASKS=()
for (( t = 1; t <= NLINES; t++ )); do
    [[ -f "${RUNS_ROOT}/$(run_path "$t")/training_complete" ]] || TASKS+=("$t")
done
(( ${#TASKS[@]} > 0 )) || { echo "All ${NLINES} runs are complete."; exit 0; }

# 2a. SHORT_GPUS GPU jobs on SHORT_PARTITION take short ARIC (CPL) runs, PACK each: the four non-demo types
#     (about 4 h at 500k on granite), taken in turn so every type is represented. SHORT_GPUS=0: none.
SHORT=()
if (( SHORT_GPUS > 0 )); then
    declare -A BYTYPE=()
    for t in "${TASKS[@]}"; do
        rel=$(run_path "$t"); typ=$(basename "$(dirname "$rel")")
        [[ "$(basename "$rel")" == cpl_* && "$typ" != demo ]] && BYTYPE[$typ]="${BYTYPE[$typ]:-} $t"
    done
    for (( i = 0; ${#SHORT[@]} < SHORT_GPUS * PACK; i++ )); do
        added=0
        for typ in scalar_window pref corr credit_s11; do
            read -r -a xs <<< "${BYTYPE[$typ]:-}"
            if (( i < ${#xs[@]} && ${#SHORT[@]} < SHORT_GPUS * PACK )); then SHORT+=("${xs[$i]}"); added=1; fi
        done
        (( added )) || break
    done
fi
SHORT_GRP=()
for (( k = 0; k < ${#SHORT[@]}; k += PACK )); do
    SHORT_GRP+=("$(IFS=,; echo "${SHORT[*]:k:PACK}")")
done

# 2b. Every other run: dealt into GPU groups in a snake pattern (manifest order = slowest first), so each GPU gets
#     a mix of slow PIQL and fast CPL runs; the groups alternate between the partitions in PARTITIONS.
REST=()
for t in "${TASKS[@]}"; do [[ " ${SHORT[*]} " == *" $t "* ]] || REST+=("$t"); done
n=${#REST[@]}
G=$(( (n + PACK - 1) / PACK ))
declare -a GRP=()
for (( k = 0; k < n; k++ )); do
    r=$(( k / G )); p=$(( k % G ))
    if (( r % 2 )); then g=$(( G - 1 - p )); else g=$p; fi
    GRP[$g]="${GRP[$g]:+${GRP[$g]},}${REST[$k]}"
done
echo "${#TASKS[@]} unfinished run(s) -> $(( G + ${#SHORT_GRP[@]} )) GPU job(s) of up to ${PACK}, ${CPUS} CPUs and ${MEM} each:"
echo "  ${#SHORT[@]} short CPL run(s) on ${SHORT_PARTITION} (${#SHORT_GRP[@]} GPU jobs), ${n} on ${PARTS[*]} (${G} GPU jobs)"

# 3. One array job per partition.
to_min() {   # D-HH:MM:SS or HH:MM:SS -> minutes ("" if unreadable)
    local s="$1" d=0 h m x
    [[ "$s" == *-* ]] && { d="${s%%-*}"; s="${s#*-}"; }
    IFS=: read -r h m x <<< "$s"
    if [[ "$d" =~ ^[0-9]+$ && "$h" =~ ^[0-9]+$ && "$m" =~ ^[0-9]+$ ]]; then echo $(( 10#$d * 1440 + 10#$h * 60 + 10#$m )); fi
}
submit_part() {   # submit_part <partition> <group> ...
    local part="$1" qos acct env tag cluster="" t maxwall i l x names
    shift
    local groups=("$@")
    (( ${#groups[@]} )) || return 0
    case "$part" in
        rai-gpu-grn)       qos=rai-gpu-grn;          acct=rai;        env=cpl_gpu;    tag=rai ;;
        soc-gpu-class-grn) qos=soc-gpu-students-grn; acct=dbrown;     env=cpl_gpu_bw; tag=soc ;;
        granite-gpu)       qos=granite-gpu;          acct=dbrown;     env=cpl_gpu;    tag=granite ;;
        soc-gpu-kp)        qos=soc-gpu-kp;           acct=soc-gpu-kp; env=cpl_gpu;    tag=kp; cluster=kingspeak ;;
        *) echo "ERROR: no qos/account known for partition ${part}"; exit 1 ;;
    esac
    t="$TIME"
    maxwall=$(sacctmgr -nP show qos "$qos" format=MaxWall 2>/dev/null | head -1 || true)
    if [[ -n "$maxwall" && -n "$(to_min "$maxwall")" && -n "$(to_min "$TIME")" ]] && (( $(to_min "$maxwall") < $(to_min "$TIME") )); then
        t="$maxwall"; echo "  ${part}: walltime lowered to the QOS MaxWall ${maxwall}"
    fi
    echo "== ${part} (${cluster:-granite}, ${qos}/${acct}, env ${env}, time ${t}): ${#groups[@]} GPU job(s)"
    for (( i = 0; i < ${#groups[@]}; i++ )); do
        names=""
        IFS=, read -r -a members <<< "${groups[$i]}"
        for l in "${members[@]}"; do x=$(run_path "$l"); x="${x#runs/single_500k/mw_}"; names+=" ${x/-v2/}"; done
        echo "   g$((i + 1)): lines ${groups[$i]} ->${names}"
    done
    cmd=(sbatch ${cluster:+--clusters="$cluster"} --job-name="s500k_${tag}" --array="1-${#groups[@]}" --time="$t"
         --partition="$part" --qos="$qos" --account="$acct" --gres=gpu:1 --cpus-per-task="$CPUS" --mem="$MEM"
         --output="${PWD}/${HERE}/logs/%x_%A_g%a.out" --error="${PWD}/${HERE}/logs/%x_%A_g%a.err"
         "${HERE}/job.sbatch")
    if [[ -n "${DRY_RUN:-}" ]]; then
        echo "   DRY_RUN: ${cmd[*]}"
    else
        TASK_GROUPS="${groups[*]}" RUNS_ROOT="$RUNS_ROOT" CONDA_ENV_NAME="$env" DEVICE=cuda \
            WANDB_MODE="${WANDB_MODE:-offline}" WANDB_PROJECT="${WANDB_PROJECT:-mw-single-500k}" "${cmd[@]}"
    fi
}
[[ -n "${DRY_RUN:-}" ]] || mkdir -p "${HERE}/logs" "$RUNS_ROOT"
for (( pi = 0; pi < ${#PARTS[@]}; pi++ )); do
    groups=()
    for (( g = pi; g < G; g += ${#PARTS[@]} )); do groups+=("${GRP[$g]}"); done
    submit_part "${PARTS[$pi]}" "${groups[@]}"
done
submit_part "$SHORT_PARTITION" "${SHORT_GRP[@]}"
echo "Logs: ${HERE}/logs/   Runs: ${RUNS_ROOT}/runs/single_500k/   Progress: bash ${HERE}/submit.sh status"
