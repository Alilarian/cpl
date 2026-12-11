#!/bin/bash
# IPL (MixedIPL) single-feedback runs at 500k steps on CHPC, the IPL counterpart of slurm/single_500k/ (ARIC, PIQL).
#
#   72 runs = {Demonstration, Intervention (cum_estop), Correction, Comparison, Rating, Highlight} x 4 envs x seeds 0-2,
#             IPL lr 1e-4 (picked by slurm/lr_tune_ipl/), actor cosine over 500k, batch 96, 25 eval episodes every 5k.
#   Data: the same label files and the same random 10k rows (subsample seed 0) as the ARIC/PIQL single_500k runs,
#   Rating included (user's choice; the mixing sweep takes the first rows of that file instead). Intervention =
#   cum_estop_mix10000.npz, the file of the existing ARIC/PIQL Intervention runs (those are 250k runs).
#   (made by scripts/generate_local_single_manifest.py --out slurm/single_500k_ipl --run-root runs/single_500k
#    --algs ipl --types demo cum_estop corr pref credit_s11 scalar_window --seeds 0 1 2 --lr-ipl 1e-4 --steps 500000
#    --labels-dir /scratch/general/vast/u1472210/mw_de_labels
#    --scalar-window-dir /scratch/general/vast/u1472210/scalar_window_labels
#    --cum-estop-dir /scratch/general/vast/u1472210/cum_estop_labels_oracle --write-sha256)
# Run folders go next to the ARIC/PIQL ones: RUNS_ROOT/runs/single_500k/<env>/<type>/ipl_lr1e-04_s<seed>.
#
# Usage, from the repo root on a granite login node (soc-gpu-kp jobs go to kingspeak with --clusters):
#   DRY_RUN=1 bash slurm/single_500k_ipl/submit.sh   show the GPU groups and sbatch commands without submitting
#   bash slurm/single_500k_ipl/submit.sh             submit every run that has no training_complete yet
#   bash slurm/single_500k_ipl/submit.sh status      progress per run, and these runs' jobs in the queue
# Rerunning submit.sh after jobs end (e.g. a walltime kill) resubmits only the unfinished runs; they resume from
# their final_model.pt. Runs already in a queued or running job are skipped (job comment = its manifest lines).
#
# One GPU job = 1 GPU running PACK runs side by side (default 4). 72 runs -> 18 GPU jobs:
#   soc-gpu-kp         2 GPU jobs (SHORT_GPUS), non-demo runs only                      P100, kingspeak
#   rai-gpu-grn        } the groups that hold a Demonstration run (one demo per GPU)    H200
#   dbrown-gpu-np      }                                                                A6000, notchpeak
#   soc-gpu-np         }                                                                mixed, <= 12 h, notchpeak
#   (granite-gpu is no longer in the default list: the dbrown account lost that QOS, 2026-12-11)
#   soc-gpu-class-grn  the groups without a Demonstration run (NODEMO_PARTITION)        Blackwell, env cpl_gpu_bw
# Timing estimate from the 250k IPL pilot, doubled: a 500k demo run about 15-19 h on a fast card (about 2 days on the
# RTX PRO 4000, which is why demo is kept off soc-gpu-class-grn); others shorter. Walltime 24h; rerun for leftovers.
# Env overrides: PACK, CPUS (default 2 x PACK), MEM (64G), TIME (24:00:00, lowered to each QOS's MaxWall),
#   PARTITIONS ("rai-gpu-grn dbrown-gpu-np soc-gpu-np"), NODEMO_PARTITION (soc-gpu-class-grn; "" = none), SHORT_PARTITION,
#   SHORT_GPUS (2; 0 = none), CLUSTERS, RUNS_ROOT, WANDB_MODE (offline), WANDB_PROJECT (mw-single-500k),
#   SKIP_HASH=1, DRY_RUN=1.
#   TYPES="cum_estop"  submit only these feedback types (demo cum_estop corr pref credit_s11 scalar_window; default all).
#   Other partitions usable in PARTITIONS / NODEMO_PARTITION / SHORT_PARTITION: dbrown-gpu-np, soc-gpu-np (notchpeak).

set -euo pipefail
[[ -f setup_shell.sh && -f slurm/single_500k_ipl/job.sbatch ]] || { echo "ERROR: run from the repo root"; exit 1; }
HERE=slurm/single_500k_ipl
MANIFEST="${HERE}/manifest.tsv"
RUNS_ROOT="${RUNS_ROOT:-/scratch/general/vast/u1472210/single_500k}"
PACK="${PACK:-4}"
CPUS="${CPUS:-$(( 2 * PACK ))}"
MEM="${MEM:-64G}"
TIME="${TIME:-24:00:00}"
read -r -a PARTS <<< "${PARTITIONS:-rai-gpu-grn dbrown-gpu-np soc-gpu-np}"
NODEMO_PARTITION="${NODEMO_PARTITION-soc-gpu-class-grn}"
SHORT_PARTITION="${SHORT_PARTITION:-soc-gpu-kp}"
SHORT_GPUS="${SHORT_GPUS:-2}"
CLUSTERS="${CLUSTERS:-granite,kingspeak,notchpeak}"       # where squeue looks for these jobs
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
    sq -u "$USER" -o "%.12i %.14j %.10P %.8T %.10M %.10l %R" | grep -E "CLUSTER|JOBID|ipl5_" || true
    exit 0
fi

(( PACK >= 1 )) || { echo "ERROR: PACK must be >= 1"; exit 1; }
(( PACK >= 4 && PACK <= 6 )) || echo "NOTE: PACK=${PACK} is outside the planned 4-6 runs per GPU"
# 1. CHPC's label files must be the local files (the ARIC/PIQL single_500k runs use the same ones).
if [[ -z "${SKIP_HASH:-}" ]]; then
    echo "Checking $(grep -c . "${HERE}/labels.sha256") label files against the local copies (sha256) ..."
    sha256sum --quiet -c "${HERE}/labels.sha256" || { echo "ERROR: label files differ from the local copies (see above)"; exit 1; }
    echo "  all identical"
fi

# 2. Unfinished runs.
TASKS=()
for (( t = 1; t <= NLINES; t++ )); do
    rel=$(run_path "$t")
    [[ -z "${TYPES:-}" || " ${TYPES} " == *" $(basename "$(dirname "$rel")") "* ]] || continue
    [[ -f "${RUNS_ROOT}/${rel}/training_complete" ]] || TASKS+=("$t")
done
(( ${#TASKS[@]} > 0 )) || { echo "Nothing to submit: every selected run is complete (TYPES='${TYPES:-all}')."; exit 0; }

# Never start a second writer in a run folder: leave out lines that a queued or running ipl5_ job already holds.
held=",$(sq -u "$USER" -h -o "%j|%k" | awk -F'|' '$1 ~ /^ipl5_/ {print $2}' | tr '\n' ','),"
FREE=(); skipped=0
for t in "${TASKS[@]}"; do
    if [[ "$held" == *",$t,"* ]]; then skipped=$((skipped + 1)); else FREE+=("$t"); fi
done
(( skipped == 0 )) || echo "Skipping ${skipped} run(s) already in a queued or running job."
(( ${#FREE[@]} )) || { echo "Nothing to submit: every unfinished run is already queued or running."; exit 0; }
TASKS=("${FREE[@]}")

# 2a. SHORT_GPUS GPU jobs on SHORT_PARTITION take non-demo IPL runs, PACK each, lightest types first and taken in
#     turn so every type is represented. SHORT_GPUS=0: none.
SHORT=()
if (( SHORT_GPUS > 0 )); then
    declare -A BYTYPE=()
    for t in "${TASKS[@]}"; do
        rel=$(run_path "$t"); typ=$(basename "$(dirname "$rel")")
        [[ "$(basename "$rel")" == ipl_* && "$typ" != demo ]] && BYTYPE[$typ]="${BYTYPE[$typ]:-} $t"
    done
    for (( i = 0; ${#SHORT[@]} < SHORT_GPUS * PACK; i++ )); do
        added=0
        for typ in scalar_window credit_s11 pref corr cum_estop; do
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
#     a mix of slow (demo, Intervention) and fast runs; the groups alternate between the partitions in PARTITIONS.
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
echo "  ${#SHORT[@]} short IPL run(s) on ${SHORT_PARTITION} (${#SHORT_GRP[@]} GPU jobs), ${n} on ${PARTS[*]} ${NODEMO_PARTITION} (${G} GPU jobs)"

# 3. One array job per partition.
to_min() {   # D-HH:MM:SS or HH:MM:SS -> minutes ("" if unreadable)
    local s="$1" d=0 h m x
    [[ "$s" == *-* ]] && { d="${s%%-*}"; s="${s#*-}"; }
    IFS=: read -r h m x <<< "$s"
    if [[ "$d" =~ ^[0-9]+$ && "$h" =~ ^[0-9]+$ && "$m" =~ ^[0-9]+$ ]]; then echo $(( 10#$d * 1440 + 10#$h * 60 + 10#$m )); fi
}
FAILED=()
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
        dbrown-gpu-np)     qos=dbrown-gpu-np;        acct=dbrown-gpu-np; env=cpl_gpu; tag=np; cluster=notchpeak ;;
        soc-gpu-np)        qos=soc-gpu-np;           acct=soc-gpu-np; env=cpl_gpu;    tag=socnp; cluster=notchpeak ;;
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
    cmd=(sbatch ${cluster:+--clusters="$cluster"} --job-name="ipl5_${tag}" --array="1-${#groups[@]}" --time="$t"
         --partition="$part" --qos="$qos" --account="$acct" --gres=gpu:1 --cpus-per-task="$CPUS" --mem="$MEM"
         --comment="$(IFS=,; echo "${groups[*]}")"
         --output="${PWD}/${HERE}/logs/%x_%A_g%a.out" --error="${PWD}/${HERE}/logs/%x_%A_g%a.err"
         "${HERE}/job.sbatch")
    if [[ -n "${DRY_RUN:-}" ]]; then
        echo "   DRY_RUN: ${cmd[*]}"
    else
        TASK_GROUPS="${groups[*]}" RUNS_ROOT="$RUNS_ROOT" CONDA_ENV_NAME="$env" DEVICE=cuda \
            WANDB_MODE="${WANDB_MODE:-offline}" WANDB_PROJECT="${WANDB_PROJECT:-mw-single-500k}" "${cmd[@]}" \
            || { echo "   SUBMISSION FAILED on ${part}; continuing with the other partitions."; FAILED+=("$part"); }
    fi
}
[[ -n "${DRY_RUN:-}" ]] || mkdir -p "${HERE}/logs" "$RUNS_ROOT"
# Groups with a Demonstration run go to PARTITIONS in turn; the others to NODEMO_PARTITION (if set).
DEMO_GRP=(); OTHER_GRP=()
for (( g = 0; g < G; g++ )); do
    has_demo=0
    IFS=, read -r -a members <<< "${GRP[$g]}"
    for l in "${members[@]}"; do [[ "$(run_path "$l")" == */demo/* ]] && has_demo=1; done
    if (( has_demo )) || [[ -z "$NODEMO_PARTITION" ]]; then DEMO_GRP+=("${GRP[$g]}"); else OTHER_GRP+=("${GRP[$g]}"); fi
done
for (( pi = 0; pi < ${#PARTS[@]}; pi++ )); do
    groups=()
    for (( g = pi; g < ${#DEMO_GRP[@]}; g += ${#PARTS[@]} )); do groups+=("${DEMO_GRP[$g]}"); done
    submit_part "${PARTS[$pi]}" "${groups[@]}"
done
if (( ${#OTHER_GRP[@]} )); then submit_part "$NODEMO_PARTITION" "${OTHER_GRP[@]}"; fi
submit_part "$SHORT_PARTITION" "${SHORT_GRP[@]}"
echo "Logs: ${HERE}/logs/   Runs: ${RUNS_ROOT}/runs/single_500k/   Progress: bash ${HERE}/submit.sh status"
(( ${#FAILED[@]} == 0 )) || { echo "FAILED partitions: ${FAILED[*]} -- fix and rerun; queued runs are skipped."; exit 1; }
