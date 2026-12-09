#!/bin/bash
# The mixing sweep at 500k steps on CHPC, ARIC (= CPL) and PIQL. Everything for it lives in slurm/mixed_500k/
# (this script, job.sbatch, manifest.tsv, configs/, labels.sha256, fetch.sh); run folders, logs and W&B files go to
# RUNS_ROOT on scratch (the home directory is close to its quota).
#
#   576 runs = PIQL sweep 288 (from step 0, lr 1e-3, cosine over 500k)
#            + ARIC sweep 288 (RESUMED from runs/mw_mixed_sweep/... at 250k, lr 1e-4; those folders are only read)
#   (made by scripts/generate_mixed_500k_manifest.py; no single-type end points, see there)
#
# Usage, from the repo root on a CHPC login node:
#   DRY_RUN=1 bash slurm/mixed_500k/submit.sh   show the GPU groups and sbatch commands, and ask the scheduler
#                                               (sbatch --test-only) when each could start; submits nothing
#   bash slurm/mixed_500k/submit.sh             submit every run that has no training_complete yet
#   bash slurm/mixed_500k/submit.sh status      progress, and these runs' jobs in the queue
# Rerunning submit.sh after jobs end (e.g. a walltime kill) resubmits only the unfinished runs; they continue from
# their latest checkpoint. Don't rerun it while these jobs are still queued or running (the script refuses).
#
# One GPU job = 1 GPU running PACK runs side by side (default 5).
#   SHORT_PARTITIONS "partition:GPU jobs" take only the shortest ARIC runs (slow P100s / 12 h walltime limit):
#       soc-gpu-kp:8 soc-gpu-np:4
#   PARTITIONS "partition:weight" share everything else. The runs are ordered slowest first and dealt out in a snake
#       pattern, so every GPU gets a mix of slow PIQL and short ARIC runs; the GPU jobs are then spread over these
#       partitions in proportion to the weights:   rai-gpu-grn:2 granite-gpu:2 soc-gpu-class-grn:1 dbrown-gpu-np:1
#
#   partition          cluster    qos / account                    GPUs              env
#   rai-gpu-grn        granite    rai-gpu-grn / rai                H200 MIG slices   cpl_gpu
#   granite-gpu        granite    granite-gpu / dbrown             L40S, H100        cpl_gpu
#   soc-gpu-class-grn  granite    soc-gpu-students-grn / dbrown    Blackwell         cpl_gpu_bw
#   dbrown-gpu-np      notchpeak  dbrown-gpu-np / dbrown-gpu-np    A6000             cpl_gpu
#   soc-gpu-np         notchpeak  soc-gpu-np / soc-gpu-np          mixed, <= 12 h    cpl_gpu
#   soc-gpu-kp         kingspeak  soc-gpu-kp / soc-gpu-kp          P100              cpl_gpu
#
# Env overrides: PACK, CPUS (default 2 x PACK), MEM (64G; 48G on dbrown-gpu-np), TIME (24:00:00, lowered to each QOS's
#   MaxWall), PARTITIONS, SHORT_PARTITIONS ("" = none), RUNS_ROOT, RESUME_ROOT (the repo), WANDB_MODE (offline),
#   WANDB_PROJECT (mw-mixed-500k), SKIP_HASH=1, DRY_RUN=1.

set -euo pipefail
[[ -f setup_shell.sh && -f slurm/mixed_500k/job.sbatch ]] || { echo "ERROR: run from the repo root"; exit 1; }
HERE=slurm/mixed_500k
MANIFEST="${HERE}/manifest.tsv"
RUNS_ROOT="${RUNS_ROOT:-/scratch/general/vast/u1472210/mixed_500k}"
RESUME_ROOT="${RESUME_ROOT:-$PWD}"
PACK="${PACK:-5}"
CPUS="${CPUS:-$(( 2 * PACK ))}"
TIME="${TIME:-24:00:00}"
read -r -a PARTS <<< "${PARTITIONS-rai-gpu-grn:2 granite-gpu:2 soc-gpu-class-grn:1 dbrown-gpu-np:1}"
read -r -a SHORT_PARTS <<< "${SHORT_PARTITIONS-soc-gpu-kp:8 soc-gpu-np:4}"
CLUSTERS=granite,notchpeak,kingspeak

RUN=(); OLD=()                                 # run folder and resume folder of each manifest line (1-based)
t=0
while IFS=$'\t' read -r _ rel old; do t=$((t + 1)); RUN[t]="$rel"; OLD[t]="$old"; done < "$MANIFEST"
NLINES=$t

sq() { squeue -M "$CLUSTERS" "$@" 2>/dev/null || squeue "$@" 2>/dev/null || true; }

if [[ "${1:-submit}" == status ]]; then
    declare -A total=() done_n=() run_n=() low=()
    for (( t = 1; t <= NLINES; t++ )); do
        r="${RUNS_ROOT}/${RUN[t]}"
        leaf="${RUN[t]##*/}"
        if [[ "$leaf" == piql_* ]]; then k="PIQL"; else k="ARIC"; fi
        total[$k]=$(( ${total[$k]:-0} + 1 ))
        if [[ -f "$r/training_complete" ]]; then done_n[$k]=$(( ${done_n[$k]:-0} + 1 ))
        elif [[ -f "$r/log.csv" ]]; then
            run_n[$k]=$(( ${run_n[$k]:-0} + 1 ))
            s=$(awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="step") c=i; next} {v=$c} END{print v+0}' "$r/log.csv")
            if [[ -z "${low[$k]:-}" ]] || (( s < low[$k] )); then low[$k]=$s; fi
        fi
    done
    for k in PIQL ARIC; do
        echo "${k}: done ${done_n[$k]:-0}, started ${run_n[$k]:-0}${low[$k]:+ (furthest behind at step ${low[$k]})}, not started $(( ${total[$k]:-0} - ${done_n[$k]:-0} - ${run_n[$k]:-0} ))"
    done
    sq -u "$USER" -o "%.12i %.14j %.18P %.8T %.10M %.10l %R" | grep -E "CLUSTER|JOBID|m500k_" || true
    exit 0
fi

(( PACK >= 1 )) || { echo "ERROR: PACK must be >= 1"; exit 1; }
if [[ -z "${DRY_RUN:-}" ]] && sq -u "$USER" -h -o "%j" | grep -q '^m500k_'; then
    echo "ERROR: m500k_ jobs are still queued/running (bash ${HERE}/submit.sh status); resubmit after they end."; exit 1
fi

# 1. Label files must be the ones the 250k sweep used.
if [[ -z "${SKIP_HASH:-}" ]]; then
    echo "Checking $(grep -c . "${HERE}/labels.sha256") label files (sha256) ..."
    sha256sum --quiet -c "${HERE}/labels.sha256" || { echo "ERROR: label files differ from the local copies (see above)"; exit 1; }
    echo "  all identical"
fi

# 2. Unfinished runs; every ARIC run that still has to be started needs its 250k checkpoint.
TASKS=(); missing=0
for (( t = 1; t <= NLINES; t++ )); do
    [[ -f "${RUNS_ROOT}/${RUN[t]}/training_complete" ]] && continue
    TASKS+=("$t")
    old="${OLD[t]}"
    if [[ "$old" != "-" && ! -f "${RUNS_ROOT}/${RUN[t]}/final_model.pt" ]]; then
        [[ -f "${RESUME_ROOT}/${old}/final_model.pt" && -f "${RESUME_ROOT}/${old}/log.csv" \
           && -f "${RESUME_ROOT}/${old}/training_complete" ]] || { echo "  nothing to resume from: ${old}"; missing=$((missing + 1)); }
    fi
done
(( missing == 0 )) || { echo "ERROR: ${missing} ARIC run(s) have no finished 250k run to resume from"; exit 1; }
(( ${#TASKS[@]} > 0 )) || { echo "All ${NLINES} runs are complete."; exit 0; }

# 3a. The shortest ARIC runs (end of the manifest) go to the SHORT_PARTITIONS.
declare -A GROUPS_OF=()                        # partition -> space-separated GPU groups
SHORT=()
want=0; for spec in ${SHORT_PARTS[@]+"${SHORT_PARTS[@]}"}; do want=$(( want + ${spec#*:} * PACK )); done
for (( i = ${#TASKS[@]} - 1; i >= 0 && ${#SHORT[@]} < want; i-- )); do
    t="${TASKS[$i]}"
    [[ "${RUN[t]##*/}" == cpl_* ]] && SHORT+=("$t")
done
k=0; nshort=0
for spec in ${SHORT_PARTS[@]+"${SHORT_PARTS[@]}"}; do
    part="${spec%:*}"
    for (( j = 0; j < ${spec#*:} && k < ${#SHORT[@]}; j++, k += PACK )); do
        GROUPS_OF[$part]="${GROUPS_OF[$part]:+${GROUPS_OF[$part]} }$(IFS=,; echo "${SHORT[*]:k:PACK}")"
        nshort=$(( nshort + 1 ))
    done
done

# 3b. The rest: dealt into GPU groups in a snake pattern, then spread over PARTITIONS by weight.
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
PATTERN=()                                     # partitions interleaved, each as often as its weight
for (( w = 1; ; w++ )); do
    added=0
    for spec in "${PARTS[@]}"; do (( w <= ${spec#*:} )) && { PATTERN+=("${spec%:*}"); added=1; }; done
    (( added )) || break
done
(( ${#PATTERN[@]} )) || { echo "ERROR: PARTITIONS is empty"; exit 1; }
for (( g = 0; g < G; g++ )); do
    part="${PATTERN[$(( g % ${#PATTERN[@]} ))]}"
    GROUPS_OF[$part]="${GROUPS_OF[$part]:+${GROUPS_OF[$part]} }${GRP[$g]}"
done
echo "${#TASKS[@]} unfinished run(s) -> $(( G + nshort )) GPU job(s) of up to ${PACK} runs:"
echo "  ${#SHORT[@]} short ARIC run(s) in ${nshort} GPU jobs, the other ${n} in ${G} GPU jobs"

# 4. One array job per partition.
to_min() {
    local s="$1" d=0 h m x
    [[ "$s" == *-* ]] && { d="${s%%-*}"; s="${s#*-}"; }
    IFS=: read -r h m x <<< "$s"
    if [[ "$d" =~ ^[0-9]+$ && "$h" =~ ^[0-9]+$ && "$m" =~ ^[0-9]+$ ]]; then echo $(( 10#$d * 1440 + 10#$h * 60 + 10#$m )); fi
}
submit_part() {   # submit_part <partition> <group> ...
    local part="$1" qos acct env tag cluster=granite mem="${MEM:-64G}" t maxwall i
    shift
    local groups=("$@")
    case "$part" in
        rai-gpu-grn)       qos=rai-gpu-grn;          acct=rai;           env=cpl_gpu;    tag=rai ;;
        granite-gpu)       qos=granite-gpu;          acct=dbrown;        env=cpl_gpu;    tag=granite ;;
        soc-gpu-class-grn) qos=soc-gpu-students-grn; acct=dbrown;        env=cpl_gpu_bw; tag=soc ;;
        dbrown-gpu-np)     qos=dbrown-gpu-np;        acct=dbrown-gpu-np; env=cpl_gpu;    tag=np;    cluster=notchpeak; mem="${MEM:-48G}" ;;
        soc-gpu-np)        qos=soc-gpu-np;           acct=soc-gpu-np;    env=cpl_gpu;    tag=socnp; cluster=notchpeak ;;
        soc-gpu-kp)        qos=soc-gpu-kp;           acct=soc-gpu-kp;    env=cpl_gpu;    tag=kp;    cluster=kingspeak ;;
        *) echo "ERROR: no qos/account known for partition ${part}"; exit 1 ;;
    esac
    t="$TIME"
    maxwall=$(sacctmgr -nP show qos "$qos" format=MaxWall 2>/dev/null | head -1 || true)
    if [[ -n "$maxwall" && -n "$(to_min "$maxwall")" && -n "$(to_min "$TIME")" ]] && (( $(to_min "$maxwall") < $(to_min "$TIME") )); then
        t="$maxwall"
    fi
    echo "== ${part} (${cluster}, ${qos}/${acct}, env ${env}, time ${t}): ${#groups[@]} GPU job(s)"
    local cmd=(sbatch --clusters="$cluster" --job-name="m500k_${tag}" --array="1-${#groups[@]}" --time="$t"
         --partition="$part" --qos="$qos" --account="$acct" --gres=gpu:1 --cpus-per-task="$CPUS" --mem="$mem"
         --output="${RUNS_ROOT}/logs/%x_%A_g%a.out" --error="${RUNS_ROOT}/logs/%x_%A_g%a.err"
         "${HERE}/job.sbatch")
    if [[ -n "${DRY_RUN:-}" ]]; then
        for (( i = 0; i < ${#groups[@]}; i++ )); do echo "   g$((i + 1)): lines ${groups[$i]}"; done
        echo "   DRY_RUN: ${cmd[*]}"
        if command -v sbatch >/dev/null 2>&1; then
            "${cmd[0]}" --test-only "${cmd[@]:1}" 2>&1 | sed 's/^/   scheduler says: /' || true
        fi
    else
        TASK_GROUPS="${groups[*]}" RUNS_ROOT="$RUNS_ROOT" RESUME_ROOT="$RESUME_ROOT" CONDA_ENV_NAME="$env" \
            WANDB_MODE="${WANDB_MODE:-offline}" WANDB_PROJECT="${WANDB_PROJECT:-mw-mixed-500k}" "${cmd[@]}"
    fi
}
[[ -n "${DRY_RUN:-}" ]] || mkdir -p "${RUNS_ROOT}/logs"
for spec in ${SHORT_PARTS[@]+"${SHORT_PARTS[@]}"} "${PARTS[@]}"; do
    part="${spec%:*}"
    [[ -n "${GROUPS_OF[$part]:-}" ]] || continue
    submit_part "$part" ${GROUPS_OF[$part]}
    unset "GROUPS_OF[$part]"
done
echo "Runs and logs: ${RUNS_ROOT}/   Progress: bash ${HERE}/submit.sh status"
