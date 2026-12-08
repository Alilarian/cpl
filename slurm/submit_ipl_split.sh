#!/bin/bash
# Divides the IPL runs across several CHPC partitions. Every task goes to exactly one partition.
#
#   mixed feedback                      288 runs   slurm/submit_mixed_sweep.sh ipl
#   single feedback, five types          60 runs   slurm/submit_mixed_endpoints.sh ipl
#   single feedback, cum_estop           12 runs   slurm/submit_ipl_estop.sh
#
# Usage (repo root on CHPC, after `git pull`):
#   bash slurm/submit_ipl_split.sh smoke     4 short test runs on every partition -- do this first
#   bash slurm/submit_ipl_split.sh pilot     the 60 five-type single-feedback runs + sweep tasks 1-12
#   bash slurm/submit_ipl_split.sh rest      sweep tasks 13-288 + the 12 cum_estop runs
#   bash slurm/submit_ipl_split.sh all       pilot + rest at once (360 runs)
#   DRY_RUN=1 bash slurm/submit_ipl_split.sh all      print the split, submit nothing
#
# SHARES="partition:weight ..." sets how much each partition gets; leave a partition out to skip it.
# Default: the three granite partitions 2 each, kingspeak's older P100s 1.
# Task ranges are rounded to multiples of PACK (runs per GPU, default 4). QOS, account, cluster and conda env
# follow from the partition (slurm/pack_gpu_submit.sh). IPL_TIME, IPL_PACK, IPL_TAG, ... pass through.
#
# IPL run folders go to $IPL_RUNS_ROOT/runs/... (default /scratch/general/vast/u1472210/cpl_runs, see
# slurm/pack_gpu_submit.sh), not the repo; scripts/fetch_aric_piql_results.sh pulls them from there.
#
# Rerun (to resume runs cut by their walltime) only after the earlier IPL jobs have all ended: finished runs are
# skipped, but a task that is still queued or running would be started a second time into the same folder.

set -euo pipefail
STAGE="${1:-}"
[[ "$STAGE" =~ ^(smoke|pilot|rest|all)$ ]] || { echo "Usage: bash slurm/submit_ipl_split.sh smoke|pilot|rest|all"; exit 1; }
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SHARES="${SHARES:-soc-gpu-class-grn:2 granite-gpu:2 rai-gpu-grn:2 soc-gpu-kp:1}"
PACK="${IPL_PACK:-${PACK:-4}}"
export PACK

PARTS=()
WEIGHTS=()
TOTAL=0
for share in $SHARES; do
    [[ "$share" =~ ^([^:]+):([0-9]+)$ ]] || { echo "ERROR: SHARES entry '$share' is not partition:weight"; exit 1; }
    PARTS+=("${BASH_REMATCH[1]}")
    WEIGHTS+=("${BASH_REMATCH[2]}")
    TOTAL=$((TOTAL + BASH_REMATCH[2]))
done
(( TOTAL > 0 )) || { echo "ERROR: SHARES gives no partition any weight"; exit 1; }

FAILED=()
# on PARTITION [VAR=value ...] command: submit with that partition's own QOS / account / env defaults.
on() {
    local partition="$1"
    shift
    if [[ -n "${DRY_RUN:-}" ]]; then
        echo "PARTITION=$partition $*"
    else
        # A failed submission is recorded and the others still go in, so only the failed ones need resubmitting.
        env -u CONDA_ENV_NAME -u QOS -u ACCOUNT -u CLUSTER PARTITION="$partition" "$@" \
            || FAILED+=("PARTITION=$partition $*")
    fi
}

# spread FIRST LAST command: cut tasks FIRST..LAST into one contiguous range per partition, by weight.
spread() {
    local first="$1" last="$2"
    shift 2
    local n=$((last - first + 1)) given=0 cum=0 i end
    for i in "${!PARTS[@]}"; do
        cum=$((cum + WEIGHTS[i]))
        end=$(( (n * cum + TOTAL * PACK / 2) / (TOTAL * PACK) * PACK ))   # boundary, rounded to a multiple of PACK
        if (( i == ${#PARTS[@]} - 1 || end > n )); then
            end=$n
        fi
        if (( end > given )); then
            on "${PARTS[i]}" ARRAY="$((first + given))-$((first + end - 1))" "$@"
            given=$end
        fi
    done
}

report_failures() {
    if (( ${#FAILED[@]} )); then
        echo
        echo "THESE SUBMISSIONS FAILED (the others went in -- rerun only these):"
        printf '  %s\n' "${FAILED[@]}"
        exit 1
    fi
}

if [[ "$STAGE" == smoke ]]; then
    for p in "${PARTS[@]}"; do
        on "$p" bash slurm/smoke_mixed_sweep.sh ipl
    done
    report_failures
    exit 0
fi

# Do not queue anything if the sweep / single-feedback labels are not all there.
if [[ -z "${DRY_RUN:-}" ]]; then
    bash slurm/check_ipl_labels.sh mixed_sweep_ipl mixed_endpoints_ipl \
        || { echo "ERROR: label files are missing -- nothing was submitted"; exit 1; }
fi

if [[ "$STAGE" != rest ]]; then
    spread 1 60 bash slurm/submit_mixed_endpoints.sh ipl
fi
case "$STAGE" in
    pilot) spread 1 12 bash slurm/submit_mixed_sweep.sh ipl ;;
    rest)  spread 13 288 bash slurm/submit_mixed_sweep.sh ipl ;;
    all)   spread 1 288 bash slurm/submit_mixed_sweep.sh ipl ;;
esac
if [[ "$STAGE" != pilot ]]; then
    if [[ -n "${DRY_RUN:-}" ]] || bash slurm/check_ipl_labels.sh ipl_estop; then
        spread 1 12 bash slurm/submit_ipl_estop.sh
    else
        echo
        echo "SKIPPED the 12 cum_estop runs: their labels are not on this machine. Upload them"
        echo "(scripts/upload_cum_estop_oracle_to_chpc.sh), then run: bash slurm/submit_ipl_estop.sh"
    fi
fi
report_failures
