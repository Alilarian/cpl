#!/bin/bash
# READ-ONLY: GPUs, limits and current load of the CHPC GPU partitions this project can use, across granite,
# notchpeak and kingspeak. "sbatch --test-only" only asks the scheduler whether a job would be accepted and when it
# could start; nothing is submitted.   Run on the LOCAL machine (reuses an open connection, else password + Duo):
#   bash scripts/chpc_gpu_partitions.sh
set -uo pipefail
CHPC_HOST="${CHPC_HOST:-chpc-notch}"
CP="$HOME/.ssh/cm-aric-resume-%r@%h:%p"
if ! ssh -o ControlPath="$CP" -O check "$CHPC_HOST" 2>/dev/null; then
    echo "Opening one SSH connection to ${CHPC_HOST} (password + Duo) ..."
    ssh -o ControlMaster=yes -o ControlPath="$CP" -o ControlPersist=30m -fN "$CHPC_HOST" || exit 1
fi
ssh -o ControlPath="$CP" "$CHPC_HOST" 'bash -ls' <<'REMOTE' 2>&1
main() {
    echo "== my accounts / QOS"
    sacctmgr -nP show assoc user="$USER" format=Cluster,Account,Partition,QOS | sort
    echo "== QOS limits (Name|MaxWall|MaxTRESPU|MaxJobsPU|MaxSubmitPU|GrpTRES|Preempt)"
    sacctmgr -nP show qos dbrown-gpu-np,rai-gpu-grn,soc-gpu-students-grn,soc-gpu-kp,soc-gpu-np,granite-gpu \
        format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU,GrpTRES,Preempt
    while read -r cl part qos acct; do
        echo "== ${part}  (${cl}, qos ${qos}, account ${acct})"
        sinfo -M "$cl" -p "$part" -N -h -O "NodeList:14,StateCompact:9,Gres:70,GresUsed:90,CPUsState:18,Memory:9" \
            | grep -v '^CLUSTER' | sed -E 's/ +/ /g'
        echo "   jobs there now: $(squeue -M "$cl" -p "$part" -h -t R | grep -vc '^CLUSTER') running," \
             "$(squeue -M "$cl" -p "$part" -h -r -t PD | grep -vc '^CLUSTER') pending (all users)"
        sbatch --clusters="$cl" --test-only --partition="$part" --qos="$qos" --account="$acct" \
            --gres=gpu:1 --cpus-per-task=10 --mem=64G --time=24:00:00 --wrap=true 2>&1 | sed 's/^/   test (1 GPU, 10 CPU, 64G, 24h): /'
    done <<'LIST'
granite rai-gpu-grn rai-gpu-grn rai
granite soc-gpu-class-grn soc-gpu-students-grn dbrown
granite granite-gpu granite-gpu dbrown
notchpeak dbrown-gpu-np dbrown-gpu-np dbrown-gpu-np
notchpeak soc-gpu-np soc-gpu-np soc-gpu-np
kingspeak soc-gpu-kp soc-gpu-kp soc-gpu-kp
LIST
    echo "== my jobs now (count, name, partition, state)"
    squeue -M granite,notchpeak,kingspeak -u "$USER" -h -r -o "%j %P %T" | grep -v '^CLUSTER' | sort | uniq -c
    local R=/scratch/general/vast/u1472210/single_500k/runs/single_500k
    echo "== single_500k Rating-only runs"
    for a in cpl piql; do
        echo "   $a: $(find "$R" -path "*/scalar_window/${a}_*" -name training_complete 2>/dev/null | wc -l) complete," \
             "$(find "$R" -path "*/scalar_window/${a}_*" -name log.csv 2>/dev/null | wc -l) started (of 12)"
    done
}
main </dev/null
REMOTE
