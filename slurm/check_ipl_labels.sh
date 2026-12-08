#!/bin/bash
# Pre-flight for the IPL runs: is every label file the IPL manifests point at present here?
# Reads only the manifest configs and tests the paths; submits nothing.
#
# Usage (repo root on CHPC, after `git pull`):  bash slurm/check_ipl_labels.sh [manifest ...]
#   (default: mixed_sweep_ipl mixed_endpoints_ipl ipl_estop)
# Exit status 0 only if nothing is missing.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
(( $# )) || set -- mixed_sweep_ipl mixed_endpoints_ipl ipl_estop

missing=0
for m in "$@"; do
    total=0
    bad=0
    while IFS= read -r f; do
        total=$((total + 1))
        if [[ ! -f "$f" ]]; then
            echo "  MISSING $f"
            bad=$((bad + 1))
        fi
    done < <(grep -h "  path: " slurm/manifests/"$m"/configs/*.yaml | awk '{print $2}' | sort -u)
    [[ $total -gt 0 ]] || { echo "ERROR: no label paths found in slurm/manifests/$m"; exit 1; }
    echo "$m: $((total - bad))/$total label files present"
    missing=$((missing + bad))
done

if [[ $missing -gt 0 ]]; then
    exit 1
fi
echo "All label files present."
