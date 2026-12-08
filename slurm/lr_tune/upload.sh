#!/bin/bash
# Run on the LOCAL machine (one Duo prompt). Copies slurm/lr_tune/ (without logs/) into the CHPC checkout and checks
# that CHPC's training code is the same as the local code these configs were written for: the base configs, the
# algorithm/buffer/trainer files and train.py are compared by md5. The label files are compared on CHPC by
# slurm/lr_tune/submit.sh (labels.sha256).
#   bash slurm/lr_tune/upload.sh
# Env: CHPC_HOST (chpc-notch), CHPC_REPO (/uufs/chpc.utah.edu/common/home/u1472210/cpl)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
CHPC_HOST="${CHPC_HOST:-chpc-notch}"
CHPC_REPO="${CHPC_REPO:-/uufs/chpc.utah.edu/common/home/u1472210/cpl}"
CODE=(scripts/train.py setup_shell.sh configs/mw_state_dense/mixed_cpl.yaml configs/mw_state_dense/mixed_piql_250k.yaml
      research/algs/base.py research/algs/cpl.py research/algs/mixed_cpl.py research/algs/piql.py
      research/datasets/mixed_buffer.py research/datasets/corr_buffer.py research/datasets/demo_buffer.py
      research/datasets/pm_feedback_buffer.py research/utils/trainer.py research/utils/config.py research/utils/schedules.py)

CP="$HOME/.ssh/cm-lrtune-%r@%h:%p"
echo "Opening one SSH connection to ${CHPC_HOST} (Duo prompt) ..."
ssh -o ControlMaster=yes -o ControlPath="$CP" -o ControlPersist=30m -fN "$CHPC_HOST"
trap 'ssh -o ControlPath="$CP" -O exit "$CHPC_HOST" 2>/dev/null || true' EXIT

rsync -av --exclude logs/ -e "ssh -o ControlPath=$CP" slurm/lr_tune/ "${CHPC_HOST}:${CHPC_REPO}/slurm/lr_tune/"

echo; echo "== code on CHPC vs local (md5)"
LOCAL=$(md5sum "${CODE[@]}")
REMOTE=$(ssh -o ControlPath="$CP" "$CHPC_HOST" "cd '$CHPC_REPO' && git log -1 --format='CHPC checkout: %h %ad %s' --date=short >&2; md5sum ${CODE[*]} 2>&1" || true)
diffs=0
while read -r sum file; do
    r=$(grep -F "  ${file}" <<< "$REMOTE" | awk '{print $1}')
    if [[ "$r" != "$sum" ]]; then echo "  DIFFERS or missing on CHPC: ${file}"; diffs=$((diffs + 1)); fi
done <<< "$LOCAL"
echo "  local checkout: $(git log -1 --format='%h %ad %s' --date=short)"
if (( diffs )); then
    echo "  ${diffs} file(s) differ: bring the CHPC checkout up to date (git pull) before submitting."
else
    echo "  all ${#CODE[@]} files identical"
fi
echo; echo "Next, on CHPC (repo root):  DRY_RUN=1 bash slurm/lr_tune/submit.sh   then   bash slurm/lr_tune/submit.sh"
