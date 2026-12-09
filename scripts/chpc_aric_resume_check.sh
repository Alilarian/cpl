#!/bin/bash
# READ-ONLY check that CHPC still has everything needed to resume the 288 ARIC mixing-sweep runs (250k -> 500k).
# Run on the LOCAL machine. Nothing on CHPC is written, moved, deleted or submitted.
#   bash scripts/chpc_aric_resume_check.sh
# One password + Duo prompt; the SSH connection then stays open for 30 minutes so a rerun needs no new login
# (close it earlier with: ssh -o ControlPath="$HOME/.ssh/cm-aric-resume-%r@%h:%p" -O exit chpc-notch).
# The report is printed and saved to results/chpc_aric_resume_check.txt. Env: CHPC_HOST (chpc-notch).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
CHPC_HOST="${CHPC_HOST:-chpc-notch}"
OUT=results/chpc_aric_resume_check.txt
CP="$HOME/.ssh/cm-aric-resume-%r@%h:%p"
mkdir -p results
if ! ssh -o ControlPath="$CP" -O check "$CHPC_HOST" 2>/dev/null; then
    echo "Opening one SSH connection to ${CHPC_HOST} (password + Duo) ..."
    ssh -o ControlMaster=yes -o ControlPath="$CP" -o ControlPersist=30m -fN "$CHPC_HOST" || exit 1
fi
echo "Checking on CHPC (about a minute) ..."

ssh -o ControlPath="$CP" "$CHPC_HOST" 'bash -ls' <<'REMOTE' 2>&1 | tee "$OUT"
main() {
    local REPO=/uufs/chpc.utah.edu/common/home/u1472210/cpl
    local SCRATCH=/scratch/general/vast/u1472210
    local MAN=slurm/manifests/mixed_sweep_cpl/manifest.tsv
    local SWEEP_COMMIT=cf7ff18
    export PYTHONDONTWRITEBYTECODE=1
    cd "$REPO" || { echo "FAIL  no repo at $REPO"; return 1; }
    if module load miniconda3 2>/dev/null; then
        source "$(conda info --base)/etc/profile.d/conda.sh"
    else
        source /uufs/chpc.utah.edu/sys/installdir/r8/miniconda3/25.9.1/miniconda3/bin/activate
    fi

    echo "== 1. ARIC run folders and checkpoints"
    conda activate cpl_gpu || { echo "FAIL  cannot activate cpl_gpu"; return 1; }
    python - "$REPO" "$MAN" <<'PY'
import collections, csv, os, sys
import torch, yaml


class Loader(yaml.SafeLoader):
    pass


Loader.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: None)

repo, man = sys.argv[1], sys.argv[2]
rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(repo, man)) if l.strip()]
count, commits, problems, size = collections.Counter(), collections.Counter(), [], 0
for task, (cfg_rel, rel) in enumerate(rows, 1):
    d, why = os.path.join(repo, rel), []
    path = lambda name: os.path.join(d, name)
    if not os.path.isdir(d):
        problems.append((task, rel, ["no run folder"]))
        continue
    count["run folder"] += 1
    if os.path.exists(path("training_complete")):
        count["training_complete"] += 1
    else:
        why.append("no training_complete")
    if os.path.exists(path("log.csv")):
        steps = [int(float(r["step"])) for r in csv.DictReader(open(path("log.csv"))) if r.get("step")]
        if steps and max(steps) == 250000:
            count["log.csv ends at 250000"] += 1
        else:
            why.append(f"log ends at {max(steps) if steps else 'nothing'}")
    else:
        why.append("no log.csv")
    if os.path.exists(path("config.yaml")):
        run = yaml.load(open(path("config.yaml")), Loader=Loader)
        want = yaml.safe_load(open(os.path.join(repo, cfg_rel)))
        if all(run.get(k) == want[k] for k in ("alg_kwargs", "dataset_kwargs", "seed", "eval_env")):
            count["config.yaml matches the manifest"] += 1
        else:
            why.append("config.yaml differs from the manifest")
    else:
        why.append("no config.yaml")
    if os.path.exists(path("git_hash.txt")):
        commits[open(path("git_hash.txt")).read().strip()[:7]] += 1
    if not os.path.exists(path("final_model.pt")):
        why.append("no final_model.pt")
    else:
        count["final_model.pt"] += 1
        size += os.path.getsize(path("final_model.pt"))
        try:
            ck = torch.load(path("final_model.pt"), map_location="cpu", weights_only=False)
            step = ck["metadata"]["step"]
            full = "network" in ck and "actor" in ck.get("optim", {}) and "actor" in ck.get("schedulers", {})
            if step == 250001 and full:
                count["checkpoint loads: step 250001, network + optimizer"] += 1
            else:
                why.append(f"checkpoint step {step}, keys {sorted(ck)}")
        except Exception as e:
            why.append(f"checkpoint does not load: {type(e).__name__}: {e}")
    if why:
        problems.append((task, rel, why))
for key in ("run folder", "training_complete", "log.csv ends at 250000", "config.yaml matches the manifest",
            "final_model.pt", "checkpoint loads: step 250001, network + optimizer"):
    print(f"{'OK  ' if count[key] == len(rows) else 'FAIL'}  {count[key]:3d}/{len(rows)}  {key}")
print(f"      checkpoints total {size / 1e9:.2f} GB; run at commit(s): {dict(commits)}")
print(f"      runs with a problem: {len(problems)}")
for task, rel, why in problems[:15]:
    print(f"        task {task:3d} {rel}: {'; '.join(why)}")
if len(problems) > 15:
    print(f"        ... and {len(problems) - 15} more; task ids: {','.join(str(p[0]) for p in problems)}")
PY
    if (( $(find runs/mw_mixed_sweep -path '*/cpl_*' -name final_model.pt 2>/dev/null | wc -l) < 288 )); then
        echo "      other copies of the sweep folder on scratch:"
        find "$SCRATCH" -maxdepth 4 -type d -name mw_mixed_sweep 2>/dev/null | sed 's/^/        /'
    fi

    echo "== 2. label files (compared with the local copies by sha256)"
    if sha256sum --quiet -c slurm/single_500k/labels.sha256; then
        echo "OK    all $(grep -c . slurm/single_500k/labels.sha256) present and identical"
    else
        echo "FAIL  see the lines above"
    fi

    echo "== 3. training code since the ARIC sweep ($SWEEP_COMMIT)"
    echo "      CHPC repo at $(git rev-parse --short HEAD) on $(git branch --show-current)"
    local changed
    changed=$(git diff --stat "$SWEEP_COMMIT" -- research/algs/base.py research/algs/off_policy_algorithm.py \
        research/algs/cpl.py research/algs/mixed_cpl.py research/datasets research/networks research/utils \
        research/processors configs/mw_state_dense/mixed_cpl.yaml 2>&1)
    if [[ -z "$changed" ]]; then echo "OK    ARIC training code unchanged"; else echo "CHECK changed:"; echo "$changed"; fi

    echo "== 4. software"
    for e in cpl_gpu cpl_gpu_bw; do
        if conda env list | awk '{print $1}' | grep -qx "$e"; then echo "OK    conda env $e"; else echo "FAIL  no conda env $e"; fi
    done
    if [[ -d "$HOME/.mujoco/mujoco210/bin" ]]; then echo "OK    MuJoCo 2.1"; else echo "FAIL  no ~/.mujoco/mujoco210"; fi

    echo "== 5. space"
    echo "      scratch: $(df -h "$SCRATCH" | tail -1 | awk '{print $4" free of "$2}')"
    command -v mydiskquota >/dev/null 2>&1 && mydiskquota 2>/dev/null | head -20 | sed 's/^/      /'

    echo "== 6. your jobs in the queue"
    local q
    q=$(squeue -M granite,notchpeak,kingspeak -u "$USER" -h -o "%j %T" 2>/dev/null | grep -v '^CLUSTER' | sort | uniq -c)
    echo "${q:-      none}"

    echo "== 7. single_500k (the sweep's end points for Demo, Correction, Comparison, Highlight)"
    local R="$SCRATCH/single_500k/runs/single_500k"
    if [[ -d "$R" ]]; then
        for a in cpl piql; do
            echo "      $a: $(find "$R" -path "*/${a}_*" -name training_complete | wc -l)/60 complete, $(find "$R" -path "*/${a}_*" -name log.csv | wc -l)/60 started"
        done
    else
        echo "      no run folder at $R"
    fi
}
main </dev/null
REMOTE
echo
echo "Saved to ${OUT}"
