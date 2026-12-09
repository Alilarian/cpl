"""
Manifest for the LOCAL matched single-feedback-type runs (ARIC = CPL vs PIQL): learning-rate tuning and final runs.

Why: the paper's single-type figure took Demonstration / Correction / Comparison from runs that were not matched
between CPL and PIQL (CPL: all 100k pref/corr labels, a 20k-step BC warm-up and then an LR warm-up; PIQL: 10k labels,
many runs stopped before 250k). Rating / Highlight PIQL ran a 500k cosine schedule cut at 250k. Intervention
(runs/mw_cum_estop_oracle_*) is already matched and is not rerun. Every run here follows one protocol:
  * MixedCPL / MixedPIQL with one component (weight 1.0), the classes of the mixing sweep
    (scripts/generate_mixed_sweep_manifest.py --endpoints), label files from datasets/mw_de_labels/<env>/
  * 10k labels drawn at random with subsample_seed 0 for EVERY type (sorted(RandomState(0).permutation(N)[:10000])),
    so all seeds, learning rates and both algorithms see the same rows. Rating also uses the random draw here
    (the CHPC sweep took the first 10k rows of scalar_window_labels.npz instead).
  * 250k steps; PIQL cosine schedule T_max 250k (actor only)
  * no warm-up: CPL bc_steps 0. The `schedule: linear_warmup` entry in mixed_cpl.yaml is inert when bc_steps = 0
    (CPL only starts its LR schedule at step bc_steps - 1, research/algs/mixed_cpl.py), so the lr is constant.
    PIQL has no warm-up (policy/IQL train from step 0; reward_steps only stops the reward net after 50k steps).
  * --lr-cpl / --lr-piql set optim_kwargs.lr (PIQL: shared by actor, critic, value and reward optimizers) and
    tag the run folder <alg>_lr<lr>_s<seed>; without them the base configs' lr is used (CPL 1e-4, PIQL 3e-4).

Learning-rate tuning (tuning seed 100, kept apart from the reported seeds 0-2; 100k steps = the first 100k of a final
run, the PIQL cosine still spans 250k):
    python scripts/generate_local_single_manifest.py --out configs/local_lr_tune --run-root runs/local_lr_tune \
        --seeds 100 --envs door-open drawer-open --lr-cpl 3e-5 1e-4 1e-3 --lr-piql 3e-5 1e-4 1e-3 --steps 100000
The same tuning on CHPC (everything in slurm/lr_tune/, see slurm/lr_tune/submit.sh; labels.sha256 lets submit.sh check
that CHPC's label files are byte-identical to the local copies used for the final runs):
    python scripts/generate_local_single_manifest.py --out slurm/lr_tune --run-root runs/lr_tune \
        --seeds 100 --envs door-open drawer-open --lr-cpl 3e-5 1e-4 1e-3 --lr-piql 3e-5 1e-4 1e-3 --steps 100000 \
        --labels-dir /scratch/general/vast/u1472210/mw_de_labels \
        --scalar-window-dir /scratch/general/vast/u1472210/scalar_window_labels --write-sha256
Final runs with the chosen rates:
    python scripts/generate_local_single_manifest.py --lr-cpl <best> --lr-piql <best>

IPL (MixedIPL, research/algs/ipl_iql.py): --algs ipl --lr-ipl ...; the same component classes and the same random 10k,
one lr shared by the actor, critic and value optimizers, actor cosine like PIQL. IPL also takes the Intervention type
(--types ... cum_estop): cum_estop_mix10000.npz from --cum-estop-dir (the 5k/5k mix all ARIC/PIQL Intervention runs
used; it has exactly 10k rows, so the random 10k draw keeps every row in file order), CorrBuffer, segment discount
0.99 (component_discounts, as DiscountedCorrCPL / DemoPIQL). IPL uses the T-1 in-window transitions, so the last
action of each Intervention segment is not scored (no next_obs_last successor file exists).
IPL tuning on CHPC (slurm/lr_tune_ipl/; runs under the same runs/lr_tune/ tree as the ARIC/PIQL tuning):
    python scripts/generate_local_single_manifest.py --out slurm/lr_tune_ipl --run-root runs/lr_tune --algs ipl \
        --types demo cum_estop corr pref credit_s11 scalar_window --seeds 100 --envs door-open drawer-open \
        --lr-ipl 3e-5 1e-4 3e-4 1e-3 --steps 100000 --labels-dir /scratch/general/vast/u1472210/mw_de_labels \
        --scalar-window-dir /scratch/general/vast/u1472210/scalar_window_labels \
        --cum-estop-dir /scratch/general/vast/u1472210/cum_estop_labels_oracle --write-sha256
Run:    bash scripts/run_local_manifest.sh <out>/manifest.tsv 8        (STAGE_STEPS=100000 for a first stage)
Check:  python scripts/check_local_single_runs.py configs|runs --manifest <out>/manifest.tsv
"""
import argparse
import copy
import hashlib
import os
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import generate_mixed_sweep_manifest as sweep  # noqa: E402  (build_endpoint(), ENVS)

LABELS_DIR = os.path.join(REPO, "datasets/mw_de_labels")              # scalar_window_labels.npz is here too
CUM_ESTOP_DIR = os.path.join(REPO, "datasets/cum_estop_labels_oracle")  # local copies of the Intervention mixes
CUM_ESTOP_FILE, CUM_ESTOP_DISCOUNT = "cum_estop_mix10000.npz", 0.99
TYPES = ["demo", "corr", "pref", "scalar_window", "credit_s11"]
ALL_TYPES = TYPES + ["cum_estop"]                                        # cum_estop (Intervention): IPL only
BUDGET, SUBSAMPLE_SEED = 10000, 0
# Queue order: slowest first (PIQL ~1.7x slower than CPL) so long runs do not form the tail. IPL: demo has ~4.5x the
# transitions per batch of corr / pref / cum_estop (54k vs 12k), credit_s11 9k, scalar_window 2.6k.
IPL_ORDER = ["demo", "cum_estop", "corr", "pref", "credit_s11", "scalar_window"]
ORDER = [("piql", t) for t in TYPES] + [("cpl", t) for t in TYPES] + [("ipl", t) for t in IPL_ORDER]


def lr_tag(lr):
    return f"{lr:.0e}"                                                     # 3e-05, 1e-04, 1e-03


FINAL_STEPS = 250000


def build_cum_estop(alg, env, seed, cum_estop_dir):
    """Intervention through the mixed class: one CorrBuffer component, segment discount 0.99 (IPL only)."""
    assert alg == "ipl", "cum_estop runs use DiscountedCorrCPL / DemoPIQL for ARIC / PIQL (slurm/submit_cum_estop_oracle.sh)"
    kw = sweep.alg_kwargs(alg, {"cum_estop": 1.0})
    kw["component_discounts"] = {"cum_estop": CUM_ESTOP_DISCOUNT}
    return {"import": sweep.BASE_CONFIG[alg], "eval_env": env, "seed": seed, "alg_kwargs": kw,
            "dataset_kwargs": {"batch_size": sweep.BATCH_SIZE, "components": [
                {"name": "cum_estop", "dataset_class": "CorrBuffer", "weight": 1.0,
                 "dataset_kwargs": {"path": f"{cum_estop_dir}/{env}/{CUM_ESTOP_FILE}", "capacity": None}}]}}


def build(alg, typ, env, seed, lr, labels_dir=LABELS_DIR, sw_dir=LABELS_DIR, steps=FINAL_STEPS, cum_estop_dir=CUM_ESTOP_DIR):
    if typ == "cum_estop":
        cfg = build_cum_estop(alg, env, seed, cum_estop_dir)
    else:
        cfg = copy.deepcopy(sweep.build_endpoint(alg, typ, env, seed, labels_dir, sw_dir))
    for c in cfg["dataset_kwargs"]["components"]:                         # random 10k for every type, Rating included
        c["dataset_kwargs"].update(capacity=None, subsample_n=BUDGET, subsample_seed=SUBSAMPLE_SEED)
    if lr is not None:
        cfg["optim_kwargs"] = {"lr": lr}                                   # replaces the base's optim_kwargs (only lr there)
    if steps != FINAL_STEPS:
        # Shorter runs stop early but keep the 250k runs' schedule (PIQL cosine T_max stays 250k), so a run is exactly
        # the first `steps` steps of a 250k run and can be resumed to 250k later. Longer runs (e.g. 500k) get the PIQL /
        # IPL actor cosine over the whole run (T_max = steps): with T_max 250k the lr would reach 0 at 250k and rise again.
        # trainer_kwargs / schedule_kwargs are restated in full: the import merge is shallow, and a partial dict
        # would drop train_dataloader_kwargs (batch_size: null).
        with open(os.path.join(REPO, sweep.BASE_CONFIG[alg])) as f:
            base = yaml.safe_load(f)
        assert base["trainer_kwargs"]["total_steps"] == FINAL_STEPS, base["trainer_kwargs"]
        cfg["trainer_kwargs"] = dict(base["trainer_kwargs"], total_steps=steps)
        if alg in ("piql", "ipl") and steps > FINAL_STEPS:
            sk = copy.deepcopy(base["schedule_kwargs"])
            assert sk["actor"]["T_max"] == FINAL_STEPS, sk
            sk["actor"]["T_max"] = steps
            cfg["schedule_kwargs"] = sk
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="configs/local_single_250k")
    ap.add_argument("--run-root", default="runs/local_single_250k")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--envs", nargs="+", default=None, help="e.g. door-open drawer-open (default: all 4)")
    ap.add_argument("--algs", nargs="+", default=["cpl", "piql"], choices=["cpl", "piql", "ipl"])
    ap.add_argument("--types", nargs="+", default=TYPES, choices=ALL_TYPES, help="cum_estop (Intervention): IPL only")
    ap.add_argument("--lr-cpl", type=float, nargs="+", default=[None])
    ap.add_argument("--lr-piql", type=float, nargs="+", default=[None])
    ap.add_argument("--lr-ipl", type=float, nargs="+", default=[None])
    ap.add_argument("--steps", type=int, default=FINAL_STEPS,
                    help="training steps; below 250k the runs stop early on the 250k schedule (e.g. 100000 for tuning); "
                         "above 250k the PIQL cosine spans the whole run (e.g. 500000)")
    ap.add_argument("--labels-dir", default=LABELS_DIR, help="label folder as the training machine sees it")
    ap.add_argument("--scalar-window-dir", default=None, help="scalar_window_labels.npz folder (default: --labels-dir)")
    ap.add_argument("--cum-estop-dir", default=CUM_ESTOP_DIR, help="<env>/cum_estop_mix10000.npz folder as the training machine sees it")
    ap.add_argument("--write-sha256", action="store_true",
                    help="write <out>/labels.sha256: sha256 of the LOCAL copies, listed under the --labels-dir paths")
    a = ap.parse_args()
    sw_dir = a.scalar_window_dir or a.labels_dir
    envs = sweep.ENVS if a.envs is None else [f"mw_{e.removeprefix('mw_').removesuffix('-v2')}-v2" for e in a.envs]
    assert all(e in sweep.ENVS for e in envs), envs
    lrs = {"cpl": a.lr_cpl, "piql": a.lr_piql, "ipl": a.lr_ipl}
    if "cum_estop" in a.types and set(a.algs) - {"ipl"}:
        ap.error("--types cum_estop is for --algs ipl only (ARIC / PIQL Intervention: slurm/submit_cum_estop_oracle.sh)")
    os.makedirs(os.path.join(REPO, a.out, "configs"), exist_ok=True)
    rows, i, label_files = [], 0, set()
    for alg, typ in ORDER:
        if alg not in a.algs or typ not in a.types:
            continue
        for lr in lrs[alg]:
            for env in envs:
                for seed in a.seeds:
                    i += 1
                    rel = os.path.join(a.out, "configs", f"{i:04d}.yaml")
                    cfg = build(alg, typ, env, seed, lr, a.labels_dir, sw_dir, a.steps, a.cum_estop_dir)
                    with open(os.path.join(REPO, rel), "w") as f:
                        yaml.dump(cfg, f, sort_keys=False)
                    leaf = f"{alg}_s{seed}" if lr is None else f"{alg}_lr{lr_tag(lr)}_s{seed}"
                    rows.append(f"{rel}\t{a.run_root}/{env}/{typ}/{leaf}")
                    for c in cfg["dataset_kwargs"]["components"]:
                        label_files.add((c["dataset_kwargs"]["path"], env, typ))
    with open(os.path.join(REPO, a.out, "manifest.tsv"), "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"{i} runs -> {os.path.join(a.out, 'manifest.tsv')}")
    if a.write_sha256:
        lines = []
        for path, env, typ in sorted(label_files):
            mirror = CUM_ESTOP_DIR if typ == "cum_estop" else LABELS_DIR
            local = os.path.join(mirror, env, os.path.basename(path))        # the local mirror of that file
            h = hashlib.sha256()
            with open(local, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 24), b""):
                    h.update(chunk)
            lines.append(f"{h.hexdigest()}  {path}")
        with open(os.path.join(REPO, a.out, "labels.sha256"), "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"{len(lines)} label checksums -> {os.path.join(a.out, 'labels.sha256')}")


if __name__ == "__main__":
    main()
