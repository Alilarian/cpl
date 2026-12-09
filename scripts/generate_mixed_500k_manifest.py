"""
Manifest for the mixing sweep at 500k steps (slurm/mixed_500k/).

576 runs:
  PIQL sweep          288  from step 0, lr 1e-3 (tuned, slurm/lr_tune), actor cosine over the whole 500k
  ARIC sweep          288  RESUMED from the finished 250k runs (runs/mw_mixed_sweep/...), lr 1e-4, no BC warm-up
Single-type end points are not part of it: Demonstration, Correction, Comparison and Highlight alone are the
slurm/single_500k runs (same classes, settings and rows). single_500k's Rating runs draw a random 10k, not the sweep's
first 10k rows; --rating-endpoints appends 24 Rating-only runs on the sweep's rows (as lines 577-600, so the line
numbers of the 576 runs stay the same). Data and algorithm settings are the original sweep's
(generate_mixed_sweep_manifest.build / build_endpoint); only steps, PIQL lr and PIQL T_max change.

Manifest columns: config <tab> run folder <tab> folder to resume from ("-" = start at step 0). The sweep lines are
ordered slowest first (PIQL, then by transitions per batch) so that submit.sh can deal them evenly over the GPU jobs.

    python scripts/generate_mixed_500k_manifest.py            # writes slurm/mixed_500k/{manifest.tsv,configs/}
    python scripts/generate_mixed_500k_manifest.py --out D --labels-dir L --scalar-window-dir L    # local smoke test
"""
import argparse
import copy
import os
import shutil
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import generate_mixed_sweep_manifest as sweep  # noqa: E402

STEPS, OLD_STEPS = 500000, 250000
LR = {"cpl": 1e-4, "piql": 1e-3}
SHAPE = {"scalar_window": (3, 10), "credit_s11": (5, 20), "pref": (2, 64), "demo": (9, 64), "corr": (2, 64)}  # (K, T)


def to_500k(cfg, alg):
    # trainer_kwargs / schedule_kwargs / optim_kwargs are restated in full: the import merge is shallow.
    with open(os.path.join(REPO, sweep.BASE_CONFIG[alg])) as f:
        base = yaml.safe_load(f)
    assert base["trainer_kwargs"]["total_steps"] == OLD_STEPS, base["trainer_kwargs"]
    assert set(base["optim_kwargs"]) == {"lr"}, base["optim_kwargs"]
    cfg["optim_kwargs"] = {"lr": LR[alg]}
    cfg["trainer_kwargs"] = dict(base["trainer_kwargs"], total_steps=STEPS)
    if alg == "piql":
        schedule = copy.deepcopy(base["schedule_kwargs"])
        assert schedule["actor"]["T_max"] == OLD_STEPS, schedule
        schedule["actor"]["T_max"] = STEPS
        cfg["schedule_kwargs"] = schedule
    else:
        assert base["optim_kwargs"]["lr"] == LR[alg], "resumed ARIC runs must keep their learning rate"
        assert base["alg_kwargs"]["bc_steps"] == 0 and cfg["alg_kwargs"]["bc_steps"] == 0
    return cfg


def cost(cfg):
    """Transitions per batch, to order the runs by how slow they are."""
    batch = cfg["dataset_kwargs"]["batch_size"]
    total = 0
    for c in cfg["dataset_kwargs"]["components"]:
        k, t = SHAPE[c["name"]]
        total += round(batch * c["weight"]) * k * t
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "slurm", "mixed_500k"))
    ap.add_argument("--labels-dir", default=sweep.LABELS_DIR)
    ap.add_argument("--scalar-window-dir", default=sweep.SCALAR_WINDOW_DIR)
    ap.add_argument("--rating-endpoints", action="store_true", help="append the 24 Rating-only runs")
    a = ap.parse_args()
    dirs = (a.labels_dir, a.scalar_window_dir)
    runs, extra = [], []  # (alg, cfg, run folder, resume folder)
    for alg in ("piql", "cpl"):
        for base in sweep.BASES:
            for expert in sweep.EXPERTS:
                for p in sweep.RATIOS:
                    for env in sweep.ENVS:
                        for seed in sweep.SEEDS:
                            cfg = to_500k(sweep.build(alg, base, expert, p, env, seed, *dirs), alg)
                            run = f"runs/mw_mixed_500k/{env}/{base}+{expert}_r{round(p * 100):02d}/{alg}_lr{LR[alg]:.0e}_s{seed}"
                            old = sweep.run_path("cpl", base, expert, p, env, seed) if alg == "cpl" else "-"
                            runs.append((alg, cfg, run, old))
        if a.rating_endpoints:
            for env in sweep.ENVS:
                for seed in sweep.SEEDS:
                    cfg = to_500k(sweep.build_endpoint(alg, "scalar_window", env, seed, *dirs), alg)
                    run = f"runs/mw_mixed_500k/{env}/scalar_window_only/{alg}_lr{LR[alg]:.0e}_s{seed}"
                    extra.append((alg, cfg, run, "-"))
    runs.sort(key=lambda r: (r[0] != "piql", -cost(r[1])))  # stable: keeps the build order within equal cost
    runs += extra

    configs = os.path.join(a.out, "configs")
    shutil.rmtree(configs, ignore_errors=True)
    os.makedirs(configs)
    rel_root = os.path.relpath(a.out, REPO)
    if rel_root.startswith(".."):
        rel_root = os.path.abspath(a.out)
    rows = []
    for i, (_, cfg, run, old) in enumerate(runs, 1):
        with open(os.path.join(configs, f"{i:04d}.yaml"), "w") as f:
            yaml.dump(cfg, f, sort_keys=False)
        rows.append(f"{rel_root}/configs/{i:04d}.yaml\t{run}\t{old}")
    with open(os.path.join(a.out, "manifest.tsv"), "w") as f:
        f.write("\n".join(rows) + "\n")
    n = lambda alg, resumed: sum(r[0] == alg and (r[3] != "-") == resumed for r in runs)
    print(f"{len(runs)} runs -> {os.path.join(a.out, 'manifest.tsv')}: PIQL {n('piql', False)} from step 0, "
          f"ARIC {n('cpl', True)} resumed + {n('cpl', False)} from step 0")


if __name__ == "__main__":
    main()
