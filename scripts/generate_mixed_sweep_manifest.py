"""
Manifest for the mixing-RATIO sweep: a base feedback type (Rating / Highlight /
Comparison) mixed with an expert type (Demonstration / Correction) at
{1, 5, 10, 30}% expert, 10k labels in total, ARIC (MixedCPL) and PIQL (MixedPIQL),
4 MetaWorld envs x 3 seeds, 250k steps.

  3 bases x 2 experts x 4 ratios x 4 envs x 3 seeds = 288 runs per algorithm.

Row counts: expert N = p * 10000, base N = 10000 - N (rows = labels).
Weighting (Option 1): both the batch share AND the loss weight of each component
equal its data fraction, so training is equivalent to the pooled 10k rows:
    component weight (batch share) = {base: 1-p, expert: p}
    alg_kwargs.component_weights   = {base: 1-p, expert: p}
(MixedCPL/MixedPIQL sum per-component MEAN losses, so unit weights would give the
expert ~half the gradient at every ratio.)
Sub-batch rows of 96: expert 1 / 5 / 10 / 29 at 1 / 5 / 10 / 30%.

Labels (new Rating/Highlight only; the old scalar/credit_assignment are not used):
  Rating     scalar_window_labels.npz   PMCreditAssignmentBuffer, capacity prefix
             (rows come in 2-window segments, so N is even and whole segments are kept)
  Highlight  credit_stride11_labels.npz PMCreditAssignmentBuffer, subsample_n
  Comparison pref_labels.npz            CorrBuffer, subsample_n
  Correction corr_labels.npz            CorrBuffer, subsample_n
  Demo       demo_labels_K9.npz         DemoBuffer, subsample_n
subsample_seed = 0 for every component and seed (fixed subsample, like the b10k
runs); RandomState(0).permutation prefixes make each smaller draw a subset of the
larger one.

Hyperparameters = the b10k / mixed_* ones (CPL: alpha 0.1, bias 0.75, bc 0;
PIQL: mixed_piql.yaml values). alg_kwargs is restated in full (shallow import merge).

    python scripts/generate_mixed_sweep_manifest.py [--alg cpl|piql|both]
    [--labels-dir D] [--scalar-window-dir D]   (override for local smoke tests)
"""
import argparse
import os

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENVS = ["mw_button-press-v2", "mw_door-open-v2", "mw_drawer-open-v2", "mw_plate-slide-v2"]
BASES = ["scalar_window", "credit_s11", "pref"]
EXPERTS = ["demo", "corr"]
RATIOS = [0.01, 0.05, 0.10, 0.30]
SEEDS = [0, 1, 2]
BUDGET = 10000
BATCH_SIZE = 96
SUBSAMPLE_SEED = 0

LABELS_DIR = "/scratch/general/vast/u1472210/mw_de_labels"
SCALAR_WINDOW_DIR = "/scratch/general/vast/u1472210/scalar_window_labels"

DATASET_CLASS = {"scalar_window": "PMCreditAssignmentBuffer", "credit_s11": "PMCreditAssignmentBuffer",
                 "pref": "CorrBuffer", "corr": "CorrBuffer", "demo": "DemoBuffer"}
LABEL_FILE = {"scalar_window": "scalar_window_labels.npz", "credit_s11": "credit_stride11_labels.npz",
              "pref": "pref_labels.npz", "corr": "corr_labels.npz", "demo": "demo_labels_K9.npz"}
BASE_CONFIG = {"cpl": "configs/mw_state_dense/mixed_cpl.yaml",          # 250k steps already
               "piql": "configs/mw_state_dense/mixed_piql_250k.yaml"}
CPL_KW = {"alpha": 0.1, "contrastive_bias": 0.75, "bc_steps": 0, "bc_coeff": 0.0}
PIQL_KW = {"beta": 0.3333, "expectile": 0.7, "reward_steps": 50000, "contrastive_bias": 1.0,
           "transition_discount": 0.99}


def component(name, share, n, env, labels_dir, sw_dir):
    d = sw_dir if name == "scalar_window" else labels_dir
    kw = {"path": f"{d}/{env}/{LABEL_FILE[name]}", "capacity": None, "subsample_n": n,
          "subsample_seed": SUBSAMPLE_SEED}
    if name == "scalar_window":  # prefix keeps whole 2-window segments
        assert n % 2 == 0
        kw["capacity"], kw["subsample_n"] = n, None
    return {"name": name, "dataset_class": DATASET_CLASS[name], "weight": round(share, 4),
            "dataset_kwargs": kw}


def build(alg, base, expert, p, env, seed, labels_dir, sw_dir):
    n_exp = round(p * BUDGET)
    n_base = BUDGET - n_exp
    w = {base: round(1 - p, 4), expert: round(p, 4)}
    kw = dict(CPL_KW if alg == "cpl" else PIQL_KW)
    kw["component_weights"] = dict(w)
    return {"import": BASE_CONFIG[alg], "eval_env": env, "seed": seed, "alg_kwargs": kw,
            "dataset_kwargs": {"batch_size": BATCH_SIZE, "components": [
                component(base, w[base], n_base, env, labels_dir, sw_dir),
                component(expert, w[expert], n_exp, env, labels_dir, sw_dir)]}}


def run_path(alg, base, expert, p, env, seed):
    return f"runs/mw_mixed_sweep/{env}/{base}+{expert}_r{round(p * 100):02d}/{alg}_s{seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alg", choices=["cpl", "piql", "both"], default="both")
    ap.add_argument("--labels-dir", default=LABELS_DIR)
    ap.add_argument("--scalar-window-dir", default=SCALAR_WINDOW_DIR)
    ap.add_argument("--out", default=None, help="manifest root (default slurm/manifests)")
    a = ap.parse_args()
    for alg in (["cpl", "piql"] if a.alg == "both" else [a.alg]):
        name = f"mixed_sweep_{alg}"
        root = a.out or os.path.join(REPO_ROOT, "slurm", "manifests")
        os.makedirs(os.path.join(root, name, "configs"), exist_ok=True)
        rows, i = [], 0
        for base in BASES:
            for expert in EXPERTS:
                for p in RATIOS:
                    for env in ENVS:
                        for seed in SEEDS:
                            i += 1
                            cfg = build(alg, base, expert, p, env, seed, a.labels_dir, a.scalar_window_dir)
                            rel = f"slurm/manifests/{name}/configs/{i:04d}.yaml"
                            with open(os.path.join(root, name, "configs", f"{i:04d}.yaml"), "w") as f:
                                yaml.dump(cfg, f, sort_keys=False)
                            rows.append(f"{rel}\t{run_path(alg, base, expert, p, env, seed)}")
        with open(os.path.join(root, name, "manifest.tsv"), "w") as f:
            f.write("\n".join(rows) + "\n")
        print(f"{name}: {i} runs -> {os.path.join(root, name)}")


if __name__ == "__main__":
    main()
