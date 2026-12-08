"""
Manifest for the single-feedback IPL (MixedIPL, research/algs/ipl_iql.py) runs on the E-stop data, which
the mixing-sweep generator (scripts/generate_mixed_sweep_manifest.py) does not cover:

  tasks 1-12  cum_estop : Cumulative E-stop, oracle correction (the paper's "Intervention"),
                          cum_estop_mix10000.npz (a 5k/5k stop-correction / no-stop mix, K=2, T=64),
                          4 envs x 3 seeds -> runs/mw_cum_estop_oracle_ipl/<env>/cum_estop_s<seed>

The run paths mirror the ARIC / PIQL runs (runs/mw_cum_estop_oracle_{cpl,piql}), so the existing reader
(scripts/plot_aric_vs_piql_six.py) picks them up with alg "ipl". Same mixed class, 250k-step config and batch
(96 rows) as the sweep, one component of weight 1.0. The segment discount matches the ARIC / PIQL siblings:
scored from the original time origin with gamma = 0.99 (DiscountedCorrCPL, configs/mw_state_dense/cum_estop_*.yaml);
the RL bootstrap discount (0.99) is a separate knob.

Transitions: the T - 1 in-window transitions per candidate. The oracle scored the full T steps (the boundary
state s_T is rebuilt by replay, scripts/cum_estop_common.py::reconstruct_final_obs), so the last action's
transition is not used here -- list cum_estop in alg_kwargs.final_transition_components once a
`next_obs_last` successor file exists.

    python scripts/generate_ipl_estop_manifest.py
    [--cum-estop-dir D] [--out ROOT]    (override for local smoke tests)
    python scripts/generate_ipl_estop_manifest.py --reg-coef 10
        a different implied-reward regulariser next to the default runs: manifest ipl_reg10_estop, run root
        runs/mw_cum_estop_oracle_ipl_reg10 (submit with IPL_TAG=ipl_reg10)
"""
import argparse
import copy
import os

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENVS = ["mw_button-press-v2", "mw_door-open-v2", "mw_drawer-open-v2", "mw_plate-slide-v2"]
SEEDS = [0, 1, 2]
BATCH_SIZE = 96
SEGMENT_DISCOUNT = 0.99

CUM_ESTOP_DIR = "/scratch/general/vast/u1472210/cum_estop_labels_oracle"

BASE_CONFIG = "configs/mw_state_dense/mixed_ipl.yaml"
IPL_KW = {"tau": 0.005, "target_freq": 1, "expectile": 0.75, "beta": 0.3333, "clip_score": 100.0,
          "reward_reg_coef": 3.0, "rl_discount": 0.99, "target_clipping": False,
          "final_transition_components": []}


def build(labels_dir, env, seed, reg_coef=None):
    kw = copy.deepcopy(IPL_KW)
    if reg_coef is not None:
        kw["reward_reg_coef"] = reg_coef
    kw["component_weights"] = {"cum_estop": 1.0}
    kw["component_discounts"] = {"cum_estop": SEGMENT_DISCOUNT}
    return {"import": BASE_CONFIG, "eval_env": env, "seed": seed, "alg_kwargs": kw,
            "dataset_kwargs": {"batch_size": BATCH_SIZE, "components": [
                {"name": "cum_estop", "dataset_class": "CorrBuffer", "weight": 1.0,
                 "dataset_kwargs": {"path": f"{labels_dir}/{env}/cum_estop_mix10000.npz", "capacity": None}}]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cum-estop-dir", default=CUM_ESTOP_DIR)
    ap.add_argument("--out", default=None, help="manifest root (default slurm/manifests)")
    ap.add_argument("--reg-coef", type=float, default=None,
                    help="alg_kwargs.reward_reg_coef; the manifest and run root are tagged ipl_reg<value>")
    a = ap.parse_args()
    root = a.out or os.path.join(REPO_ROOT, "slurm", "manifests")
    tag = "ipl" if a.reg_coef is None else f"ipl_reg{a.reg_coef:g}"
    name = f"{tag}_estop"
    os.makedirs(os.path.join(root, name, "configs"), exist_ok=True)
    rows, i = [], 0
    for env in ENVS:
        for seed in SEEDS:
            i += 1
            cfg = build(a.cum_estop_dir, env, seed, a.reg_coef)
            rel = f"slurm/manifests/{name}/configs/{i:04d}.yaml"
            with open(os.path.join(root, name, "configs", f"{i:04d}.yaml"), "w") as f:
                yaml.dump(cfg, f, sort_keys=False)
            rows.append(f"{rel}\truns/mw_cum_estop_oracle_{tag}/{env}/cum_estop_s{seed}")
    with open(os.path.join(root, name, "manifest.tsv"), "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"{name}: {i} runs -> {os.path.join(root, name)}")


if __name__ == "__main__":
    main()
