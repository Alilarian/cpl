"""
Integrity checks for the committed IPL manifests (slurm/manifests/{mixed_sweep_ipl,mixed_endpoints_ipl,ipl_estop}),
which the packed CHPC launchers read line by line. No label data is touched: only the YAML files.

- every manifest row names an existing config and a unique run directory, and the three IPL manifests never collide
  with each other or with the ARIC / PIQL run directories of the same experiments;
- every config trains MixedIPL on MixedFeedbackBuffer with one choice weight per component, CHPC scratch label paths,
  the type's segment discount only where the ARIC / PIQL siblings have one, and no final-transition component (no
  buffer provides next_obs_last yet);
- the IPL sweep / endpoints rows are the ARIC / PIQL rows one-to-one (same env, mixture, ratio, seed per task id),
  so `ARRAY=` ranges and the smoke tasks mean the same thing for all three algorithms.

Run with:  pytest tests/test_ipl_manifests.py -v
"""

import os

import pytest
import yaml

import research.datasets as datasets_module

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFESTS = os.path.join(ROOT, "slurm", "manifests")
SCRATCH = "/scratch/general/vast/u1472210/"


def read_manifest(name):
    with open(os.path.join(MANIFESTS, name, "manifest.tsv")) as f:
        rows = [line.rstrip("\n").split("\t") for line in f if line.strip()]
    return rows


def load(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return yaml.safe_load(f)


@pytest.mark.parametrize(
    "name,n_rows", [("mixed_sweep_ipl", 288), ("mixed_endpoints_ipl", 60), ("ipl_estop", 12)]
)
def test_every_row_is_a_valid_mixed_ipl_run(name, n_rows):
    rows = read_manifest(name)
    assert len(rows) == n_rows
    for task_id, (config_rel, run_rel) in enumerate(rows, 1):
        assert config_rel == f"slurm/manifests/{name}/configs/{task_id:04d}.yaml"
        assert os.path.exists(os.path.join(ROOT, config_rel)), config_rel
        assert run_rel.startswith("runs/") and (os.path.basename(run_rel).startswith("ipl_s") or "_ipl/" in run_rel), run_rel
        cfg = load(config_rel)
        assert cfg["import"] == "configs/mw_state_dense/mixed_ipl.yaml"
        assert os.path.exists(os.path.join(ROOT, cfg["import"]))
        comps = cfg["dataset_kwargs"]["components"]
        names = [c["name"] for c in comps]
        kw = cfg["alg_kwargs"]
        assert set(kw["component_weights"]) == set(names) and len(names) == len(set(names))
        assert set(kw["component_discounts"]) <= set(names)
        assert kw["final_transition_components"] == [], "no buffer provides next_obs_last yet"
        assert kw["reward_reg_coef"] == 3.0 and kw["rl_discount"] == 0.99 and kw["expectile"] == 0.75
        for comp in comps:
            assert hasattr(datasets_module, comp["dataset_class"]), comp["dataset_class"]
            assert comp["dataset_kwargs"]["path"].startswith(SCRATCH), comp["dataset_kwargs"]["path"]
            assert comp["weight"] > 0
        assert cfg["eval_env"] in run_rel and cfg["seed"] == int(run_rel.rsplit("_s", 1)[1])


def test_run_directories_are_unique_across_the_ipl_manifests_and_never_shared_with_aric_or_piql():
    ipl = [row[1] for name in ("mixed_sweep_ipl", "mixed_endpoints_ipl", "ipl_estop") for row in read_manifest(name)]
    assert len(ipl) == len(set(ipl)) == 288 + 60 + 12
    other = {row[1] for name in ("mixed_sweep_cpl", "mixed_sweep_piql", "mixed_endpoints_cpl", "mixed_endpoints_piql")
             for row in read_manifest(name)}
    assert not (set(ipl) & other)


@pytest.mark.parametrize("family", ["mixed_sweep", "mixed_endpoints"])
def test_ipl_rows_line_up_with_aric_and_piql_task_for_task(family):
    ipl, cpl, piql = (read_manifest(f"{family}_{a}") for a in ("ipl", "cpl", "piql"))
    assert len(ipl) == len(cpl) == len(piql)

    def key(run_rel):  # runs/<root>/<env>/<combo>/<alg>_s<seed>
        return run_rel.rsplit("/", 1)[0], run_rel.rsplit("_s", 1)[1]

    for (_, r_ipl), (_, r_cpl), (_, r_piql) in zip(ipl, cpl, piql):
        assert key(r_ipl) == key(r_cpl) == key(r_piql)
    # same data in every row: components, row counts, subsample seeds
    for (c_ipl, _), (c_cpl, _) in zip(ipl, cpl):
        a, b = load(c_ipl)["dataset_kwargs"], load(c_cpl)["dataset_kwargs"]
        assert a == b
        assert load(c_ipl)["alg_kwargs"]["component_weights"] == load(c_cpl)["alg_kwargs"]["component_weights"]


def test_sweep_weights_are_the_data_fractions_and_single_feedback_weights_are_one():
    for config_rel, _ in read_manifest("mixed_sweep_ipl"):
        cfg = load(config_rel)
        comps = cfg["dataset_kwargs"]["components"]
        weights = cfg["alg_kwargs"]["component_weights"]
        assert abs(sum(weights.values()) - 1.0) < 1e-3
        assert all(weights[c["name"]] == c["weight"] for c in comps)
    for name in ("mixed_endpoints_ipl", "ipl_estop"):
        for config_rel, _ in read_manifest(name):
            weights = load(config_rel)["alg_kwargs"]["component_weights"]
            assert list(weights.values()) == [1.0]


def test_estop_runs_are_cum_estop_with_the_aric_and_piql_segment_discount():
    for config_rel, run_rel in read_manifest("ipl_estop"):
        cfg = load(config_rel)
        (comp,) = cfg["dataset_kwargs"]["components"]
        assert comp["name"] == "cum_estop" and cfg["alg_kwargs"]["component_discounts"] == {"cum_estop": 0.99}
        assert comp["dataset_class"] == "CorrBuffer" and comp["dataset_kwargs"]["path"].endswith("cum_estop_mix10000.npz")
        assert run_rel.startswith("runs/mw_cum_estop_oracle_ipl/")


def test_reg_coef_variants_are_tagged_and_leave_the_default_manifests_alone(tmp_path):
    import subprocess
    import sys

    env = dict(os.environ, PYTHONPATH=ROOT)
    out = str(tmp_path)
    for args in (["scripts/generate_mixed_sweep_manifest.py", "--alg", "ipl", "--reg-coef", "10"],
                 ["scripts/generate_mixed_sweep_manifest.py", "--alg", "ipl", "--endpoints", "--reg-coef", "10"],
                 ["scripts/generate_ipl_estop_manifest.py", "--reg-coef", "10"]):
        subprocess.run([sys.executable] + args + ["--out", out], cwd=ROOT, env=env, check=True, capture_output=True)
    for name, n_rows in (("mixed_sweep_ipl_reg10", 288), ("mixed_endpoints_ipl_reg10", 60), ("ipl_reg10_estop", 12)):
        with open(os.path.join(out, name, "manifest.tsv")) as f:
            rows = [line.rstrip("\n").split("\t") for line in f if line.strip()]
        assert len(rows) == n_rows
        for config_rel, run_rel in rows:
            assert "ipl_reg10" in run_rel, run_rel
            assert config_rel.startswith(f"slurm/manifests/{name}/configs/")
            with open(os.path.join(out, name, "configs", os.path.basename(config_rel))) as f:
                assert yaml.safe_load(f)["alg_kwargs"]["reward_reg_coef"] == 10.0
        # the tagged runs never share a directory with the default IPL runs
        default = {r[1] for r in read_manifest(name.replace("_reg10", "") if name != "ipl_reg10_estop" else "ipl_estop")}
        assert not default & {r[1] for r in rows}
    # the regulariser override is IPL-only
    bad = subprocess.run([sys.executable, "scripts/generate_mixed_sweep_manifest.py", "--alg", "cpl", "--reg-coef", "10", "--out", out],
                         cwd=ROOT, env=env, capture_output=True)
    assert bad.returncode != 0


@pytest.mark.parametrize("stages", [("all",), ("pilot", "rest")])
def test_partition_split_assigns_every_task_exactly_once(stages):
    """slurm/submit_ipl_split.sh in dry-run mode: no task is skipped or sent to two partitions."""
    import re
    import subprocess

    manifest_of = {"submit_mixed_sweep.sh": "mixed_sweep_ipl", "submit_mixed_endpoints.sh": "mixed_endpoints_ipl",
                   "submit_ipl_estop.sh": "ipl_estop"}
    assigned = {name: [] for name in manifest_of.values()}
    partitions = set()
    for stage in stages:
        env = {"DRY_RUN": "1", "PATH": os.environ["PATH"]}
        out = subprocess.run(["bash", "slurm/submit_ipl_split.sh", stage], cwd=ROOT, env=env, check=True,
                             capture_output=True, text=True).stdout
        for line in out.splitlines():
            partition, first, last, script = re.match(
                r"PARTITION=(\S+) ARRAY=(\d+)-(\d+) bash slurm/(\S+)", line).groups()
            partitions.add(partition)
            assigned[manifest_of[script]] += range(int(first), int(last) + 1)
    assert partitions == {"soc-gpu-class-grn", "granite-gpu", "rai-gpu-grn", "soc-gpu-kp"}
    for name, tasks in assigned.items():
        assert sorted(tasks) == list(range(1, len(read_manifest(name)) + 1)), name
