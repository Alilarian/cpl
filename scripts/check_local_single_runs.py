"""
Checks for the local matched single-type runs (scripts/generate_local_single_manifest.py): LR tuning and final runs.

  python scripts/check_local_single_runs.py configs [--manifest M]
      Before launching. Merges every config with its import (the shallow rule of research/utils/config.py) and checks:
      env/seed match the run folder, every run has the same length (250k/500k final runs, 100k tuning runs), CPL bc_steps 0,
      PIQL / IPL actor cosine T_max 250k (also in shorter runs, which stop early on it; = run length for longer runs),
      IPL Intervention segment discount 0.99, lr = the lr tag,
      label files exist, 10k labels drawn at random with subsample_seed 0, and that EVERY run of an (env, type)
      (all algorithms, learning rates and seeds) reads exactly the same data spec. One line per (type, alg, lr).
  python scripts/check_local_single_runs.py runs [--manifest M] [--max-step N] [--old]
      During/after the runs. Progress per (type, alg, lr). Finished runs (training_complete) are checked: saved
      config.yaml as above, an eval every eval_freq from 0 to the run length, lr/actor (CPL constant at its lr = no
      warm-up; PIQL / IPL on the cosine). Score = peak of an 8-eval rolling mean over <= --max-step (default: the run
      length; the metric of scripts/plot_aric_vs_piql_six.py); runs whose log reached --max-step are scored, so e.g.
      --max-step 100000 ranks stage-1 runs (STAGE_STEPS=100000).
      Prints per env mean +- sd over seeds and the task average (per-seed mean over envs, mean +- sd over seeds),
      and, when the manifest has several learning rates, the LR choice per algorithm: mean over types x envs x seeds
      of the score and of the last-10-eval mean. --old adds the paper figure's current numbers.
Exit code 1 if any check fails.
"""
import argparse
import csv
import os
import re
import sys
import zipfile
from collections import defaultdict

import numpy as np
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENVS = ["mw_button-press-v2", "mw_door-open-v2", "mw_drawer-open-v2", "mw_plate-slide-v2"]
TYPES = ["demo", "corr", "cum_estop", "pref", "scalar_window", "credit_s11"]
NAMES = {"demo": "Demonstration", "corr": "Correction", "cum_estop": "Intervention", "pref": "Comparison",
         "scalar_window": "Rating", "credit_s11": "Highlight"}
ALG_NAME = {"cpl": "ARIC", "piql": "PIQL", "ipl": "IPL"}
FINAL_STEPS, BUDGET, WIN = 250000, 10000, 8
RUN_STEPS = FINAL_STEPS          # set from the manifest's configs in main()


def piql_tmax():
    """PIQL / IPL actor cosine length: 250k for 250k runs and for shorter (tuning) runs, which stop early on the 250k schedule;
    the whole run for longer runs (e.g. 500k)."""
    return max(RUN_STEPS, FINAL_STEPS)
DEFAULT_LR = {"cpl": 1e-4, "piql": 3e-4, "ipl": 3e-4}
COSINE_ALGS = ("piql", "ipl")                # actor lr on CosineAnnealingLR; CPL's is constant
LABEL_MIRRORS = ["datasets/mw_de_labels", "datasets/cum_estop_labels_oracle"]   # local copies of /scratch/... label files
ERRORS = []


def err(msg):
    ERRORS.append(msg)


def load_cfg(path):
    """research/utils/config.py BareConfig.load: imports first (recursively), then a shallow top-level update."""
    with open(path if os.path.isabs(path) else os.path.join(REPO, path)) as f:
        data = yaml.load(f, Loader=yaml.Loader)
    out = {}
    imports = data.pop("import", [])
    for imp in [imports] if isinstance(imports, str) else imports:
        out.update(load_cfg(imp))
    out.update(data)
    return out


def n_rows(npz):
    with zipfile.ZipFile(npz) as z, z.open("obs.npy") as f:
        version = np.lib.format.read_magic(f)
        return np.lib.format._read_array_header(f, version)[0][0]


def parse_run(run):
    """.../<env>/<type>/<alg>[_lr<lr>]_s<seed> -> env, type, alg, lr (None = untagged), seed"""
    m = re.fullmatch(r".*/(mw_[^/]+)/([^/]+)/(cpl|piql|ipl)(?:_lr([^_/]+))?_s(\d+)", run)
    if not m:
        raise ValueError(f"cannot parse run path {run}")
    return m[1], m[2], m[3], (float(m[4]) if m[4] else None), int(m[5])


def data_spec(cfg):
    """[(file, subsample_n, capacity, subsample_seed)] for a mixed or a single-buffer config."""
    dk = cfg["dataset_kwargs"]
    comps = dk["components"] if "components" in dk else [{"dataset_kwargs": dk}]
    return [(c["dataset_kwargs"]["path"], c["dataset_kwargs"].get("subsample_n"), c["dataset_kwargs"].get("capacity"),
             c["dataset_kwargs"].get("subsample_seed")) for c in comps]


def check_cfg(cfg, env, typ, alg, lr, seed, where):
    if cfg.get("eval_env") != env: err(f"{where}: eval_env {cfg.get('eval_env')} != {env}")
    if cfg.get("seed") != seed: err(f"{where}: seed {cfg.get('seed')} != {seed}")
    if cfg["trainer_kwargs"]["total_steps"] != RUN_STEPS: err(f"{where}: total_steps {cfg['trainer_kwargs']['total_steps']} != {RUN_STEPS}")
    if cfg["trainer_kwargs"].get("train_dataloader_kwargs", {}).get("batch_size", 0) is not None:
        err(f"{where}: train_dataloader_kwargs.batch_size is not null (trainer_kwargs lost in a shallow merge?)")
    want_lr = DEFAULT_LR[alg] if lr is None else lr
    if abs(cfg["optim_kwargs"]["lr"] - want_lr) > 1e-12: err(f"{where}: lr {cfg['optim_kwargs']['lr']} != {want_lr}")
    if set(cfg["optim_kwargs"]) != {"lr"}: err(f"{where}: per-network optim_kwargs {cfg['optim_kwargs']} (expected one shared lr)")
    ak = cfg["alg_kwargs"]
    if alg == "cpl" and ak.get("bc_steps", 0) != 0: err(f"{where}: CPL bc_steps {ak.get('bc_steps')} (warm-up)")
    if alg in COSINE_ALGS:
        tmax = (cfg.get("schedule_kwargs") or {}).get("actor", {}).get("T_max")
        if tmax != piql_tmax(): err(f"{where}: {ALG_NAME[alg]} cosine T_max {tmax} != {piql_tmax()}")
    if alg == "ipl" and typ == "cum_estop" and ak.get("component_discounts") != {"cum_estop": 0.99}:
        err(f"{where}: IPL Intervention component_discounts {ak.get('component_discounts')} != {{'cum_estop': 0.99}}")
    spec = data_spec(cfg)
    total = 0
    for path, sub_n, cap, sub_seed in spec:
        if env not in path: err(f"{where}: label file {path} is not for {env}")
        full = path if os.path.isabs(path) else os.path.join(REPO, path)
        if not os.path.exists(full):          # a CHPC path (/scratch/...): check the local mirror of the same file
            full = next((m for m in (os.path.join(REPO, d, env, os.path.basename(path)) for d in LABEL_MIRRORS)
                         if os.path.exists(m)), full)
        if not os.path.exists(full):
            err(f"{where}: missing label file {path}"); continue
        if cap is not None or sub_n is None or sub_seed != 0:
            err(f"{where}: not a random 10k draw with seed 0 (subsample_n {sub_n}, capacity {cap}, seed {sub_seed})")
        total += min(x for x in (n_rows(full), sub_n, cap) if x is not None)
    if total != BUDGET: err(f"{where}: {total} labels, expected {BUDGET}")
    return spec


def summarize(cfg, alg):
    ak, sch = cfg["alg_kwargs"], cfg.get("schedule")
    sch = "none" if not sch else (sch.get("actor") if isinstance(sch, dict) else sch)
    sch = sch[-1] if isinstance(sch, list) else sch
    if alg == "cpl":
        sch = "constant (warm-up inert)" if sch == "linear_warmup" and ak.get("bc_steps", 0) == 0 else sch
        extra = f"alpha {ak.get('alpha')} bias {ak.get('contrastive_bias')} bc_steps {ak.get('bc_steps', 0)}"
    elif alg == "ipl":
        sch = f"cosine T_max {cfg['schedule_kwargs']['actor'].get('T_max')}" if sch == "CosineAnnealingLR" else sch
        extra = (f"beta {ak.get('beta')} expectile {ak.get('expectile')} reg {ak.get('reward_reg_coef')} tau {ak.get('tau')}"
                 f" discounts {ak.get('component_discounts') or '-'}")
    else:
        sch = f"cosine T_max {cfg['schedule_kwargs']['actor'].get('T_max')}" if sch == "CosineAnnealingLR" else sch
        extra = f"beta {ak.get('beta')} expectile {ak.get('expectile')} reward_steps {ak.get('reward_steps')} bias {ak.get('contrastive_bias')}"
    return (f"{cfg['alg']:<10} lr {cfg['optim_kwargs']['lr']:<7g} {sch:<24} steps {cfg['trainer_kwargs']['total_steps']} "
            f"batch {cfg['dataset_kwargs']['batch_size']} eval {cfg['trainer_kwargs']['eval_kwargs']['num_ep']}ep | {extra}")


def read_manifest(m):
    with open(m if os.path.isabs(m) else os.path.join(REPO, m)) as f:
        return [tuple(l.rstrip("\n").split("\t")) for l in f if l.strip()]


def lr_str(alg, lr):
    return f"{DEFAULT_LR[alg] if lr is None else lr:.0e}"


def cmd_configs(a):
    rows = read_manifest(a.manifest)
    ref, summary, count = {}, {}, defaultdict(int)
    for cfg_path, run in rows:
        env, typ, alg, lr, seed = parse_run(run)
        cfg = load_cfg(cfg_path)
        spec = check_cfg(cfg, env, typ, alg, lr, seed, run)
        if ref.setdefault((env, typ), (spec, run))[0] != spec:
            err(f"{run} reads different data than {ref[(env, typ)][1]}: {spec} vs {ref[(env, typ)][0]}")
        line = summarize(cfg, alg)
        key = (typ, alg, lr_str(alg, lr))
        if summary.setdefault(key, line) != line: err(f"{run}: settings differ from other {key} runs")
        count[key] += 1
    seeds = sorted({parse_run(r)[4] for _, r in rows})
    envs = sorted({parse_run(r)[0] for _, r in rows})
    print(f"{len(rows)} runs in {a.manifest}: seeds {seeds}, envs {[e[3:-3] for e in envs]}\n")
    for typ in TYPES:
        for key in sorted(k for k in summary if k[0] == typ):
            print(f"{NAMES[typ]:<13} {key[1]:<4} x{count[key]:<3} {summary[key]}")
    ex_key = next(iter(ref))
    print(f"\ndata spec {ex_key}: {ref[ex_key][0]}   (identical for every run of that env/type)")


def read_log(path):
    return list({r["step"]: r for r in csv.DictReader(open(path))}.values())


def score(rows, max_step):
    v = np.array([float(r["eval/success"]) for r in rows if float(r["step"]) <= max_step and r["eval/success"] not in ("", "nan")])
    if len(v) == 0: return np.nan, np.nan
    peak = float(v.max()) if len(v) < WIN else float(np.convolve(v, np.ones(WIN) / WIN, mode="valid").max())
    return peak, float(v[-10:].mean())


def check_finished(run, env, typ, alg, lr, seed, rows):
    saved = os.path.join(REPO, run, "config.yaml")
    cfg = yaml.load(open(saved), Loader=yaml.Loader) if os.path.exists(saved) else None
    if cfg is None:
        err(f"{run}: no saved config.yaml")
    else:
        check_cfg(cfg, env, typ, alg, lr, seed, run + " (saved config)")
    tk = cfg["trainer_kwargs"] if cfg else {"total_steps": RUN_STEPS, "eval_freq": 5000}
    steps = [int(float(r["step"])) for r in rows]
    if steps != list(range(0, tk["total_steps"] + 1, tk["eval_freq"])):
        err(f"{run}: eval steps {steps[:2]}..{steps[-1:]} ({len(steps)} rows), expected 0..{tk['total_steps']} every {tk['eval_freq']}")
    want = DEFAULT_LR[alg] if lr is None else lr
    if "lr/actor" not in rows[0]:
        err(f"{run}: no lr/actor column"); return
    lrs = [float(r["lr/actor"]) for r in rows]
    if alg == "cpl" and any(abs(x - want) > 1e-12 for x in lrs):
        err(f"{run}: CPL lr not constant {want} {lrs[:4]}")
    if alg in COSINE_ALGS:  # logged after the step's scheduler.step(): cosine at (step + 1) / T_max
        expect = [want * (1 + np.cos(np.pi * (s + 1) / piql_tmax())) / 2 for s in steps]
        if max(abs(x - e) for x, e in zip(lrs, expect)) > 0.01 * want:
            err(f"{run}: {ALG_NAME[alg]} lr {lrs[0]:.3g}..{lrs[-1]:.3g} is not the {want} cosine over {piql_tmax()} ({expect[-1]:.3g} expected last)")


def old_numbers():
    """The paper figure's current per-run values: scripts/plot_aric_vs_piql_six.py collect()."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    argv, sys.argv = sys.argv, [sys.argv[0]]
    try:
        import plot_aric_vs_piql_six as p
        D = p.collect()
    finally:
        sys.argv = argv
    T = {"demo": "demo", "corr": "corr", "pref": "pref", "scalar_window": "scalar", "credit_s11": "credit", "cum_estop": "estop"}
    return {(alg, None): {(e, t, s): v for (e, ot, s), v in D[key].items() for t in T if T[t] == ot}
            for alg, key in (("cpl", "ARIC"), ("piql", "PIQL"))}


def fmt(vals):
    vals = [v for v in vals if not np.isnan(v)]
    if not vals: return "-"
    return f"{np.mean(vals) * 100:.1f}±{np.std(vals, ddof=1) * 100 if len(vals) > 1 else 0:.1f}"


def table(R, label, max_step):
    """R: {(alg, lr): {(env, type, seed): score}}"""
    keys = sorted(R, key=lambda k: (k[0], DEFAULT_LR[k[0]] if k[1] is None else k[1]))
    envs = [e for e in ENVS if any(k[0] == e for d in R.values() for k in d)]
    print(f"\n{label}: success % (peak of 8-eval rolling mean, <= {max_step // 1000}k); mean ± sd over seeds")
    print(f"{'':<14}{'alg':<5}{'lr':>7}" + "".join(f"{e[3:-3]:>14}" for e in envs) + f"{'task avg':>14}{'n':>4}")
    for typ in TYPES:
        for alg, lr in keys:
            d = R[(alg, lr)]
            seeds = sorted({k[2] for k in d if k[1] == typ})
            if not seeds: continue
            cells = [fmt([d.get((e, typ, s), np.nan) for s in seeds]) for e in envs]
            per_seed = [np.mean([d.get((e, typ, s), np.nan) for e in envs]) for s in seeds]
            print(f"{NAMES[typ]:<14}{ALG_NAME[alg]:<5}{lr_str(alg, lr):>7}" + "".join(f"{c:>14}" for c in cells)
                  + f"{fmt(per_seed):>14}{len([k for k in d if k[1] == typ]):>4}")


def cmd_runs(a):
    rows = read_manifest(a.manifest)
    prog = defaultdict(lambda: [0, 0, 0, 0, 0])      # done, reached max-step, running, waiting, failed
    R, L = defaultdict(dict), defaultdict(dict)       # peak score, last-10 mean
    for _, run in rows:
        env, typ, alg, lr, seed = parse_run(run)
        d = os.path.join(REPO, run)
        log, out = os.path.join(d, "log.csv"), os.path.join(d, "train.out")
        p = prog[(typ, alg, lr_str(alg, lr))]
        lg = read_log(log) if os.path.exists(log) else []
        last = max((int(float(r["step"])) for r in lg), default=-1)
        if os.path.exists(os.path.join(d, "training_complete")):
            p[0] += 1
            check_finished(run, env, typ, alg, lr, seed, lg)
        elif last >= a.max_step:
            p[1] += 1
        elif os.path.exists(out) and "Traceback" in open(out, errors="ignore").read():
            p[4] += 1; err(f"{run}: Traceback in train.out")
        elif lg:
            p[2] += 1
        else:
            p[3] += 1
        if last >= a.max_step:
            R[(alg, lr)][(env, typ, seed)], L[(alg, lr)][(env, typ, seed)] = score(lg, a.max_step)
    print(f"{'':<14}{'alg':<5}{'lr':>7}{'done':>6}{f'>={a.max_step // 1000}k':>8}{'running':>9}{'waiting':>9}{'failed':>8}")
    for typ in TYPES:
        for key in sorted(k for k in prog if k[0] == typ):
            print(f"{NAMES[typ]:<14}{ALG_NAME[key[1]]:<5}{key[2]:>7}" + "".join(f"{x:>{w}}" for x, w in zip(prog[key], (6, 8, 9, 9, 8))))
    if R:
        table(R, "Results", a.max_step)
    lrs = defaultdict(set)
    for alg, lr in R: lrs[alg].add(lr)
    if any(len(v) > 1 for v in lrs.values()):
        print(f"\nLR choice (mean over every scored type x env x seed; only cells scored for every lr of that alg count)")
        for alg in sorted(lrs):
            cells = set.intersection(*[set(R[(alg, lr)]) for lr in lrs[alg]])
            for lr in sorted(lrs[alg], key=lambda x: DEFAULT_LR[alg] if x is None else x):
                pk = np.mean([R[(alg, lr)][c] for c in cells]) if cells else np.nan
                l10 = np.mean([L[(alg, lr)][c] for c in cells]) if cells else np.nan
                print(f"  {ALG_NAME[alg]} lr {lr_str(alg, lr)}: peak {pk * 100:5.1f}   last-10 mean {l10 * 100:5.1f}   ({len(cells)} cells)")
    if a.old:
        try:
            table(old_numbers(), "Paper figure now (scripts/plot_aric_vs_piql_six.py sources)", FINAL_STEPS)
        except Exception as e:
            print(f"\n(--old failed: {e!r})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["configs", "runs"])
    ap.add_argument("--manifest", default="configs/local_single_250k/manifest.tsv")
    ap.add_argument("--max-step", type=int, default=None, help="runs: score runs whose log reached this step, over <= it (default: run length)")
    ap.add_argument("--old", action="store_true", help="runs: also print the paper figure's current numbers")
    a = ap.parse_args()
    global RUN_STEPS
    RUN_STEPS = load_cfg(read_manifest(a.manifest)[0][0])["trainer_kwargs"]["total_steps"]
    if a.max_step is None:
        a.max_step = RUN_STEPS
    print(f"run length {RUN_STEPS // 1000}k steps (from the manifest)")
    (cmd_configs if a.what == "configs" else cmd_runs)(a)
    if ERRORS:
        print(f"\n{len(ERRORS)} PROBLEM(S):")
        for e in ERRORS[:60]:
            print("  " + e)
        if len(ERRORS) > 60: print(f"  ... {len(ERRORS) - 60} more")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
