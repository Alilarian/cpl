"""
Plots the CHPC learning-rate tuning (slurm/lr_tune, fetched by slurm/lr_tune/fetch.sh into runs/lr_tune/).

  python scripts/plot_lr_tune.py [--manifest slurm/lr_tune/manifest.tsv ...] [--root .] [--out results/lr_tune]
  IPL tuning next to ARIC/PIQL (slurm/lr_tune_ipl/fetch.sh does this):
  python scripts/plot_lr_tune.py --manifest slurm/lr_tune/manifest.tsv slurm/lr_tune_ipl/manifest.tsv --out results/lr_tune_ipl

Writes to --out:
  curves.png   eval success vs step, one panel per (feedback type, env, algorithm), one line per learning rate
  summary.png  score per feedback type (mean over the envs), one panel per algorithm on one x-axis
  scores.csv   every run's score: peak of the 8-eval rolling mean (the paper metric) and the last-10-eval mean
Runs without a log.csv are left out (and listed). Scores use scripts/check_local_single_runs.py's score().
"""
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_local_single_runs import REPO, NAMES, ALG_NAME, read_manifest, parse_run, read_log, score  # noqa: E402

TYPE_ORDER = ["demo", "corr", "cum_estop", "pref", "scalar_window", "credit_s11"]   # rows: the types the runs have
ALG_ORDER = ["cpl", "piql", "ipl"]                                                    # panels: the algorithms they have
# ordinal blue ramps (small -> large lr), validated with the dataviz skill's validate_palette.js --ordinal
LR_COLORS = {3: ["#84b9f3", "#2370cd", "#0e3d7e"], 4: ["#84b9f3", "#519ced", "#2370cd", "#0f4a96"]}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def env_name(env):
    return env[3:-3]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=8, length=0, pad=3)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", nargs="+", default=["slurm/lr_tune/manifest.tsv"])
    ap.add_argument("--root", default=REPO, help="folder the manifest's run paths are relative to")
    ap.add_argument("--out", default=os.path.join(REPO, "results", "lr_tune"))
    a = ap.parse_args()

    runs, missing = {}, []
    for _, run in [row for m in a.manifest for row in read_manifest(m)]:
        env, typ, alg, lr, seed = parse_run(run)
        log = os.path.join(a.root, run, "log.csv")
        if not os.path.exists(log):
            missing.append(run); continue
        rows = [r for r in read_log(log) if r.get("eval/success") not in (None, "", "nan")]
        steps = np.array([float(r["step"]) for r in rows])
        succ = np.array([float(r["eval/success"]) for r in rows])
        o = np.argsort(steps)
        last = int(steps.max()) if len(steps) else 0
        peak, last10 = score(rows, last)
        runs[(env, typ, alg, lr, seed)] = dict(steps=steps[o], succ=succ[o], peak=peak, last10=last10, last=last,
                                               done=os.path.exists(os.path.join(a.root, run, "training_complete")))
    if missing:
        print(f"{len(missing)} run(s) without log.csv, left out:")
        for m in missing: print("  " + m)
    if not runs:
        sys.exit("no logs found: run bash slurm/lr_tune/fetch.sh first")

    envs = sorted({k[0] for k in runs})
    TYPES = [t for t in TYPE_ORDER if any(k[1] == t for k in runs)]
    ALGS = [x for x in ALG_ORDER if any(k[2] == x for k in runs)]
    lrs = sorted({k[3] for k in runs})
    seeds = sorted({k[4] for k in runs})
    color = {lr: LR_COLORS[len(lrs)][i] if len(lrs) in LR_COLORS else plt.cm.Blues(0.4 + 0.6 * i / max(1, len(lrs) - 1))
             for i, lr in enumerate(lrs)}
    os.makedirs(a.out, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2})

    # scores.csv
    with open(os.path.join(a.out, "scores.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["env", "type", "alg", "lr", "seed", "last_step", "done", "peak_rolling8", "last10_mean"])
        for (env, typ, alg, lr, seed), r in sorted(runs.items()):
            w.writerow([env_name(env), typ, ALG_NAME[alg], f"{lr:.0e}", seed, r["last"], int(r["done"]),
                        f"{r['peak']:.4f}", f"{r['last10']:.4f}"])

    # curves.png: rows = feedback types, columns = env x algorithm
    cols = [(e, alg) for e in envs for alg in ALGS]
    fig, axes = plt.subplots(len(TYPES), len(cols), figsize=(3.1 * len(cols), 2.05 * len(TYPES)),
                             sharex=True, sharey=True, squeeze=False)
    for i, typ in enumerate(TYPES):
        for j, (env, alg) in enumerate(cols):
            ax = axes[i, j]
            style(ax)
            for lr in lrs:
                for seed in seeds:
                    r = runs.get((env, typ, alg, lr, seed))
                    if r is None: continue
                    ax.plot(r["steps"] / 1000, r["succ"] * 100, color=color[lr], lw=2, solid_capstyle="round")
            if i == 0:
                ax.set_title(f"{env_name(env)}  ·  {ALG_NAME[alg]}", fontsize=10, color=INK, pad=8)
            if j == 0:
                ax.set_ylabel(f"{NAMES[typ]}\nsuccess %", fontsize=9, color=INK)
            if i == len(TYPES) - 1:
                ax.set_xlabel("step (k)", fontsize=9)
    axes[0, 0].set_ylim(-3, 103)
    axes[0, 0].set_yticks([0, 50, 100])
    handles = [Line2D([], [], color=color[lr], lw=2.5) for lr in lrs]
    fig.legend(handles, [f"lr {lr:.0e}" for lr in lrs], loc="upper center", ncol=len(lrs), frameon=False,
               fontsize=10, bbox_to_anchor=(0.5, 1.0))
    seed_txt = f"seed {seeds[0]}" if len(seeds) == 1 else f"seeds {seeds}"
    fig.suptitle(f"Learning-rate tuning: eval success during training ({seed_txt}, raw evals)",
                 fontsize=12, color=INK, y=1.035)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(a.out, "curves.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # cells (env, type, seed) that every lr of an algorithm has: averages over lrs use only these, so they compare alike
    alg_lrs = {alg: sorted({k[3] for k in runs if k[2] == alg}) for alg in ALGS}
    shared = [t for t in TYPES if all(any(k[1] == t and k[2] == alg for k in runs) for alg in ALGS)]   # types every alg has
    common = {alg: set.intersection(*[{(k[0], k[1], k[4]) for k in runs if k[2] == alg and k[3] == lr} for lr in alg_lrs[alg]])
              for alg in ALGS}
    n_gap = sum(1 for k in runs if (k[0], k[1], k[4]) not in common[k[2]]) + len(missing)

    def mean(alg, lr, metric, types, env=None):
        v = [runs[(e, t, alg, lr, s)][metric] for (e, t, s) in common[alg] if t in types and env in (None, e)]
        return np.mean(v) if v else np.nan

    # summary.png: score per type, mean over envs (and seeds), ARIC | PIQL on a shared x-axis
    for metric, label in (("peak", "peak of 8-eval rolling mean"), ("last10", "mean of the last 10 evals")):
        rows_y = TYPES + ["avg"]
        fig, axes = plt.subplots(1, len(ALGS), figsize=(4.75 * len(ALGS), 0.65 * len(rows_y) + 0.65), sharex=True,
                                 sharey=True, squeeze=False)
        axes = axes[0]
        for ax, alg in zip(axes, ALGS):
            style(ax)
            ax.grid(True, axis="x", color=GRID, lw=0.8)
            ax.grid(False, axis="y")
            for yi, typ in enumerate(rows_y):
                for k, lr in enumerate(lrs):
                    if lr not in alg_lrs[alg]: continue
                    v = mean(alg, lr, metric, TYPES if typ == "avg" else [typ])
                    if np.isnan(v): continue
                    ax.scatter(v * 100, yi + (k - (len(lrs) - 1) / 2) * 0.22, s=64, color=color[lr],
                               edgecolor="white", linewidth=2, zorder=3)
            ax.set_title(ALG_NAME[alg], fontsize=11, color=INK)
            ax.set_yticks(range(len(rows_y)))
            ax.set_yticklabels([NAMES[t] if t in NAMES else "Average" for t in rows_y], fontsize=9, color=INK)
            ax.axhline(len(TYPES) - 0.5, color="#bdbdbd", lw=0.8)
            ax.set_xlabel(f"success % ({label})", fontsize=9)
            ax.set_xlim(-3, 103)
        axes[0].invert_yaxis()
        handles = [Line2D([], [], marker="o", ls="", markersize=8, color=color[lr]) for lr in lrs]
        fig.legend(handles, [f"lr {lr:.0e}" for lr in lrs], loc="upper center", ncol=len(lrs), frameon=False,
                   fontsize=10, bbox_to_anchor=(0.5, 1.0))
        sub = f"Mean over {', '.join(env_name(e) for e in envs)}  ({seed_txt})"
        only = [f"{NAMES[t]}: {', '.join(ALG_NAME[x] for x in ALGS if any(k[1] == t and k[2] == x for k in runs))} only"
                for t in TYPES if t not in shared]
        if only:
            sub += "; " + "; ".join(only) + " (included in that average)"
        if n_gap:
            sub += f"; {len(missing)} run(s) missing: means use only cells every lr has"
        fig.suptitle(sub, fontsize=9, color=INK2, y=0.925)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        name = "summary.png" if metric == "peak" else "summary_last10.png"
        fig.savefig(os.path.join(a.out, name), dpi=150, bbox_inches="tight")
        plt.close(fig)

    # text table: score per (type, env, alg) for each lr, best lr marked
    print(f"\n{len(runs)} runs read, {sum(r['done'] for r in runs.values())} finished; success % = peak of 8-eval rolling mean"
          f" (last-10 mean in brackets)")
    head = "".join(f"{'lr ' + format(lr, '.0e'):>18}" for lr in lrs)
    for alg in ALGS:
        print(f"\n{ALG_NAME[alg]:<14}{'env':<12}{head}")
        for typ in TYPES:
            if not any(k[1] == typ and k[2] == alg for k in runs): continue
            for env in envs:
                pk = {lr: np.mean([runs[(env, typ, alg, lr, s)]["peak"] for s in seeds if (env, typ, alg, lr, s) in runs] or [np.nan]) for lr in lrs}
                l10 = {lr: np.mean([runs[(env, typ, alg, lr, s)]["last10"] for s in seeds if (env, typ, alg, lr, s) in runs] or [np.nan]) for lr in lrs}
                ok = [lr for lr in lrs if not np.isnan(pk[lr])]
                best = max(ok, key=lambda lr: pk[lr]) if ok else None
                cells = ["-" if np.isnan(pk[lr]) else f"{pk[lr] * 100:5.1f} ({l10[lr] * 100:5.1f})" + ("*" if lr == best else " ")
                         for lr in lrs]
                print(f"{NAMES[typ]:<14}{env_name(env):<12}" + "".join(f"{c:>18}" for c in cells))
        avg_rows = [("Average", TYPES)]
        if shared != [t for t in TYPES if any(k[1] == t and k[2] == alg for k in runs)]:
            avg_rows.append(("Avg shared", shared))       # e.g. IPL without Intervention, comparable with ARIC/PIQL
        for label, types in avg_rows:
            avg = [f"{mean(alg, lr, 'peak', types) * 100:5.1f} ({mean(alg, lr, 'last10', types) * 100:5.1f}) "
                   if lr in alg_lrs[alg] else "-" for lr in lrs]
            print(f"{label:<14}{'':<12}" + "".join(f"{c:>18}" for c in avg)
                  + f"   (over the {sum(1 for c in common[alg] if c[1] in types)} env x type x seed cells every lr has)")
    print(f"\n* = best lr for that row.  Figures: {a.out}/curves.png, summary.png, summary_last10.png; numbers: scores.csv")


if __name__ == "__main__":
    main()
