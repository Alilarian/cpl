"""ARIC vs PIQL success rate for the six feedback types (paper experiment figs).

Metric: peak of an 8-point rolling mean of eval/success over the first 250k steps
(same as scripts/aggregate_mw_results_table.py). Per-env bars: mean +- sd over 3 seeds.
Aggregate: per-seed mean over the 4 envs, then mean +- sd over seeds.
Sources: demo/pref/corr = Sept W&B exports; Rating = runs/mw_b10k/*/scalar_window;
Highlight = runs/mw_b10k/*/credit_s11; Intervention = runs/mw_cum_estop_oracle_{cpl,piql}.
Old Rating (scalar) / Highlight (credit_assignment) runs are NOT used.
"""
import csv, glob, re, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/mnt/data/Projects/cpl"
EXP = f"{R}/runs/most recent results/"
ENVS = ["mw_button-press-v2", "mw_door-open-v2", "mw_drawer-open-v2", "mw_plate-slide-v2"]
ENV_LABEL = {"mw_button-press-v2": "Button Press", "mw_door-open-v2": "Door Open",
             "mw_drawer-open-v2": "Drawer Open", "mw_plate-slide-v2": "Plate Slide"}
TYPES = [("demo", "Demonstration"), ("corr", "Correction"), ("estop", "Intervention"),
         ("pref", "Comparison"), ("scalar", "Rating"), ("credit", "Highlight")]
MAXSTEP, WIN = 250000, 8

def wpeak(steps, vals):
    m = np.array(steps) <= MAXSTEP
    v = np.array(vals)[m]
    v = v[~np.isnan(v)]
    if len(v) < WIN: return float(v.max())
    return float(np.convolve(v, np.ones(WIN) / WIN, mode="valid").max())

def read_export(fn, pat):
    """pat: regex on series name before ' - eval/success' with groups env,type,seed -> dict[(env,type,seed)]"""
    rows = list(csv.reader(open(EXP + fn)))
    h = rows[0]; steps = [float(r[0]) for r in rows[1:]]
    out = {}
    for j, c in enumerate(h):
        if not c.endswith(" - eval/success"): continue
        m = re.fullmatch(pat, c[:-len(" - eval/success")])
        if not m: continue
        vals = [float(r[j]) if r[j] not in ("", "NaN") else np.nan for r in rows[1:]]
        out[(m[1], m[2], int(m[3]))] = wpeak(steps, vals)
    return out

def read_log(path):
    rows = list(csv.DictReader(open(path)))
    return wpeak([float(r["step"]) for r in rows], [float(r["eval/success"]) for r in rows])

def collect():
    D = {"ARIC": {}, "PIQL": {}}
    which = sys.argv[1] if len(sys.argv) > 1 else "cb"
    # ARIC (CPL) demo/pref/corr
    aric_fn = {"cb": "wandb_export_2026-09-23T22_29_49.067-06_00_.csv",
               "cb05": "wandb_export_2026-09-24T10_30_33.945-06_00_contrastive05.csv"}[which]
    for (e, t, s), v in read_export(aric_fn, r"(mw_[^/]+)/(demo|pref|corr)_s(\d)").items():
        D["ARIC"][(e, t, s)] = v
    for (e, t, s), v in read_export("wandb_export_2026-09-24T11_26_40.165-06_00_piql.csv",
                                    r"(mw_[^/]+)/(pref|corr)/piql_s(\d)").items():
        D["PIQL"][(e, t, s)] = v
    for (e, t, s), v in read_export("wandb_export_2026-09-28T16_30_50.488-06_00_piql_demo.csv",
                                    r"(mw_[^/]+)/(demo)_s(\d)").items():
        D["PIQL"][(e, t, s)] = v
    for e in ENVS:
        for s in range(3):
            for alg, a in (("ARIC", "cpl"), ("PIQL", "piql")):
                D[alg][(e, "scalar", s)] = read_log(f"{R}/runs/mw_b10k/{e}/scalar_window/{a}_s{s}/log.csv")
                D[alg][(e, "credit", s)] = read_log(f"{R}/runs/mw_b10k/{e}/credit_s11/{a}_s{s}/log.csv")
                D[alg][(e, "estop", s)] = read_log(f"{R}/runs/mw_cum_estop_oracle_{a}/{e}/cum_estop_s{s}/log.csv")
    return D

C = {"ARIC": "#1f5fa8", "PIQL": "#d9822b"}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False})

def stat(D, alg, t, envs):
    per_seed = []
    for s in range(3):
        v = [D[alg].get((e, t, s)) for e in envs]
        if any(x is None for x in v): continue
        per_seed.append(np.mean(v))
    a = np.array(per_seed)
    return (a.mean(), a.std(ddof=1) if len(a) > 1 else 0.0, a, len(a))

def panel(ax, D, envs, title):
    x = np.arange(len(TYPES)); w = 0.38
    for k, alg in enumerate(["ARIC", "PIQL"]):
        m, sd, pts = [], [], []
        for t, _ in TYPES:
            mm, ss, a, n = stat(D, alg, t, envs)
            m.append(mm); sd.append(ss); pts.append(a)
        xs = x + (k - 0.5) * w
        ax.bar(xs, m, w, yerr=sd, color=C[alg], label=alg, capsize=2, error_kw={"lw": 0.8}, zorder=2)
        for xi, a in zip(xs, pts):
            ax.scatter([xi] * len(a), a, s=5, c="white", edgecolors="k", linewidths=0.4, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in TYPES], rotation=25, ha="right")
    ax.set_ylim(0, 1.0); ax.set_yticks([0,.25,.5,.75,1.0]); ax.set_ylabel("Success rate"); ax.set_title(title, fontsize=9, loc="left")
    ax.grid(axis="y", lw=0.3, alpha=0.5, zorder=0)

if __name__ == "__main__":
    D = collect()
    out = f"{R}/results/paper_figs"; os.makedirs(out, exist_ok=True)
    for e in ENVS:
        fig, ax = plt.subplots(figsize=(3.4, 2.4)); panel(ax, D, [e], ENV_LABEL[e])
        fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncol=2, loc="upper right", fontsize=7, bbox_to_anchor=(1, 1.0))
        fig.tight_layout(); fig.savefig(f"{out}/aric_vs_piql_{e}.pdf"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(3.4, 2.4)); panel(ax, D, ENVS, "Average over 4 tasks")
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncol=2, loc="upper right", fontsize=7, bbox_to_anchor=(1, 1.0))
    fig.tight_layout(); fig.savefig(f"{out}/aric_vs_piql_all_envs.pdf"); plt.close(fig)
    fig, axs = plt.subplots(1, 5, figsize=(7.0 * 1.9, 2.5), sharey=True)
    for ax, (envs, ti) in zip(axs, [([e], ENV_LABEL[e]) for e in ENVS] + [(ENVS, "Average (4 tasks)")]):
        panel(ax, D, envs, ti)
    for ax in axs[1:]: ax.set_ylabel("")
    fig.legend(*axs[-1].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper center", fontsize=8, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0,0,1,0.94)); fig.savefig(f"{out}/aric_vs_piql_overview.pdf", bbox_inches="tight"); plt.close(fig)
    print(f"{'type':14s}" + "".join(f"{ENV_LABEL[e][:8]:>16s}" for e in ENVS) + f"{'avg':>16s}")
    for t, l in TYPES:
        row = f"{l:14s}"
        for envs in [[e] for e in ENVS] + [ENVS]:
            row += "  " + "/".join(f"{stat(D,a,t,envs)[0]*100:5.1f}" for a in ("ARIC", "PIQL")) + "  "
        print(row)
