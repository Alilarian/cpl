"""Progress of the mixing-ratio sweep (reads runs/mw_mixed_sweep + the two manifests).

    python3 scripts/sweep_progress.py [--fresh MIN] [--total-steps N] [--root DIR]

Per run: done (training_complete), running (log.csv touched in the last --fresh minutes),
stalled (has a log, no sentinel, log is old: walltime-killed or crashed -> resubmit),
not started. Prints totals per algorithm and per base+expert, the mean progress of running
runs, and ARRAY-ready task-ID ranges for stalled and not-started runs.
Stdlib only; runs/ is shared scratch, so any CHPC login node shows all clusters.
"""
import argparse, csv, os, time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ranges(ids):
    ids, out = sorted(ids), []
    for i in ids:
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out) or "-"


def last_step(path):
    try:
        with open(path) as f:
            rows = list(csv.reader(f))
        if len(rows) < 2:
            return 0
        h = rows[0]
        c = h.index("step") if "step" in h else h.index("time/step")
        for r in reversed(rows[1:]):
            if len(r) > c and r[c] != "":
                return int(float(r[c]))
    except Exception:
        pass
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", type=float, default=30, help="minutes: log newer than this = running")
    ap.add_argument("--total-steps", type=int, default=250000)
    ap.add_argument("--root", default=ROOT)
    a = ap.parse_args()
    now = time.time()
    for alg in ("cpl", "piql"):
        man = os.path.join(a.root, "slurm", "manifests", f"mixed_sweep_{alg}", "manifest.tsv")
        lines = [l.rstrip("\n").split("\t") for l in open(man) if l.strip()]
        st = {}      # task id -> (status, step)
        by = defaultdict(lambda: defaultdict(int))
        for tid, (_, rel) in enumerate(lines, 1):
            d = os.path.join(a.root, rel)
            combo = rel.split("/")[-2].rsplit("_r", 1)[0]
            if os.path.exists(os.path.join(d, "training_complete")):
                s, step = "done", a.total_steps
            elif os.path.exists(os.path.join(d, "log.csv")):
                step = last_step(os.path.join(d, "log.csv"))
                age = (now - os.path.getmtime(os.path.join(d, "log.csv"))) / 60
                s = "running" if age <= a.fresh else "stalled"
            else:
                s, step = "not started", 0
            st[tid] = (s, step)
            by[combo][s] += 1
        n = len(lines)
        cnt = defaultdict(int)
        for s, _ in st.values():
            cnt[s] += 1
        run_steps = [x for s, x in st.values() if s == "running"]
        print(f"\n=== {'ARIC' if alg == 'cpl' else 'PIQL'}  ({n} runs) ===")
        print("  " + "   ".join(f"{k}: {cnt[k]}" for k in ("done", "running", "stalled", "not started")))
        if run_steps:
            print(f"  running runs: mean {sum(run_steps) / len(run_steps) / a.total_steps:.0%} of {a.total_steps} steps")
        print(f"  {'base+expert':24s} done running stalled notstarted")
        for combo in sorted(by):
            b = by[combo]
            print(f"  {combo:24s} {b['done']:4d} {b['running']:7d} {b['stalled']:7d} {b['not started']:10d}")
        print(f"  stalled task IDs (resubmit):     {ranges([t for t, (s, _) in st.items() if s == 'stalled'])}")
        print(f"  not-started task IDs:            {ranges([t for t, (s, _) in st.items() if s == 'not started'])}")


if __name__ == "__main__":
    main()
