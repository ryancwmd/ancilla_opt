"""Open-question sweeps: the depth weight lam_d, and budget mode.

    uv run python experiments/sensitivity.py [--quick]

lam_d sensitivity: for lam_d in {0, 0.005, 0.01, 0.02, 0.05}, the exact
brute-force flip thresholds in lam_a on every benchmark and noise scale, and
the fraction of the 21-point lam_a sweep where the trained-and-rounded
schedule is optimal.

Budget mode: loss.py replaces lam_a * SmoothMax with
lam_a * softplus(kappa (SmoothMax - B)) / kappa (kappa = 10). The matching
discrete objective is J_B(d) = (1 - F_d or -log F_d) + lam_a softplus(kappa (peak_d - B)) / kappa
+ lam_d (depth_d - depth_0), minimised by brute force for each budget B and
compared with the trained schedule.

Training uses the v1 engine on the brute-force table's fidelities (equal to
v2's loss to 1e-10). Writes results/sensitivity.{json,md} and
figures/sensitivity_lam_d.png, figures/sensitivity_budget.png.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from common import (FIGURES, INK, INK2, MARKERS, NOISE_SCALES, RESULTS, SERIES, add_fidelity_loss, circuits,
                    get_backend, sweep_lams, git_rev, md_table, noise_dict, style_axes, write_json)

import baselines as B
import evaluate as E
import loss as L
import sim
import train as T

LAM_DS = (0.0, 0.005, 0.01, 0.02, 0.05)
BUDGETS = (0.5, 1.5, 2.5, 3.5)
BUDGET_LAMS = (0.3, 1.0)
BUDGET_SCALES = (0.0, 1.0)
BENCHMARKS = ("toy", "bench2", "chain6", "chain10", "overlap8", "overlap9")


def budget_objective(row, depth0, lam_a, lam_d, budget, fl):
    soft = math.log1p(math.exp(L.KAPPA * (row["peak_ancillas"] - budget))) / L.KAPPA
    return B.fidelity_term(row["fidelity"], fl) + lam_a * soft + lam_d * (row["depth"] - depth0)


def optimal_fraction(table, lams, rs, objective):
    index = {tuple(row["d"]): i for i, row in enumerate(table)}
    out = []
    for lam, r in zip(lams, rs):
        Js = [objective(row, lam) for row in table]
        out.append(Js[index[E.round_decisions(r)]] - min(Js) <= 1e-12)
    return float(np.mean(out))


def run_benchmark(name, make_noise, simulator, steps, quick, fl):
    p = circuits.BENCHMARKS[name]()
    scales = (0.0, 1.0) if quick else NOISE_SCALES
    lams = sweep_lams(fl)[::5] if quick else sweep_lams(fl)
    lam_ds = (0.0, 0.01) if quick else LAM_DS
    rec = {"N": len(p.decisions), "lam_d": {}, "budget": {}}
    for s in scales:
        noise = make_noise(s)
        table = B.schedule_table(p, noise, simulator)
        depth0 = table[0]["depth"]
        engine = sim.Exact(p, noise, fids=[row["fidelity"] for row in table])
        per = {}
        for lam_d in lam_ds:
            res = T.train_batch(p, noise, lams, lam_d=lam_d, steps=steps, method="v1", engine=engine,
                                fidelity_loss=fl)
            frac = optimal_fraction(table, lams, res["r"],
                                    lambda row, lam: B.objective(row, depth0, lam, lam_d, fl))
            per[str(lam_d)] = {"flip_thresholds": B.flip_thresholds(table, lam_d, fl), "optimal_fraction": frac}
        rec["lam_d"][str(s)] = per
        if s in BUDGET_SCALES:
            rows = []
            for lam_a in BUDGET_LAMS:
                for budget in BUDGETS:
                    obj = lambda row, lam, b=budget: budget_objective(row, depth0, lam, 0.01, b, fl)
                    Js = [obj(row, lam_a) for row in table]
                    best = table[int(np.argmin(Js))]
                    res = T.train_batch(p, noise, [lam_a], lam_d=0.01, steps=steps, budget=budget, method="v1",
                                        engine=engine, fidelity_loss=fl)
                    d = E.round_decisions(res["r"][0])
                    row = next(rr for rr in table if tuple(rr["d"]) == d)
                    rows.append({"lam_a": lam_a, "budget": budget, "trained_d": d, "brute_force_d": tuple(best["d"]),
                                 "optimal": obj(row, lam_a) - min(Js) <= 1e-12,
                                 "excess_J": obj(row, lam_a) - min(Js),
                                 "trained_peak": row["peak_ancillas"], "brute_force_peak": best["peak_ancillas"],
                                 "trained_F": row["fidelity"], "brute_force_F": best["fidelity"]})
            rec["budget"][str(s)] = rows
    return rec


def plot_lam_d(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(out["benchmarks"])
    cols = 3
    rows = math.ceil(len(names) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 3.4 * rows + 0.6), squeeze=False)
    for ax, name in zip(axes.flat, names):
        rec = out["benchmarks"][name]["lam_d"]
        for k, s in enumerate(rec):
            lds = [float(x) for x in rec[s]]
            first = [rec[s][x]["flip_thresholds"][0]["lam_a"] if rec[s][x]["flip_thresholds"] else np.nan
                     for x in rec[s]]
            ax.plot(lds, first, color=SERIES[k], marker=MARKERS[k], linewidth=2, markersize=5,
                    markeredgecolor="white", label="noiseless" if float(s) == 0 else "s = %g" % float(s))
        ax.set_title(name, color=INK, fontsize=10)
        ax.set_xlabel("lam_d, weight per extra layer (loss units per layer)")
        ax.set_ylabel("first flip lam_a (loss units per ancilla)")
        style_axes(ax)
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    axes[0, 0].legend(frameon=False, fontsize=7)
    n = out["config"]["noise"]
    fig.suptitle("Brute-force first flip threshold in lam_a against the depth weight lam_d", color=INK, fontsize=12)
    fig.text(0.5, 0.005, "Noise at s = 1: p1 = %g, p2 = %g, p3 = 1-(1-p2)^6, t_layer = %g µs, T1 = %s µs, T2 = %s µs; "
             "s scales error rates by s and T1, T2 by 1/s." % (n["p1"], n["p2"], n["t_layer_us"], n["T1_us"],
                                                             n["T2_us"]), ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_budget(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(out["benchmarks"])
    fig, axes = plt.subplots(1, len(BUDGET_LAMS), figsize=(6.2 * len(BUDGET_LAMS), 4.6), squeeze=False, sharey=True)
    s = "1.0" if "1.0" in next(iter(out["benchmarks"].values()))["budget"] else "0.0"
    for j, lam_a in enumerate(BUDGET_LAMS):
        ax = axes[0, j]
        for k, name in enumerate(names):
            rows = [r for r in out["benchmarks"][name]["budget"][s] if r["lam_a"] == lam_a]
            bs = [r["budget"] for r in rows]
            ax.plot(bs, [r["brute_force_peak"] for r in rows], color=(SERIES + ["#7a5af5", "#c23b7a"])[k],
                    linewidth=1.5, linestyle="--")
            ax.scatter(bs, [r["trained_peak"] + 0.04 * (k - len(names) / 2) for r in rows],
                       color=(SERIES + ["#7a5af5", "#c23b7a"])[k], marker=(MARKERS * 2)[k], s=28, label=name,
                       edgecolors="white", linewidths=0.6)
        ax.plot(BUDGETS, BUDGETS, color=INK2, linewidth=0.8, linestyle=":")
        ax.set_title("lam_a = %g, noise s = %s" % (lam_a, s), color=INK, fontsize=10)
        ax.set_xlabel("budget B (ancillas)")
        style_axes(ax)
    axes[0, 0].set_ylabel("peak live ancillas of the chosen schedule")
    axes[0, 0].legend(frameon=False, fontsize=7, title="trained (markers), brute force (dashed)", title_fontsize=7)
    fig.suptitle("Budget mode: chosen peak against budget B (dotted: peak = B)", color=INK, fontsize=12)
    term = "-log F" if out["config"].get("fidelity_loss") == "-logF" else "(1 - F)"
    fig.text(0.5, 0.01, "J_B = %s + lam_a softplus(10 (peak - B)) / 10 + lam_d (depth - depth_0), lam_d = 0.01. "
             "Default noise parameters scaled by s." % term, ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def markdown(out) -> str:
    txt = ["# Sensitivity: lam_d and budget mode\n\n## First brute-force flip threshold in lam_a against lam_d\n\n"]
    rows = []
    for name, rec in out["benchmarks"].items():
        for s, per in rec["lam_d"].items():
            rows.append([name, s] + ["%.4f (%.2f)" % (v["flip_thresholds"][0]["lam_a"], v["optimal_fraction"])
                                     if v["flip_thresholds"] else "none (%.2f)" % v["optimal_fraction"]
                                     for v in per.values()])
    lds = list(next(iter(out["benchmarks"].values()))["lam_d"]["0.0"])
    txt.append(md_table(["benchmark", "noise scale s"] + ["lam_d = %s" % x for x in lds], rows))
    txt.append("\nEach cell: first flip lam_a (optimal fraction of the trained 21-point lam_a sweep, z0 = 0).\n\n")
    txt.append("## Budget mode (lam_d = 0.01)\n\n")
    rows = []
    for name, rec in out["benchmarks"].items():
        for s, rs in rec["budget"].items():
            for r in rs:
                rows.append([name, s, r["lam_a"], r["budget"], "".join(map(str, r["trained_d"])),
                             "".join(map(str, r["brute_force_d"])), r["trained_peak"], r["brute_force_peak"],
                             "%.4f" % r["trained_F"], "%.4f" % r["brute_force_F"], "yes" if r["optimal"] else "no"])
    txt.append(md_table(["benchmark", "s", "lam_a", "budget B", "trained d", "brute-force d", "trained peak",
                         "brute-force peak", "trained F", "brute-force F", "optimal"], rows))
    opt = [r["optimal"] for rec in out["benchmarks"].values() for rs in rec["budget"].values() for r in rs]
    txt.append("\nTrained schedule optimal for J_B in %d of %d budget runs.\n" % (sum(opt), len(opt)))
    return "".join(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", default="sensitivity")
    ap.add_argument("--replot", action="store_true", help="redraw the figures from results/<out>.json")
    add_fidelity_loss(ap)
    args = ap.parse_args()
    if args.replot:
        out = json.loads((RESULTS / ("%s.json" % args.out)).read_text(encoding="utf-8"))
        plot_lam_d(out, FIGURES / ("%s_lam_d.png" % args.out))
        plot_budget(out, FIGURES / ("%s_budget.png" % args.out))
        return
    steps = 40 if args.quick else args.steps
    make_noise, simulator, label = get_backend("a")
    names = ("toy", "bench2") if args.quick else BENCHMARKS
    out = {"config": {"script": "experiments/sensitivity.py", "quick": args.quick, "steps": steps,
                      "fidelity_loss": args.fidelity_loss,
                      "lam_ds": LAM_DS, "lams": sweep_lams(args.fidelity_loss), "budgets": BUDGETS, "budget_lams": BUDGET_LAMS,
                      "kappa": L.KAPPA, "backend": label, "noise": noise_dict(make_noise(1.0)), "git": git_rev()},
           "benchmarks": {}}
    t0 = time.time()
    for name in names:
        t1 = time.time()
        out["benchmarks"][name] = run_benchmark(name, make_noise, simulator, steps, args.quick,
                                                 args.fidelity_loss)
        print("%s done (%.0fs)" % (name, time.time() - t1), flush=True)
    out["seconds"] = time.time() - t0
    write_json(args.out, out)
    (RESULTS / ("%s.md" % args.out)).write_text(markdown(out), encoding="utf-8")
    FIGURES.mkdir(exist_ok=True)
    plot_lam_d(out, FIGURES / ("%s_lam_d.png" % args.out))
    plot_budget(out, FIGURES / ("%s_budget.png" % args.out))
    print(markdown(out))
    print("done in %.1fs" % out["seconds"])


if __name__ == "__main__":
    main()
