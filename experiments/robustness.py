"""Solution quality and robustness of trained-and-rounded schedules.

    uv run python experiments/robustness.py [--quick] [--lam-d 0.01]

On every benchmark with N <= 12, at every noise scale and every lam_a of the
integration sweep, trains from z = 0, from 5 seeded random starts
(z0 ~ N(0, 1)) and from 3 fixed non-zero starts (all +2, all -2, alternating),
then varies the beta schedule, learning rate and step count on a 3 x 3 x 3 grid
(from z = 0). Each rounded schedule is compared with brute force: exact match,
and the excess objective J(trained) - J(optimal). Mismatches more than 15%
away from every brute-force flip threshold are listed.

Training here uses the v1 engine built from the brute-force table's own
schedule fidelities. Its loss equals v2's to 1e-10 (tests/test_sim.py), and a
v2 spot check on every benchmark (3 lam_a, 60 steps, s = 1) confirms that v1 and
v2 training follow the same trajectory.
Writes results/robustness.{json,md} and figures/robustness.png.
"""
from __future__ import annotations

import argparse
import itertools
import time

import numpy as np

from common import (FIGURES, INK, INK2, MARKERS, NOISE_SCALES, RESULTS, SEQUENTIAL, SERIES, circuits, get_backend,
                    git_rev, md_table, noise_dict, style_axes, write_json)

import baselines as B
import evaluate as E
import sim
import train as T

SWEEP_LAMS = tuple(float(x) for x in np.logspace(np.log10(0.01), np.log10(0.3), 21))
BAND_REL = 0.15
SEEDS = (0, 1, 2, 3, 4)
BETAS = ((2.0, 20.0), (1.0, 10.0), (5.0, 50.0))
LRS = (0.03, 0.1, 0.3)
STEPS = (100, 300, 1000)
BENCHMARKS = ("toy", "bench2", "chain6", "chain10", "overlap8", "overlap9")
V2_CHECK_LAMS = (0.02, 0.08, 0.3)
V2_CHECK_STEPS = 60


def inits(N: int) -> dict:
    out = {"zero": np.zeros(N)}
    for s in SEEDS:
        out["seed%d" % s] = T.initial_logits(N, seed=s, init_std=1.0)
    out["plus2"] = np.full(N, 2.0)
    out["minus2"] = np.full(N, -2.0)
    out["alt2"] = np.array([2.0 if i % 2 == 0 else -2.0 for i in range(N)])
    return out


def score(table, flips, lams, rs, lam_d):
    """Per run: rounded d, brute-force d, exact match, excess J, near-threshold flag."""
    depth0 = table[0]["depth"]
    N = len(table[0]["d"])
    index = {tuple(row["d"]): i for i, row in enumerate(table)}
    out = []
    for lam, r in zip(lams, rs):
        d = E.round_decisions(r)
        best = B.argmin_table(table, lam, lam_d)
        excess = B.objective(table[index[d]], depth0, lam, lam_d) - best["J"]
        near = any(abs(lam - f["lam_a"]) <= BAND_REL * f["lam_a"] for f in flips)
        out.append({"lam_a": float(lam), "d": d, "brute_force": best["d"], "match": d == best["d"],
                    "optimal": excess <= 1e-12, "excess_J": float(excess), "near_threshold": near,
                    "r": [float(x) for x in np.asarray(r).reshape(N)]})
    return out


def summarize(rows) -> dict:
    ex = [r["excess_J"] for r in rows if not r["optimal"]]
    return {"runs": len(rows), "match": float(np.mean([r["match"] for r in rows])),
            "optimal": float(np.mean([r["optimal"] for r in rows])),
            "mean_excess_J_when_wrong": float(np.mean(ex)) if ex else 0.0,
            "max_excess_J": float(max(ex)) if ex else 0.0,
            "outside_band": sum(not r["optimal"] and not r["near_threshold"] for r in rows)}


def run_benchmark(name, make_noise, simulator, lam_d, steps, quick):
    p = circuits.BENCHMARKS[name]()
    N = len(p.decisions)
    starts = inits(N)
    if quick:
        starts = {k: starts[k] for k in ("zero", "seed0", "plus2")}
    grid = [(BETAS[0], 0.1, 40)] if quick else list(itertools.product(BETAS, LRS, STEPS))
    lams = SWEEP_LAMS[::5] if quick else SWEEP_LAMS
    scales = (0.0, 1.0) if quick else NOISE_SCALES
    rec = {"N": N, "scales": {}, "v2_check": None}
    t_bench = time.time()
    for s in scales:
        noise = make_noise(s)
        t0 = time.time()
        table = B.schedule_table(p, noise, simulator)
        flips = B.flip_thresholds(table, lam_d)
        engine = sim.Exact(p, noise, fids=[row["fidelity"] for row in table])
        names = list(starts)
        z0s = np.concatenate([np.tile(starts[k], (len(lams), 1)) for k in names])
        res = T.train_batch(p, noise, np.tile(lams, len(names)), z0s, lam_d=lam_d, steps=steps, method="v1",
                            engine=engine)
        by_init = {k: score(table, flips, lams, res["r"][i * len(lams):(i + 1) * len(lams)], lam_d)
                   for i, k in enumerate(names)}
        hyper = []
        for beta, lr, st in grid:
            hr = T.train_batch(p, noise, lams, lam_d=lam_d, steps=st, lr=lr, beta=beta, method="v1", engine=engine)
            rows = score(table, flips, lams, hr["r"], lam_d)
            hyper.append({"beta": list(beta), "lr": lr, "steps": st, **summarize(rows),
                          "outside_band_runs": [r for r in rows if not r["optimal"] and not r["near_threshold"]]})
        rec["scales"][str(s)] = {"noise": noise_dict(noise), "flip_thresholds": flips, "runs": by_init,
                                 "summary": {k: summarize(v) for k, v in by_init.items()}, "hyper": hyper,
                                 "seconds": time.time() - t0}
        if s == 1.0:
            check_lams = V2_CHECK_LAMS[:2] if quick else V2_CHECK_LAMS
            check_steps = min(steps, V2_CHECK_STEPS)
            v1 = T.train_batch(p, noise, check_lams, lam_d=lam_d, steps=check_steps, method="v1", engine=engine)
            v2 = T.train_batch(p, noise, check_lams, lam_d=lam_d, steps=check_steps, method="v2")
            rec["v2_check"] = {"lam_a": list(check_lams), "steps": check_steps, "max_abs_r_diff": float(np.max(np.abs(v1["r"] - v2["r"]))),
                               "same_rounding": all(E.round_decisions(a) == E.round_decisions(b)
                                                    for a, b in zip(v1["r"], v2["r"]))}
    all_rows = [r for sc in rec["scales"].values() for rows in sc["runs"].values() for r in rows]
    rec["summary"] = summarize(all_rows)
    rec["summary_by_init"] = {k: summarize([r for sc in rec["scales"].values() for r in sc["runs"][k]])
                              for k in starts}
    rec["outside_band"] = [dict(r, scale=s, init=k) for s, sc in rec["scales"].items() for k, rows in sc["runs"].items()
                           for r in rows if not r["optimal"] and not r["near_threshold"]]
    rec["seconds"] = time.time() - t_bench
    return rec


def hyper_matrix(out):
    """Mean optimal fraction per (beta, lr, steps) over benchmarks and scales."""
    agg = {}
    for rec in out["benchmarks"].values():
        for sc in rec["scales"].values():
            for h in sc["hyper"]:
                agg.setdefault((tuple(h["beta"]), h["lr"], h["steps"]), []).append(h["optimal"])
    return {k: float(np.mean(v)) for k, v in agg.items()}


def plot(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(out["benchmarks"])
    init_names = list(next(iter(out["benchmarks"].values()))["summary_by_init"])
    fig = plt.figure(figsize=(13, 5.2))
    ax = fig.add_axes([0.06, 0.2, 0.42, 0.68])
    width = 0.8 / len(names)
    lowest = 1.0
    for j, name in enumerate(names):
        vals = [out["benchmarks"][name]["summary_by_init"][k]["optimal"] for k in init_names]
        lowest = min(lowest, min(vals))
        ax.plot(np.arange(len(init_names)) + (j - (len(names) - 1) / 2) * width, vals, linestyle="none",
                marker=(MARKERS * 2)[j], markersize=6, markeredgecolor="white",
                color=(SERIES + ["#7a5af5", "#c23b7a"])[j % 6], label=name)
    ax.set_xticks(np.arange(len(init_names)))
    ax.set_xticklabels(init_names, rotation=30, fontsize=8)
    ax.set_ylim(np.floor(lowest * 20) / 20 - 0.02, 1.01)
    ax.set_ylabel("fraction of runs at the brute-force optimum (unitless)")
    ax.set_xlabel("initial logits z0")
    ax.set_title("Optimal fraction by start (all lam_a, all noise scales)", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower right")
    style_axes(ax)
    hm = hyper_matrix(out)
    lo = min(hm.values())
    betas = sorted({k[0] for k in hm})
    lrs = sorted({k[1] for k in hm})
    steps = sorted({k[2] for k in hm})
    for i, beta in enumerate(betas):
        axh = fig.add_axes([0.55 + i * 0.145, 0.2, 0.12, 0.6])
        M = np.array([[hm.get((beta, lr, st), np.nan) for st in steps] for lr in lrs])
        from matplotlib.colors import ListedColormap
        axh.imshow(M, vmin=lo - 0.02, vmax=1.0, cmap=ListedColormap(SEQUENTIAL), aspect="auto")
        for a in range(len(lrs)):
            for b in range(len(steps)):
                axh.text(b, a, "%.3f" % M[a, b], ha="center", va="center", fontsize=7,
                         color="white" if M[a, b] > lo + 0.5 * (1.0 - lo) else INK)
        axh.set_xticks(range(len(steps)))
        axh.set_xticklabels([str(s) for s in steps], fontsize=7)
        axh.set_yticks(range(len(lrs)))
        axh.set_yticklabels([str(l) for l in lrs] if i == 0 else [], fontsize=7)
        axh.set_xlabel("Adam steps", fontsize=8)
        if i == 0:
            axh.set_ylabel("learning rate", fontsize=8)
        axh.set_title("β: %g → %g" % beta, fontsize=8, color=INK)
    fig.text(0.77, 0.86, "Optimal fraction by β schedule, lr, steps (z0 = 0)", ha="center", fontsize=10, color=INK)
    n = out["config"]["noise"]
    fig.text(0.5, 0.02, "Noise scales s = 0, 0.5, 1, 2 of p1 = %g, p2 = %g, p3 = 1-(1-p2)^6, t_layer = %g µs, T1 = %s µs, "
             "T2 = %s µs (s scales error rates by s, T1 and T2 by 1/s). 21 lam_a in [0.01, 0.3], lam_d = %g."
             % (n["p1"], n["p2"], n["t_layer_us"], n["T1_us"], n["T2_us"], out["config"]["lam_d"]),
             ha="center", fontsize=7.5, color=INK2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def markdown(out) -> str:
    cfg = out["config"]
    rows = []
    for name, rec in out["benchmarks"].items():
        s = rec["summary"]
        z = rec["summary_by_init"]["zero"]
        chk = rec["v2_check"]
        rows.append([name, rec["N"], s["runs"], "%.3f" % z["optimal"], "%.3f" % s["optimal"], "%.3f" % s["match"],
                     "%.4f" % s["mean_excess_J_when_wrong"], "%.4f" % s["max_excess_J"], s["outside_band"],
                     "n/a" if chk is None else "%.1e, %s" % (chk["max_abs_r_diff"], "same" if chk["same_rounding"]
                                                             else "differs")])
    txt = ["# Robustness of trained-and-rounded schedules\n\n",
           md_table(["benchmark", "N", "runs", "optimal from z0 = 0", "optimal, all starts", "exact match, all starts",
                     "mean excess J when not optimal", "max excess J", "non-optimal outside +-15% band",
                     "v2 vs v1 (max |dr|, rounding)"], rows),
           "\nRuns: %d lam_a x %d noise scales x %d starts (z0 = 0, %d seeded N(0, 1) starts, all +2, all -2, "
           "alternating +-2), %d Adam steps, lr 0.1, beta 2 -> 20, lam_d = %g. \"Optimal\" counts ties with the brute-force "
           "argmin; \"exact match\" requires the same d.\n\n" % (len(SWEEP_LAMS), len(NOISE_SCALES), 9, len(SEEDS),
                                                                cfg["steps"], cfg["lam_d"])]
    hm = hyper_matrix(out)
    hrows = [["%g -> %g" % k[0], k[1], k[2], "%.3f" % v] for k, v in sorted(hm.items())]
    txt.append("## Hyperparameter grid (z0 = 0, optimal fraction over all benchmarks, scales and lam_a)\n\n")
    txt.append(md_table(["beta schedule", "learning rate", "steps", "optimal fraction"], hrows))
    txt.append("\n## Non-optimal runs outside the +-15% band (default hyperparameters)\n\n")
    bad = [(name, r) for name, rec in out["benchmarks"].items() for r in rec["outside_band"]]
    if not bad:
        txt.append("None.\n")
    else:
        txt.append(md_table(["benchmark", "s", "start", "lam_a", "trained d", "brute-force d", "excess J"],
                            [[n, r["scale"], r["init"], "%.4f" % r["lam_a"], "".join(map(str, r["d"])),
                              "".join(map(str, r["brute_force"])), "%.4f" % r["excess_J"]] for n, r in bad]))
    return "".join(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--lam-d", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", default="robustness")
    args = ap.parse_args()
    steps = 40 if args.quick else args.steps
    make_noise, simulator, label = get_backend("a")
    names = ("toy", "bench2") if args.quick else BENCHMARKS
    out = {"config": {"script": "experiments/robustness.py", "quick": args.quick, "lam_d": args.lam_d, "steps": steps,
                      "lams": list(SWEEP_LAMS), "band_rel": BAND_REL, "seeds": list(SEEDS), "betas": BETAS,
                      "lrs": LRS, "grid_steps": STEPS, "backend": label, "noise": noise_dict(make_noise(1.0)),
                      "git": git_rev()},
           "benchmarks": {}}
    t0 = time.time()
    for name in names:
        out["benchmarks"][name] = run_benchmark(name, make_noise, simulator, args.lam_d, steps, args.quick)
        s = out["benchmarks"][name]["summary"]
        print("%s: optimal %.3f, match %.3f, outside band %d (%.0fs)" % (name, s["optimal"], s["match"],
                                                                          s["outside_band"],
                                                                          out["benchmarks"][name]["seconds"]),
              flush=True)
    out["seconds"] = time.time() - t0
    write_json(args.out, out)
    (RESULTS / ("%s.md" % args.out)).write_text(markdown(out), encoding="utf-8")
    FIGURES.mkdir(exist_ok=True)
    plot(out, FIGURES / ("%s.png" % args.out))
    print(markdown(out))
    print("done in %.1fs" % out["seconds"])


if __name__ == "__main__":
    main()
