"""Solution quality and robustness of trained-and-rounded schedules.

    uv run python experiments/robustness.py [--quick] [--lam-d 0.01] [--fidelity-loss=-logF|1-F]

On every benchmark with N <= 12, at every noise scale and every lam_a of the
integration sweep, trains from z = 0, from 5 seeded random starts
(z0 ~ N(0, 1)) and from 3 fixed non-zero starts (all +2, all -2, alternating),
then varies the beta schedule, learning rate and step count on a 3 x 3 x 3 grid
(from z = 0). Each trained r becomes a schedule two ways: search.decode (the
default: rounding plus Bernoulli(r) samples, then single-flip local search) and
plain rounding at 0.5, reported for comparison. Both are compared with brute
force: exact match, and the excess objective J(schedule) - J(optimal).
Mismatches more than 15% away from every brute-force flip threshold are listed,
decode is swept over its sample count K, and every rounding miss that frees more
gaps than brute force is checked against the surrogate loss at the two discrete
schedules (SmoothMax at the final beta, the true max, and the additive depth term).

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

from common import (FIGURES, INK, INK2, LOSS_TEXT, MARKERS, NOISE_SCALES, RESULTS, SEQUENTIAL, SERIES,
                    add_loss_argument, circuits, get_backend, git_rev, md_table, noise_dict, style_axes, sweep_lams,
                    write_json)

import baselines as B
import evaluate as E
import loss as L
import search as S
import sim
import train as T

BAND_REL = 0.15
SEEDS = (0, 1, 2, 3, 4)
BETAS = ((2.0, 20.0), (1.0, 10.0), (5.0, 50.0))
LRS = (0.03, 0.1, 0.3)
STEPS = (100, 300, 1000)
BENCHMARKS = ("toy", "bench2", "chain6", "chain10", "overlap8", "overlap9")
V2_CHECK_LAMS = (0.02, 0.08, 0.3)
V2_CHECK_STEPS = 60
K_GRID = (0, 1, 4, 16, 64)
HIGH_BETA = (5.0, 50.0)
QUICK_STARTS = ("zero", "seed0", "plus2")
QUICK_SCALES = (0.0, 1.0)


def inits(N: int) -> dict:
    out = {"zero": np.zeros(N)}
    for s in SEEDS:
        out["seed%d" % s] = T.initial_logits(N, seed=s, init_std=1.0)
    out["plus2"] = np.full(N, 2.0)
    out["minus2"] = np.full(N, -2.0)
    out["alt2"] = np.array([2.0 if i % 2 == 0 else -2.0 for i in range(N)])
    return out


def score(p, noise, store, table, flips, lams, rs, lam_d, fidelity_loss, samples=S.DEFAULT_SAMPLES):
    """Per run: rounded d and decoded d against brute force (match, excess J), decode's exact
    evaluations, and the near-threshold flag."""
    depth0 = table[0]["depth"]
    N = len(table[0]["d"])
    index = {tuple(row["d"]): i for i, row in enumerate(table)}
    out = []
    for lam, r in zip(lams, rs):
        d = E.round_decisions(r)
        best = B.argmin_table(table, lam, lam_d, fidelity_loss)
        excess = B.objective(table[index[d]], depth0, lam, lam_d, fidelity_loss) - best["J"]
        dec = S.decode(p, r, noise, lam, lam_d, samples=samples, store=store, fidelity_loss=fidelity_loss)
        dec_excess = dec.J - best["J"]
        near = any(abs(lam - f["lam_a"]) <= BAND_REL * f["lam_a"] for f in flips)
        out.append({"lam_a": float(lam), "d": d, "brute_force": best["d"], "match": d == best["d"],
                    "optimal": excess <= 1e-12, "excess_J": float(excess), "near_threshold": near,
                    "decoded_d": dec.d, "decode_match": dec.d == best["d"], "decode_optimal": dec_excess <= 1e-12,
                    "decode_excess_J": float(dec_excess), "decode_evaluations": dec.evaluations,
                    "rounding_miss": None if excess <= 1e-12 else miss_type(
                        d, best["d"], table[index[d]]["peak_ancillas"], best["row"]["peak_ancillas"]),
                    "decode_miss": None if dec_excess <= 1e-12 else miss_type(
                        dec.d, best["d"], table[index[dec.d]]["peak_ancillas"], best["row"]["peak_ancillas"]),
                    "r": [float(x) for x in np.asarray(r).reshape(N)]})
    return out


MISS_TYPES = ("joint_peak", "single_flip_peak", "same_peak")


def miss_type(d, bf, peak_d, peak_bf) -> str:
    """How a local optimum misses brute force. "joint_peak": brute force has a lower peak and differs in two or
    more decisions, so lowering the peak needs several gaps freed together and no single flip reaches it;
    "single_flip_peak": a lower peak one flip away that does not pay off alone; "same_peak": the same peak,
    with a different fidelity or depth trade-off."""
    if peak_bf < peak_d:
        return "joint_peak" if sum(a != b for a, b in zip(d, bf)) >= 2 else "single_flip_peak"
    return "same_peak"


def summarize(rows) -> dict:
    ex = [r["excess_J"] for r in rows if not r["optimal"]]
    dex = [r["decode_excess_J"] for r in rows if not r["decode_optimal"]]
    ev = [r["decode_evaluations"] for r in rows]
    return {"runs": len(rows), "match": float(np.mean([r["match"] for r in rows])),
            "optimal": float(np.mean([r["optimal"] for r in rows])),
            "mean_excess_J": float(np.mean([r["excess_J"] for r in rows])),
            "mean_excess_J_when_wrong": float(np.mean(ex)) if ex else 0.0,
            "max_excess_J": float(max(ex)) if ex else 0.0,
            "outside_band": sum(not r["optimal"] and not r["near_threshold"] for r in rows),
            "decode_optimal": float(np.mean([r["decode_optimal"] for r in rows])),
            "decode_match": float(np.mean([r["decode_match"] for r in rows])),
            "decode_mean_excess_J": float(np.mean([r["decode_excess_J"] for r in rows])),
            "decode_max_excess_J": float(max(dex)) if dex else 0.0,
            "decode_outside_band": sum(not r["decode_optimal"] and not r["near_threshold"] for r in rows),
            "rounding_miss_types": {t: sum(r["rounding_miss"] == t for r in rows) for t in MISS_TYPES},
            "decode_miss_types": {t: sum(r["decode_miss"] == t for r in rows) for t in MISS_TYPES},
            "decode_mean_evaluations": float(np.mean(ev)), "decode_max_evaluations": int(max(ev))}


def k_sweep(p, noise, store, table, lams, rs, lam_d, fidelity_loss) -> list[dict]:
    """Optimal fraction and exact evaluations of decode against its sample count K."""
    out = []
    for k in K_GRID:
        opt, ev = [], []
        for lam, r in zip(lams, rs):
            res = S.decode(p, r, noise, lam, lam_d, samples=k, store=store, fidelity_loss=fidelity_loss)
            opt.append(res.J - B.argmin_table(table, lam, lam_d, fidelity_loss)["J"] <= 1e-12)
            ev.append(res.evaluations)
        out.append({"samples": k, "optimal": int(sum(opt)), "runs": len(opt), "mean_evaluations": float(np.mean(ev)),
                    "max_evaluations": int(max(ev))})
    return out


def surrogate(data, F, d, lam_a, lam_d, beta, fidelity_loss, true_depth=None, depth0=None):
    """The training loss at a discrete schedule d: the fidelity term + lam_a * SmoothMax_beta(x(d)) + lam_d * sum_i d_i
    Delta_i; beta = inf uses the true max, and true_depth replaces the additive depth term by the exact one."""
    x = np.asarray(data.base) + np.asarray(data.G) @ np.asarray(d, dtype=float)
    peak = float(np.max(x)) if np.isinf(beta) else float(L.smooth_max(x, beta))
    depth = (true_depth - depth0) if true_depth is not None else float(np.asarray(data.delta) @ np.asarray(d))
    return B.fidelity_term(F, fidelity_loss) + lam_a * peak + lam_d * depth


def miss_kind(d, bf) -> str:
    """"more": frees a strict superset of brute force's gaps; "fewer": a strict subset; else "other"."""
    if all(a >= b for a, b in zip(d, bf)):
        return "more"
    if all(a <= b for a, b in zip(d, bf)):
        return "fewer"
    return "other"


def diagnose(p, table, runs_by_init, hyper_runs, lam_d, beta_final, fidelity_loss) -> list[dict]:
    """Every rounding miss that frees more gaps than brute force: does the surrogate loss at the two discrete
    schedules prefer the miss at the final beta, at beta = inf, and with the exact depth; does decode fix it;
    is the same lam_a optimal from z0 = 0 under the beta 5 -> 50 schedule (300 steps, lr 0.1)."""
    data = L.make_loss_data(p)
    index = {tuple(row["d"]): row for row in table}
    depth0 = table[0]["depth"]
    out = []
    for init, rows in runs_by_init.items():
        for r in rows:
            if r["optimal"] or miss_kind(r["d"], r["brute_force"]) != "more":
                continue
            a, b = index[tuple(r["d"])], index[tuple(r["brute_force"])]
            pref = {}
            for label, beta, exact in (("final_beta", beta_final, False), ("true_max", np.inf, False),
                                       ("true_max_true_depth", np.inf, True)):
                la = surrogate(data, a["fidelity"], r["d"], r["lam_a"], lam_d, beta, fidelity_loss,
                               a["depth"] if exact else None, depth0)
                lb = surrogate(data, b["fidelity"], r["brute_force"], r["lam_a"], lam_d, beta, fidelity_loss,
                               b["depth"] if exact else None, depth0)
                pref[label] = float(la - lb)
            high = hyper_runs.get(r["lam_a"])
            out.append({"init": init, "lam_a": r["lam_a"], "d": r["d"], "brute_force": r["brute_force"],
                        "excess_J": r["excess_J"], "surrogate_gap": pref, "decode_optimal": r["decode_optimal"],
                        "high_beta_optimal": None if high is None else high["optimal"]})
    return out


def run_benchmark(name, make_noise, simulator, lam_d, steps, quick, fidelity_loss):
    p = circuits.BENCHMARKS[name]()
    N = len(p.decisions)
    starts = inits(N)
    if quick:
        starts = {k: starts[k] for k in QUICK_STARTS}
    grid = [(BETAS[0], 0.1, 40)] if quick else list(itertools.product(BETAS, LRS, STEPS))
    lams = sweep_lams(fidelity_loss)[::5 if quick else 1]
    scales = QUICK_SCALES if quick else NOISE_SCALES
    rec = {"N": N, "scales": {}, "v2_check": None}
    t_bench = time.time()
    for s in scales:
        noise = make_noise(s)
        t0 = time.time()
        table = B.schedule_table(p, noise, simulator)
        flips = B.flip_thresholds(table, lam_d, fidelity_loss)
        engine = sim.Exact(p, noise, fids=[row["fidelity"] for row in table])
        store = S.FidelityStore(p, noise, simulator, table=table)
        names = list(starts)
        z0s = np.concatenate([np.tile(starts[k], (len(lams), 1)) for k in names])
        res = T.train_batch(p, noise, np.tile(lams, len(names)), z0s, lam_d=lam_d, steps=steps, method="v1",
                            engine=engine, fidelity_loss=fidelity_loss)
        by_init = {k: score(p, noise, store, table, flips, lams, res["r"][i * len(lams):(i + 1) * len(lams)], lam_d,
                            fidelity_loss)
                   for i, k in enumerate(names)}
        hyper, high_beta = [], {}
        for beta, lr, st in grid:
            hr = T.train_batch(p, noise, lams, lam_d=lam_d, steps=st, lr=lr, beta=beta, method="v1", engine=engine,
                               fidelity_loss=fidelity_loss)
            rows = score(p, noise, store, table, flips, lams, hr["r"], lam_d, fidelity_loss)
            hyper.append({"beta": list(beta), "lr": lr, "steps": st, **summarize(rows),
                          "outside_band_runs": [r for r in rows if not r["optimal"] and not r["near_threshold"]]})
            if (beta, lr, st) == (HIGH_BETA, 0.1, 300):
                high_beta = {r["lam_a"]: r for r in rows}
        rec["scales"][str(s)] = {"noise": noise_dict(noise), "flip_thresholds": flips, "runs": by_init,
                                 "summary": {k: summarize(v) for k, v in by_init.items()},
                                 "all_starts": summarize([r for v in by_init.values() for r in v]),
                                 "k_sweep": k_sweep(p, noise, store, table, np.tile(lams, len(names)), res["r"],
                                                    lam_d, fidelity_loss),
                                 "more_misses": diagnose(p, table, by_init, high_beta, lam_d, BETAS[0][1],
                                                         fidelity_loss),
                                 "hyper": hyper, "seconds": time.time() - t0}
        if s == 1.0:
            check_lams = V2_CHECK_LAMS[:2] if quick else V2_CHECK_LAMS
            check_steps = min(steps, V2_CHECK_STEPS)
            v1 = T.train_batch(p, noise, check_lams, lam_d=lam_d, steps=check_steps, method="v1", engine=engine,
                               fidelity_loss=fidelity_loss)
            v2 = T.train_batch(p, noise, check_lams, lam_d=lam_d, steps=check_steps, method="v2",
                               fidelity_loss=fidelity_loss)
            rec["v2_check"] = {"lam_a": list(check_lams), "steps": check_steps, "max_abs_r_diff": float(np.max(np.abs(v1["r"] - v2["r"]))),
                               "same_rounding": all(E.round_decisions(a) == E.round_decisions(b)
                                                    for a, b in zip(v1["r"], v2["r"]))}
    all_rows = [r for sc in rec["scales"].values() for rows in sc["runs"].values() for r in rows]
    rec["summary"] = summarize(all_rows)
    rec["summary_by_init"] = {k: summarize([r for sc in rec["scales"].values() for r in sc["runs"][k]])
                              for k in starts}
    rec["outside_band"] = [dict(r, scale=s, init=k) for s, sc in rec["scales"].items() for k, rows in sc["runs"].items()
                           for r in rows if not r["optimal"] and not r["near_threshold"]]
    rec["decode_outside_band"] = [dict(r, scale=s, init=k) for s, sc in rec["scales"].items()
                                  for k, rows in sc["runs"].items() for r in rows
                                  if not r["decode_optimal"] and not r["near_threshold"]]
    rec["seconds"] = time.time() - t_bench
    return rec


def hyper_matrix(out, key="optimal"):
    """Mean optimal fraction per (beta, lr, steps) over benchmarks and scales."""
    agg = {}
    for rec in out["benchmarks"].values():
        for sc in rec["scales"].values():
            for h in sc["hyper"]:
                agg.setdefault((tuple(h["beta"]), h["lr"], h["steps"]), []).append(h[key])
    return {k: float(np.mean(v)) for k, v in agg.items()}


def plot(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(out["benchmarks"])
    scales = list(next(iter(out["benchmarks"].values()))["scales"])
    fig = plt.figure(figsize=(13, 5.2))
    ax = fig.add_axes([0.06, 0.2, 0.42, 0.68])
    width = 0.8 / len(scales)
    lowest = 1.0
    for k, s in enumerate(scales):
        x = np.arange(len(names)) + (k - (len(scales) - 1) / 2) * width
        rnd = [out["benchmarks"][n]["scales"][s]["all_starts"]["optimal"] for n in names]
        dec = [out["benchmarks"][n]["scales"][s]["all_starts"]["decode_optimal"] for n in names]
        lowest = min(lowest, min(rnd))
        ax.vlines(x, rnd, dec, color=SERIES[k], linewidth=1)
        ax.plot(x, rnd, linestyle="none", marker=MARKERS[k], markersize=6, markerfacecolor="white",
                markeredgecolor=SERIES[k])
        ax.plot(x, dec, linestyle="none", marker=MARKERS[k], markersize=6, color=SERIES[k],
                markeredgecolor="white", label="noiseless" if float(s) == 0 else "s = %g" % float(s))
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(np.floor(lowest * 20) / 20 - 0.02, 1.01)
    ax.set_ylabel("fraction of runs at the brute-force optimum (unitless)")
    ax.set_xlabel("benchmark")
    ax.set_title("Optimal fraction, all starts and lam_a: rounding (open) vs decode, K = %d (filled)"
                 % out["config"]["decode_samples"], color=INK, fontsize=9)
    ax.legend(frameon=False, fontsize=7, ncol=4, loc="lower left")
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
    fig.text(0.77, 0.86, "Rounding: optimal fraction by β schedule, lr, steps (z0 = 0)", ha="center", fontsize=10, color=INK)
    n = out["config"]["noise"]
    fig.text(0.5, 0.02, "Noise scales s = 0, 0.5, 1, 2 of p1 = %g, p2 = %g, p3 = 1-(1-p2)^6, t_layer = %g µs, T1 = %s µs, "
             "T2 = %s µs (s scales error rates by s, T1 and T2 by 1/s). 21 lam_a in [%g, %g], lam_d = %g, fidelity loss %s."
             % (n["p1"], n["p2"], n["t_layer_us"], n["T1_us"], n["T2_us"], out["config"]["lams"][0],
                out["config"]["lams"][-1], out["config"]["lam_d"], LOSS_TEXT[out["config"]["fidelity_loss"]]),
             ha="center", fontsize=7.5, color=INK2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def bits(d) -> str:
    return "".join(map(str, d))


def markdown(out) -> str:
    cfg = out["config"]
    K = cfg["decode_samples"]
    rows = []
    for name, rec in out["benchmarks"].items():
        s = rec["summary"]
        z = rec["summary_by_init"]["zero"]
        chk = rec["v2_check"]
        rows.append([name, rec["N"], s["runs"], "%.3f" % z["optimal"], "%.3f" % s["optimal"],
                     "%.3f" % z["decode_optimal"], "%.3f" % s["decode_optimal"], "%.4f" % s["max_excess_J"],
                     "%.4f" % s["decode_max_excess_J"], s["outside_band"], s["decode_outside_band"],
                     "%.1f / %d" % (s["decode_mean_evaluations"], s["decode_max_evaluations"]), 2 ** rec["N"],
                     "n/a" if chk is None else "%.1e, %s" % (chk["max_abs_r_diff"], "same" if chk["same_rounding"]
                                                             else "differs")])
    txt = ["# Robustness of trained schedules: rounding vs decode\n\n",
           md_table(["benchmark", "N", "runs", "rounding optimal, z0 = 0", "rounding optimal, all starts",
                     "decode optimal, z0 = 0", "decode optimal, all starts", "rounding max excess J",
                     "decode max excess J", "rounding misses outside +-15% band", "decode misses outside band",
                     "decode exact evaluations (mean / max)", "brute force evaluations (2^N)",
                     "v2 vs v1 (max |dr|, rounding)"], rows),
           "\nRuns: %d lam_a x %d noise scales x %d starts (z0 = 0, %d seeded N(0, 1) starts, all +2, all -2, "
           "alternating +-2), %d Adam steps, lr 0.1, beta 2 -> 20, lam_d = %g, fidelity loss %s. \"Optimal\" counts ties with the "
           "brute-force argmin. decode = search.decode with K = %d Bernoulli(r) samples (seed 0), then single-flip "
           "local search from the rounded d and from the best sample; its evaluations are distinct schedules scored exactly.\n\n"
           % (len(cfg["lams"]), len(cfg["scales"]), len(cfg["starts"]), len(SEEDS), cfg["steps"], cfg["lam_d"],
              LOSS_TEXT[cfg["fidelity_loss"]], K)]
    txt.append("## Per noise scale (all starts)\n\n")
    srows = []
    for name, rec in out["benchmarks"].items():
        for s, sc in rec["scales"].items():
            a = sc["all_starts"]
            srows.append([name, s, a["runs"], "%.3f" % a["optimal"], "%.3f" % a["decode_optimal"],
                          "%.4f" % a["mean_excess_J"], "%.4f" % a["decode_mean_excess_J"],
                          "%.4f" % a["max_excess_J"], "%.4f" % a["decode_max_excess_J"],
                          "%.1f" % a["decode_mean_evaluations"], a["decode_max_evaluations"]])
    txt.append(md_table(["benchmark", "s", "runs", "rounding optimal", "decode optimal", "rounding mean excess J",
                         "decode mean excess J", "rounding max excess J", "decode max excess J",
                         "decode mean evaluations", "decode max evaluations"], srows))
    txt.append("\n## Miss types (all starts, all scales, default hyperparameters)\n\n")
    mrows = []
    for name, rec in out["benchmarks"].items():
        s = rec["summary"]
        mrows.append([name, s["runs"]] + [s["rounding_miss_types"][t] for t in MISS_TYPES]
                     + [s["decode_miss_types"][t] for t in MISS_TYPES])
    txt.append(md_table(["benchmark", "runs"] + ["rounding: %s" % t for t in MISS_TYPES]
                        + ["decode: %s" % t for t in MISS_TYPES], mrows))
    txt.append("\njoint_peak: brute force has a lower peak and differs in two or more decisions, so lowering the peak "
               "needs several gaps freed together and no single flip reaches it. single_flip_peak: the lower peak is "
               "one flip away. same_peak: equal peak, a different fidelity or depth trade-off.\n")
    txt.append("\n## decode against its sample count K (all starts, all scales)\n\n")
    krows = []
    for name, rec in out["benchmarks"].items():
        for i, k in enumerate(K_GRID):
            ks = [sc["k_sweep"][i] for sc in rec["scales"].values()]
            krows.append([name, k, "%.4f" % (sum(x["optimal"] for x in ks) / sum(x["runs"] for x in ks)),
                          "%.1f" % np.mean([x["mean_evaluations"] for x in ks]),
                          max(x["max_evaluations"] for x in ks)])
    txt.append(md_table(["benchmark", "K", "decode optimal", "mean evaluations", "max evaluations"], krows))
    txt.append("\nK = 0 is rounding followed by local search alone.\n")
    txt.append("\n## Rounding misses that free more gaps than brute force\n\n")
    more = [(name, s, m) for name, rec in out["benchmarks"].items() for s, sc in rec["scales"].items()
            for m in sc["more_misses"]]
    if not more:
        txt.append("None.\n")
    else:
        def sign(x):
            return "miss" if x < -1e-12 else ("tie" if abs(x) <= 1e-12 else "optimum")
        txt.append(md_table(["benchmark", "s", "start", "lam_a", "rounded d", "brute-force d", "excess J",
                             "surrogate prefers, final beta", "surrogate prefers, true max",
                             "surrogate prefers, true max and depth", "decode optimal", "beta 5 -> 50 optimal (z0 = 0)"],
                            [[n, s, m["init"], "%.4f" % m["lam_a"], bits(m["d"]), bits(m["brute_force"]),
                              "%.4f" % m["excess_J"], sign(m["surrogate_gap"]["final_beta"]),
                              sign(m["surrogate_gap"]["true_max"]), sign(m["surrogate_gap"]["true_max_true_depth"]),
                              m["decode_optimal"], "n/a" if m["high_beta_optimal"] is None else m["high_beta_optimal"]]
                             for n, s, m in more]))
        txt.append("\n\"Surrogate prefers\" compares the training loss evaluated at the two discrete schedules: "
                   "fidelity term + lam_a * SmoothMax_beta(x(d)) + lam_d * sum_i d_i Delta_i, at beta = 20, with the true "
                   "max, and with the true max and the exact depth (which then equals J).\n")
    hm = hyper_matrix(out)
    hd = hyper_matrix(out, "decode_optimal")
    hrows = [["%g -> %g" % k[0], k[1], k[2], "%.3f" % v, "%.3f" % hd[k]] for k, v in sorted(hm.items())]
    txt.append("\n## Hyperparameter grid (z0 = 0, optimal fraction over all benchmarks, scales and lam_a)\n\n")
    txt.append(md_table(["beta schedule", "learning rate", "steps", "rounding optimal", "decode optimal"], hrows))
    for title, key, dkey, ekey in (("rounding", "outside_band", "d", "excess_J"),
                                   ("decode", "decode_outside_band", "decoded_d", "decode_excess_J")):
        txt.append("\n## Non-optimal %s runs outside the +-15%% band (default hyperparameters)\n\n" % title)
        bad = [(name, r) for name, rec in out["benchmarks"].items() for r in rec[key]]
        if not bad:
            txt.append("None.\n")
        else:
            txt.append(md_table(["benchmark", "s", "start", "lam_a", "%s d" % title, "brute-force d", "excess J"],
                                [[n, r["scale"], r["init"], "%.4f" % r["lam_a"], bits(r[dkey]),
                                  bits(r["brute_force"]), "%.4f" % r[ekey]] for n, r in bad]))
    return "".join(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--lam-d", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=300)
    add_loss_argument(ap)
    ap.add_argument("--out", default="robustness")
    args = ap.parse_args()
    steps = 40 if args.quick else args.steps
    make_noise, simulator, label = get_backend("a")
    names = ("toy", "bench2") if args.quick else BENCHMARKS
    out = {"config": {"script": "experiments/robustness.py", "quick": args.quick, "lam_d": args.lam_d, "steps": steps,
                      "fidelity_loss": args.fidelity_loss,
                      "lams": list(sweep_lams(args.fidelity_loss)[::5 if args.quick else 1]), "band_rel": BAND_REL, "seeds": list(SEEDS), "betas": BETAS,
                      "lrs": LRS, "grid_steps": STEPS, "backend": label, "noise": noise_dict(make_noise(1.0)),
                      "scales": list(QUICK_SCALES if args.quick else NOISE_SCALES),
                      "starts": list(QUICK_STARTS if args.quick else inits(1)),
                      "decode_samples": S.DEFAULT_SAMPLES, "k_grid": K_GRID, "git": git_rev()},
           "benchmarks": {}}
    t0 = time.time()
    for name in names:
        out["benchmarks"][name] = run_benchmark(name, make_noise, simulator, args.lam_d, steps, args.quick,
                                                args.fidelity_loss)
        s = out["benchmarks"][name]["summary"]
        print("%s: rounding optimal %.3f, decode optimal %.3f, outside band %d / %d (%.0fs)"
              % (name, s["optimal"], s["decode_optimal"], s["outside_band"], s["decode_outside_band"],
                 out["benchmarks"][name]["seconds"]), flush=True)
    out["seconds"] = time.time() - t0
    write_json(args.out, out)
    (RESULTS / ("%s.md" % args.out)).write_text(markdown(out), encoding="utf-8")
    FIGURES.mkdir(exist_ok=True)
    plot(out, FIGURES / ("%s.png" % args.out))
    print(markdown(out))
    print("done in %.1fs" % out["seconds"])


if __name__ == "__main__":
    main()
