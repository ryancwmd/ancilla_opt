"""Runtime scaling: v2 training, v1 training and brute force against N.

    uv run python experiments/scaling.py [--quick] [--steps 300] [--scale 1] [--lam-a 0.1]

For each family (chain: non-overlapping gaps; overlap: groups of 3-5 overlapping
gaps, plus any --large circuits from circuits.LARGE_BENCHMARKS) and each N, times one v2
training run, one v1 training run (2^N schedule fidelities plus training) where
N <= --exact-max, and brute force (baselines.schedule_table over all 2^N
schedules, then the argmin) where N <= --brute-max. Every time is wall-clock and
includes compilation. Brute force runs before v1, so v1 reuses its compiled layer
kernels. results/<out>.json is rewritten after every circuit; results/<out>.md and
figures/<out>.png are written at the end.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from common import (FIGURES, INK, INK2, MARKERS, RESULTS, SERIES, circuits, get_backend, git_rev, md_table,
                    noise_dict, style_axes, write_json)

import baselines as B
import evaluate as E
import sim
import train as T

FULL_N = {"chain": (2, 4, 6, 8, 10, 12, 14, 16, 20), "overlap": (3, 5, 8)}
QUICK_N = {"chain": (2, 4), "overlap": (3,)}


def build(family: str, n):
    if isinstance(n, str):
        return circuits.LARGE_BENCHMARKS[n]()
    if family == "chain":
        return circuits.chain(circuits.chain_pattern(n), "chain%d" % n)
    return circuits.overlap(circuits.overlap_blocks(n))


def clear_caches():
    sim._schedule_fidelities.cache_clear()
    sim.plan.cache_clear()


def run_one(p, noise, lam_a, lam_d, steps, exact_max, brute_max, simulator) -> dict:
    N = len(p.decisions)
    clear_caches()
    rec = {"problem": p.name, "N": N, "n_qubits": p.n_qubits, "active_qubits": sim.space(p).m,
           "gates": len(p.gates), "plan": sim.plan(p).summary()}
    t0 = time.time()
    res = T.train(p, noise, lam_a, lam_d=lam_d, steps=steps, method="v2", out=False)
    rec["v2_seconds"] = time.time() - t0
    rec["v2_d"] = E.round_decisions(res.r)
    if N <= brute_max:
        t0 = time.time()
        table = B.schedule_table(p, noise, simulator, max_decisions=brute_max)
        rec["brute_d"] = B.argmin_table(table, lam_a, lam_d)["d"]
        rec["brute_seconds"] = time.time() - t0
        rec["brute_split"] = sim.fidelity_split(p) is not None
        rec["v2_matches_brute"] = rec["v2_d"] == rec["brute_d"]
        del table
        clear_caches()
    if N <= exact_max:
        t0 = time.time()
        res = T.train(p, noise, lam_a, lam_d=lam_d, steps=steps, method="v1", out=False)
        rec["v1_seconds"] = time.time() - t0
        rec["v1_d"] = E.round_decisions(res.r)
    return rec


def plot(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = list(out["runs"])
    fig, axes = plt.subplots(1, len(fams), figsize=(6.2 * len(fams), 4.8), squeeze=False, sharey=True)
    series = [("v2_seconds", "v2 gap-local training"), ("v1_seconds", "v1 exact training (2^N schedules)"),
              ("brute_seconds", "brute force (2^N schedules)")]
    for ax, fam in zip(axes[0], fams):
        runs = out["runs"][fam]
        for k, (key, label) in enumerate(series):
            pts = [(r["N"], r[key]) for r in runs if key in r]
            if pts:
                x, y = zip(*pts)
                ax.plot(x, y, color=SERIES[k], marker=MARKERS[k], linewidth=2, markersize=6,
                        markeredgecolor="white", label=label)
        for r in runs:
            if "brute_seconds" in r and not r["brute_split"]:
                ax.annotate("one schedule\nat a time", (r["N"], r["brute_seconds"]), xytext=(-8, 0),
                            textcoords="offset points", ha="right", va="center", fontsize=7, color=INK2)
            ax.annotate("g%d" % r["plan"]["largest_group"], (r["N"], r["v2_seconds"]), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=7, color=INK2)
        ax.set_yscale("log")
        ax.set_xticks([r["N"] for r in runs])
        ax.set_xlabel("N, number of decisions")
        ax.set_title("%s family" % fam, color=INK, fontsize=11)
        style_axes(ax)
    axes[0, 0].set_ylabel("wall time per run, seconds (log scale)")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    cfg = out["config"]
    n = cfg["noise"]
    fig.suptitle("Runtime against N: one training run (%d Adam steps) vs brute force" % cfg["steps"],
                 color=INK, fontsize=12)
    fig.text(0.5, 0.01, "Noise s = %g: p1 = %g, p2 = %g, p3 = 1-(1-p2)^6, t_layer = %g µs, T1 = %s µs, T2 = %s µs. "
             "lam_a = %g, lam_d = %g.\ngK = largest v2 group. Brute force scores all 2^N schedules "
             "(meet in the middle where states fit). Times include compilation; CPU."
             % (cfg["scale"], n["p1"], n["p2"], n["t_layer_us"], n["T1_us"], n["T2_us"], cfg["lam_a"], cfg["lam_d"]),
             ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def markdown(out) -> str:
    rows = []
    for fam, runs in out["runs"].items():
        for r in runs:
            f = lambda k: "%.1f" % r[k] if k in r else "n/a"
            rows.append([fam, r["problem"], r["N"], r["active_qubits"], r["plan"]["largest_group"],
                         r["plan"]["branches_per_eval"], f("v2_seconds"), f("v1_seconds"), f("brute_seconds"),
                         {True: "yes", False: "no"}.get(r.get("v2_matches_brute"), "n/a")])
    cfg = out["config"]
    return ("# Runtime scaling\n\n" + md_table(
        ["family", "problem", "N", "active qubits", "largest v2 group", "v2 branches per evaluation",
         "v2 train (s)", "v1 train (s)", "brute force (s)", "v2 = brute force"], rows) +
        "\nOne training run of %d Adam steps at noise scale s = %g, lam_a = %g, lam_d = %g; wall-clock seconds "
        "including compilation. v1 runs only for N <= %d and brute force for N <= %d. Brute force runs before v1, "
        "so v1 reuses compiled kernels. Git %s.\n" % (cfg["steps"], cfg["scale"], cfg["lam_a"], cfg["lam_d"],
                                                     cfg["exact_max"], cfg["brute_max"], cfg["git"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--lam-a", type=float, default=0.1)
    ap.add_argument("--lam-d", type=float, default=0.01)
    ap.add_argument("--exact-max", type=int, default=12)
    ap.add_argument("--brute-max", type=int, default=20)
    ap.add_argument("--large", nargs="*", default=[], choices=sorted(circuits.LARGE_BENCHMARKS),
                    help="circuits.LARGE_BENCHMARKS names added to their family")
    ap.add_argument("--out", default="scaling")
    ap.add_argument("--replot", action="store_true", help="redraw the figure from results/<out>.json")
    args = ap.parse_args()
    if args.replot:
        plot(json.loads((RESULTS / ("%s.json" % args.out)).read_text(encoding="utf-8")),
             FIGURES / ("%s.png" % args.out))
        return
    steps = 30 if args.quick else args.steps
    sizes = {fam: ns + tuple(n for n in args.large if n.startswith(fam))
             for fam, ns in (QUICK_N if args.quick else FULL_N).items()}
    make_noise, simulator, label = get_backend("a")
    noise = make_noise(args.scale)
    out = {"config": {"script": "experiments/scaling.py", "steps": steps, "scale": args.scale, "lam_a": args.lam_a,
                      "lam_d": args.lam_d, "exact_max": args.exact_max, "brute_max": args.brute_max, "backend": label, "noise": noise_dict(noise),
                      "quick": args.quick, "git": git_rev()},
           "runs": {}}
    t_start = time.time()
    for fam, ns in sizes.items():
        out["runs"][fam] = []
        seen = set()
        for n in ns:
            p = build(fam, n)
            if len(p.decisions) in seen:
                continue
            seen.add(len(p.decisions))
            rec = run_one(p, noise, args.lam_a, args.lam_d, steps, args.exact_max, args.brute_max, simulator)
            out["runs"][fam].append(rec)
            print("%s N=%d: v2 %.1fs, v1 %s, brute %s, groups %s" % (
                p.name, rec["N"], rec["v2_seconds"], "%.1fs" % rec["v1_seconds"] if "v1_seconds" in rec else "n/a",
                "%.1fs" % rec["brute_seconds"] if "brute_seconds" in rec else "n/a", rec["plan"]["groups"]),
                flush=True)
            out["seconds"] = time.time() - t_start
            write_json(args.out, out)
    (RESULTS / ("%s.md" % args.out)).write_text(markdown(out), encoding="utf-8")
    FIGURES.mkdir(exist_ok=True)
    plot(out, FIGURES / ("%s.png" % args.out))
    print(markdown(out))
    print("done in %.1fs" % out["seconds"])


if __name__ == "__main__":
    main()
