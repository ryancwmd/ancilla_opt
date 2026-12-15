"""Study A: gate error and idle decay varied independently.

    uv run python experiments/noise_axes.py [--quick]

For every benchmark and every point of a (gate-error scale) x (idle-decay
scale) grid: exact flip points and the brute-force schedule at the lowest
peak. Trained lam_a sweeps at a few grid points are checked against brute
force. Writes results/noise_axes.{json,md} and figures/noise_axes_{flips,schedules}.png.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from common import FIGURES, INK, INK2, RESULTS, SEQUENTIAL, SERIES, add_fidelity_loss, md_table, write_json
import noise_tables as NT

import baselines as B
import evaluate as E
import sim
import train as T
from noise import NoiseParams

FULL_AXIS = tuple(float(2.0 ** (k / 2)) for k in range(-6, 7))
QUICK_AXIS = (0.25, 1.0, 4.0)
QUICK_BENCHMARKS = ("toy", "bench2", "overlap8")
TRAIN_POINTS = ((0.25, 4.0), (4.0, 0.25), (1.0, 4.0), (4.0, 1.0), (0.125, 8.0), (8.0, 0.125))
QUICK_TRAIN_POINTS = ((0.25, 4.0), (4.0, 0.25))
SMALL = 0.01
BAND = 0.15


def cell(name, gate, idle, fl):
    rows = NT.table(name, NoiseParams().scaled_axes(gate, idle))
    levels = NT.peak_levels(rows)
    low = NT.best_at_peak(rows, levels[0], fidelity_loss=fl)
    high = NT.best_at_peak(rows, levels[-1], fidelity_loss=fl)
    flips = B.flip_thresholds(rows, NT.LAM_D, fl)
    return {"gate": gate, "idle": idle,
            "flips": [{"lam_a": f["lam_a"], "from": NT.bits(f["from"]), "to": NT.bits(f["to"])} for f in flips],
            "first_flip": NT.first_flip(flips), "schedule": NT.bits(low["d"]),
            "F_hold": high["fidelity"], "F_low_peak": low["fidelity"]}


def explained(values, labels) -> float:
    """Share of the variance of `values` explained by grouping them on `labels`."""
    values = np.asarray(values, dtype=float)
    total = float(np.sum((values - values.mean()) ** 2))
    if total == 0:
        return 1.0
    within = 0.0
    for lab in set(labels):
        v = values[[x == lab for x in labels]]
        within += float(np.sum((v - v.mean()) ** 2))
    return 1.0 - within / total


def agreement(schedules, labels=None) -> float:
    """Share of cell pairs with equal labels (all pairs if None) that choose the same schedule."""
    n = len(schedules)
    pairs = [schedules[i] == schedules[j] for i in range(n) for j in range(i + 1, n)
             if labels is None or labels[i] == labels[j]]
    return float(np.mean(pairs))


def grid_stats(cells, axis) -> dict:
    gi = [axis.index(c["gate"]) for c in cells]
    ii = [axis.index(c["idle"]) for c in cells]
    groups = {"ratio": [i - g for g, i in zip(gi, ii)], "magnitude": [i + g for g, i in zip(gi, ii)],
              "gate": gi, "idle": ii}
    flips = [c["first_flip"] for c in cells]
    schedules = [c["schedule"] for c in cells]
    return {"flip_min": min(flips), "flip_max": max(flips),
            "flip_variance_explained": {k: explained(flips, v) for k, v in groups.items()},
            "distinct_schedules": sorted(set(schedules)),
            "schedule_agreement": {"all": agreement(schedules),
                                   **{k: agreement(schedules, groups[k]) for k in ("ratio", "gate", "idle")}},
            "cells_where_freeing_raises_F": sum(c["F_low_peak"] > c["F_hold"] + 1e-12 for c in cells)}


def small_noise_slopes(name, fl) -> dict:
    """d(first flip)/d(scale) next to zero noise, for each noise source alone."""
    zero = cell(name, 0.0, 0.0, fl)["first_flip"]
    return {"noiseless_flip": zero,
            "per_gate_scale": (cell(name, SMALL, 0.0, fl)["first_flip"] - zero) / SMALL,
            "per_idle_scale": (cell(name, 0.0, SMALL, fl)["first_flip"] - zero) / SMALL}


def train_check(name, gate, idle, steps, fl) -> dict:
    noise = NoiseParams().scaled_axes(gate, idle)
    p, rows = NT.problem(name), NT.table(name, noise)
    flips = B.flip_thresholds(rows, NT.LAM_D, fl)
    anchors = [f["lam_a"] for f in flips if f["lam_a"] > 0] or [NT.LAM_D]
    lams = np.geomspace(min(anchors) / 4, max(anchors) * 4, 21)
    engine = sim.Exact(p, noise, fids=[row["fidelity"] for row in rows])
    res = T.train_batch(p, noise, lams, lam_d=NT.LAM_D, steps=steps, method="v1", engine=engine,
                        fidelity_loss=fl)
    index = {tuple(row["d"]): row for row in rows}
    depth0 = rows[0]["depth"]
    excess, outside = [], 0
    for lam, r in zip(lams, res["r"]):
        J = B.objective(index[E.round_decisions(r)], depth0, lam, NT.LAM_D, fl)
        excess.append(J - B.argmin_table(rows, lam, NT.LAM_D, fl)["J"])
        outside += excess[-1] > 1e-12 and not any(abs(lam - f["lam_a"]) <= BAND * f["lam_a"] for f in flips)
    return {"gate": gate, "idle": idle, "runs": len(lams), "optimal": int(sum(x <= 1e-12 for x in excess)),
            "misses_outside_band": int(outside), "max_excess_J": float(max(excess))}


def heatmap(ax, values, axis, cmap, **kw):
    from matplotlib.colors import Normalize
    norm = kw.pop("norm", None) or Normalize(float(np.min(values)), float(np.max(values)))
    im = ax.imshow(values, origin="lower", cmap=cmap, norm=norm, aspect="equal")
    ticks = list(range(0, len(axis), 2 if len(axis) > 7 else 1))
    ax.set_xticks(ticks, ["%g" % round(axis[t], 3) for t in ticks], fontsize=7)
    ax.set_yticks(ticks, ["%g" % round(axis[t], 3) for t in ticks], fontsize=7)
    ax.set_xlabel("idle-decay scale (1/T1, 1/T2)", fontsize=8)
    ax.set_ylabel("gate-error scale (p1, p2)", fontsize=8)
    ax.tick_params(colors=INK2)
    return im


def grid_of(cells, axis, key):
    out = np.empty((len(axis), len(axis)), dtype=object)
    for c in cells:
        out[axis.index(c["gate"]), axis.index(c["idle"])] = c[key]
    return out


def figure_grid(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(out["benchmarks"])
    cols = 3
    rows = -(-len(names) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.2 * rows + 0.8), squeeze=False)
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    return plt, fig, list(zip(axes.flat, names))


def finish(plt, fig, out, title, path):
    fig.suptitle(title, color=INK, fontsize=12)
    fig.text(0.5, 0.006, NT.noise_text(out["config"]) + " Scale 1 is the base value.", ha="center", fontsize=8,
             color=INK2)
    fig.tight_layout(rect=(0, 0.025, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_flips(out, path):
    from matplotlib.colors import LinearSegmentedColormap
    plt, fig, panels = figure_grid(out)
    cmap = LinearSegmentedColormap.from_list("blue", SEQUENTIAL)
    axis = out["config"]["axis"]
    for ax, name in panels:
        cells = out["benchmarks"][name]["cells"]
        im = heatmap(ax, grid_of(cells, axis, "first_flip").astype(float), axis, cmap)
        ax.contour(grid_of(cells, axis, "F_hold").astype(float), levels=[NT.USABLE_FIDELITY], colors=INK,
                   linewidths=1.2, linestyles="--")
        ax.set_title(name, color=INK, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8, label="first flip lam_a (loss per ancilla)")
    finish(plt, fig, out, "Exact first flip point over gate error x idle decay (%s); dashed: hold-all F = %g"
           % ("-log F" if out["config"].get("fidelity_loss") == "-logF" else "1 - F", NT.USABLE_FIDELITY), path)


def plot_schedules(out, path):
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch
    plt, fig, panels = figure_grid(out)
    palette = SERIES + ["#7a5af5", "#c23b7a", "#6f7d8c", "#8c5a2b"]
    axis = out["config"]["axis"]
    for ax, name in panels:
        kinds = out["benchmarks"][name]["stats"]["distinct_schedules"]
        index = np.vectorize(kinds.index)(grid_of(out["benchmarks"][name]["cells"], axis, "schedule"))
        colors = [palette[k % len(palette)] for k in range(len(kinds))]
        heatmap(ax, index, axis, ListedColormap(colors), norm=BoundaryNorm(np.arange(len(kinds) + 1) - 0.5,
                                                                           len(kinds)))
        ax.set_title(name, color=INK, fontsize=10)
        ax.legend(handles=[Patch(color=c, label=k) for c, k in zip(colors, kinds)], fontsize=6.5,
                  loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, title="freed gaps", title_fontsize=7)
    finish(plt, fig, out, "Brute-force schedule at the lowest peak over gate error x idle decay", path)


def verdict(out) -> str:
    stats = {n: r["stats"] for n, r in out["benchmarks"].items()}
    ev = {n: s["flip_variance_explained"] for n, s in stats.items()}
    by_ratio = [n for n, e in ev.items() if e["ratio"] > max(e["magnitude"], e["gate"], e["idle"])]
    sched = [n for n, s in stats.items() if len(s["distinct_schedules"]) > 1
             and s["schedule_agreement"]["ratio"] > 0.95]
    varying = [n for n, s in stats.items() if len(s["distinct_schedules"]) > 1]
    slopes = [r["slopes"] for r in out["benchmarks"].values()]
    both = sum(s["per_gate_scale"] > 0 and s["per_idle_scale"] > 0 for s in slopes)
    supported = len(by_ratio) == len(stats) and len(sched) == len(varying)
    switches = "".join(
        " On %s, cell pairs choose the same schedule with frequency %.3f at equal ratio, %.3f at equal gate scale "
        "and %.3f at equal idle scale." % (n, a["ratio"], a["gate"], a["idle"])
        for n in varying for a in [stats[n]["schedule_agreement"]])
    return ("**Hypothesis (the idle/gate ratio drives hold-or-free): %s.** The ratio is the best single predictor "
            "of the first flip point on %d of %d benchmarks. The lowest-peak schedule is the same over the whole "
            "grid on %d of %d.%s Both gate error and idle decay raise the flip point next to zero noise on %d of %d "
            "benchmarks.\n"
            % ("supported" if supported else "not supported", len(by_ratio), len(stats), len(stats) - len(varying),
               len(stats), switches, both, len(slopes)))


def markdown(out) -> str:
    txt = ["# Study A: gate error and idle decay varied independently\n\n", verdict(out), "\n",
           NT.noise_text(out["config"]), " Grid: %d x %d, scales %g to %g on each axis.\n\n"
           % (len(out["config"]["axis"]), len(out["config"]["axis"]), min(out["config"]["axis"]),
              max(out["config"]["axis"])), "## What predicts the first flip point\n\n"]
    rows = []
    for name, rec in out["benchmarks"].items():
        s, k = rec["stats"], rec["slopes"]
        e = s["flip_variance_explained"]
        rows.append([name, "%.4f" % s["flip_min"], "%.4f" % s["flip_max"], "%.2f" % e["ratio"],
                     "%.2f" % e["magnitude"], "%.2f" % e["gate"], "%.2f" % e["idle"], "%.4f" % k["noiseless_flip"],
                     "%+.4f" % k["per_gate_scale"], "%+.4f" % k["per_idle_scale"],
                     s["cells_where_freeing_raises_F"]])
    txt.append(md_table(["benchmark", "min flip", "max flip", "R2 ratio", "R2 magnitude", "R2 gate", "R2 idle",
                         "noiseless flip", "flip slope per gate scale", "flip slope per idle scale",
                         "cells where freeing raises F"], rows))
    txt.append("\nR2: share of the variance of the first flip over the grid explained by grouping cells on the "
               "idle/gate ratio, the product idle x gate (magnitude), the gate scale or the idle scale.\n\n"
               "## Chosen schedule at the lowest peak\n\n")
    rows = []
    for name, rec in out["benchmarks"].items():
        s = rec["stats"]
        a = s["schedule_agreement"]
        rows.append([name, len(s["distinct_schedules"]), " ".join(s["distinct_schedules"]), "%.3f" % a["all"],
                     "%.3f" % a["ratio"], "%.3f" % a["gate"], "%.3f" % a["idle"]])
    txt.append(md_table(["benchmark", "distinct", "schedules", "agreement: any two cells", "same ratio",
                         "same gate scale", "same idle scale"], rows))
    txt.append("\n## First flip point at the corners and centre (gate scale, idle scale)\n\n")
    axis = out["config"]["axis"]
    ends = (axis[0], 1.0, axis[-1])
    points = [(g, i) for g in ends for i in ends]
    rows = []
    for name, rec in out["benchmarks"].items():
        at = {(c["gate"], c["idle"]): c["first_flip"] for c in rec["cells"]}
        rows.append([name] + ["%.4f" % at[p] for p in points])
    txt.append(md_table(["benchmark"] + ["(%g, %g)" % p for p in points], rows))
    txt.append("\n## Trained lam_a sweeps against brute force (21 lam_a around the flips, z0 = 0)\n\n")
    rows = [[name, t["gate"], t["idle"], "%d/%d" % (t["optimal"], t["runs"]), t["misses_outside_band"],
             "%.2e" % t["max_excess_J"]] for name, rec in out["benchmarks"].items() for t in rec["training"]]
    txt.append(md_table(["benchmark", "gate scale", "idle scale", "optimal", "misses outside +-15% of a flip",
                         "max excess J"], rows))
    return "".join(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", default="noise_axes")
    ap.add_argument("--replot", action="store_true", help="redraw the figures from results/<out>.json")
    add_fidelity_loss(ap)
    args = ap.parse_args()
    if args.replot:
        out = json.loads((RESULTS / ("%s.json" % args.out)).read_text(encoding="utf-8"))
        plot_flips(out, FIGURES / ("%s_flips.png" % args.out))
        plot_schedules(out, FIGURES / ("%s_schedules.png" % args.out))
        return
    t0 = time.time()
    axis = QUICK_AXIS if args.quick else FULL_AXIS
    names = QUICK_BENCHMARKS if args.quick else NT.BENCHMARKS
    points = QUICK_TRAIN_POINTS if args.quick else TRAIN_POINTS
    config = NT.base_config("experiments/noise_axes.py", args.quick)
    config.update(axis=list(axis), train_points=[list(p) for p in points], steps=args.steps,
                  fidelity_loss=args.fidelity_loss)
    fl = args.fidelity_loss
    out = {"config": config, "benchmarks": {}}
    for name in names:
        t1 = time.time()
        cells = [cell(name, g, i, fl) for g in axis for i in axis]
        out["benchmarks"][name] = {"cells": cells, "stats": grid_stats(cells, axis),
                                   "slopes": small_noise_slopes(name, fl),
                                   "training": [train_check(name, g, i, args.steps, fl) for g, i in points]}
        print("%s done (%.0fs)" % (name, time.time() - t1), flush=True)
    out["seconds"] = time.time() - t0
    write_json(args.out, out)
    (RESULTS / ("%s.md" % args.out)).write_text(markdown(out), encoding="utf-8")
    FIGURES.mkdir(exist_ok=True)
    plot_flips(out, FIGURES / ("%s_flips.png" % args.out))
    plot_schedules(out, FIGURES / ("%s_schedules.png" % args.out))
    print(markdown(out))
    print("done in %.1fs" % out["seconds"])


if __name__ == "__main__":
    main()
