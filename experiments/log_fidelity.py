"""Study C: -log F in place of 1 - F.

    uv run python experiments/log_fidelity.py [--quick]

Exact flip points of every benchmark against the noise scale s under both
fidelity losses, the schedules chosen under each, and trained lam_a sweeps
(21 lam_a x 4 scales) checked against brute force. Writes
results/log_fidelity.{json,md} and figures/log_fidelity.png.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from common import FIGURES, GRID, INK, INK2, NOISE_SCALES, RESULTS, SERIES, md_table, style_axes, write_json
import noise_tables as NT

import baselines as B
import evaluate as E
import loss as L
import sim
import train as T
from noise import NoiseParams

CURVE_SCALES = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
SWEEP_LAMS = tuple(float(x) for x in np.geomspace(0.01, 2.0, 21))
QUICK_BENCHMARKS = ("toy", "bench2")
BAND = 0.15
FINE_START, FINE_STEP = 0.05, 2 ** 0.125
READINGS = {"sweep": "sweep scales", "curve": "all scales", "usable": "F_hold >= %g" % NT.USABLE_FIDELITY,
            "fine": "F_hold >= %g, fine grid" % NT.USABLE_FIDELITY}


def exact(name, scale) -> dict:
    rows = NT.table(name, NoiseParams().scaled(scale))
    levels = NT.peak_levels(rows)
    losses = {}
    for kind in L.FIDELITY_LOSSES:
        flips = B.flip_thresholds(rows, NT.LAM_D, kind)
        low = NT.best_at_peak(rows, levels[0], fidelity_loss=kind)
        losses[kind] = {"flips": [{"lam_a": f["lam_a"], "from": NT.bits(f["from"]), "to": NT.bits(f["to"])}
                                  for f in flips],
                        "schedules": {str(p): NT.bits(NT.best_at_peak(rows, p, fidelity_loss=kind)["d"])
                                      for p in levels},
                        "F_low_peak": low["fidelity"]}
    return {"scale": scale, "F_hold": NT.best_at_peak(rows, levels[-1])["fidelity"], "losses": losses}


def trained(name, scale, kind, steps) -> dict:
    noise = NoiseParams().scaled(scale)
    p, rows = NT.problem(name), NT.table(name, noise)
    engine = sim.Exact(p, noise, fids=[row["fidelity"] for row in rows])
    res = T.train_batch(p, noise, SWEEP_LAMS, lam_d=NT.LAM_D, steps=steps, method="v1", engine=engine,
                        fidelity_loss=kind)
    index = {tuple(row["d"]): row for row in rows}
    depth0 = rows[0]["depth"]
    flips = B.flip_thresholds(rows, NT.LAM_D, kind)
    misses = []
    for lam, r in zip(SWEEP_LAMS, res["r"]):
        best = B.argmin_table(rows, lam, NT.LAM_D, kind)
        d = E.round_decisions(r)
        excess = B.objective(index[d], depth0, lam, NT.LAM_D, kind) - best["J"]
        if excess > 1e-12:
            misses.append({"lam_a": lam, "trained": NT.bits(d), "brute_force": NT.bits(best["d"]),
                           "excess_J": excess,
                           "in_band": any(abs(lam - f["lam_a"]) <= BAND * f["lam_a"] for f in flips)})
    return {"scale": scale, "loss": kind, "runs": len(SWEEP_LAMS), "optimal": len(SWEEP_LAMS) - len(misses),
            "misses": misses}


def first_flip(point, kind) -> float:
    return NT.first_flip(point["losses"][kind]["flips"])


def monotone(points, kind, scales) -> bool:
    values = [first_flip(p, kind) for p in points if p["scale"] in scales]
    return all(b >= a - 1e-12 for a, b in zip(values, values[1:]))


def usable_scales(points) -> list:
    return [p["scale"] for p in points if p["F_hold"] >= NT.USABLE_FIDELITY]


def fine_points(name) -> list:
    """s = 0, then s rising by FINE_STEP for as long as F_hold stays usable."""
    points, s = [exact(name, 0.0)], FINE_START
    while True:
        point = exact(name, s)
        if point["F_hold"] < NT.USABLE_FIDELITY:
            return points
        points.append(point)
        s *= FINE_STEP


def readings(points, fine, curve) -> dict:
    grids = {"sweep": (points, NOISE_SCALES), "curve": (points, curve), "usable": (points, usable_scales(points)),
             "fine": (fine, usable_scales(fine))}
    return {kind: {name: monotone(grid, kind, scales) for name, (grid, scales) in grids.items()}
            for kind in L.FIDELITY_LOSSES}


def plot(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(out["benchmarks"])
    cols = 3
    rows = -(-len(names) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 3.4 * rows + 0.8), squeeze=False)
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    for ax, name in zip(axes.flat, names):
        points = out["benchmarks"][name]["exact"]
        x = range(len(points))
        kept = len(usable_scales(points))
        if kept < len(points):
            ax.axvspan(kept - 0.5, len(points) - 0.5, color=GRID, alpha=0.6, linewidth=0,
                       label="F_hold < %g" % NT.USABLE_FIDELITY)
        for k, kind in enumerate(L.FIDELITY_LOSSES):
            ax.plot(x, [first_flip(p, kind) for p in points], color=SERIES[k], marker="os"[k], linewidth=2,
                    markeredgecolor="white", label=kind)
        ax.set_xticks(list(x), ["%g" % p["scale"] for p in points], fontsize=7)
        ax.set_title(name, color=INK, fontsize=10)
        ax.set_xlabel("noise scale s")
        ax.set_ylabel("first flip lam_a (loss units per ancilla)", fontsize=8)
        ax.set_ylim(bottom=0)
        style_axes(ax)
    axes[0, 0].legend(frameon=False, fontsize=8, title="fidelity loss, shaded: near floor", title_fontsize=8)
    fig.suptitle("Exact first flip point against noise under 1 - F and -log F", color=INK, fontsize=12)
    fig.text(0.5, 0.006, NT.noise_text(out["config"]) + " s scales error rates by s and T1, T2 by 1/s.",
             ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def verdict(out) -> str:
    recs = out["benchmarks"]
    over = {"usable": "the scales where F_hold >= %g" % NT.USABLE_FIDELITY,
            "fine": "s rising by 2^(1/8) from %g while F_hold >= %g" % (FINE_START, NT.USABLE_FIDELITY),
            "curve": "all scales, s = %s" % ", ".join("%g" % s for s in out["config"]["curve_scales"]),
            "sweep": "the sweep scales, s = %s" % ", ".join("%g" % s for s in NOISE_SCALES)}
    lines = ["**Hypothesis (the first flip point is non-decreasing in noise), judged over four sets of noise scales.** "
             "A verdict is \"supported\" when it holds on every benchmark.\n\n"]
    rows = []
    for reading, text in over.items():
        held = {k: sum(r["monotone"][k][reading] for r in recs.values()) for k in L.FIDELITY_LOSSES}
        rows.append([text] + ["%s (%d of %d)" % ("supported" if held[k] == len(recs) else "not supported", held[k],
                                               len(recs)) for k in ("-logF", "1-F")])
    lines.append(md_table(["read over", "-log F", "1 - F"], rows))
    return "".join(lines)


def markdown(out) -> str:
    txt = ["# Study C: -log F in place of 1 - F\n\n", verdict(out), "\n", NT.noise_text(out["config"]),
           "\n\n## First exact flip point in lam_a\n\n"]
    scales = out["config"]["curve_scales"]
    rows = []
    for name, rec in out["benchmarks"].items():
        for kind in L.FIDELITY_LOSSES:
            rows.append([name, kind] + ["%.4f" % first_flip(p, kind) for p in rec["exact"]]
                        + ["%g" % max(usable_scales(rec["exact"]))]
                        + ["yes" if rec["monotone"][kind][k] else "no" for k in READINGS])
    txt.append(md_table(["benchmark", "loss"] + ["s = %g" % s for s in scales]
                        + ["largest s with F_hold >= %g" % NT.USABLE_FIDELITY]
                        + ["monotone on %s" % text for text in READINGS.values()], rows))
    txt.append("\n## Why the flip point turns over: fidelity of the hold and lowest-peak schedules\n\n"
               "The fidelity part of a flip is F_hold - F_low under 1 - F and ln(F_hold / F_low) under -log F.\n\n")
    rows = []
    for name, rec in out["benchmarks"].items():
        for p in rec["exact"]:
            low = p["losses"]["1-F"]["F_low_peak"]
            rows.append([name, "%g" % p["scale"], "%.4f" % p["F_hold"], "%.4f" % low,
                         "%.4f" % (p["F_hold"] - low), "%.4f" % np.log(p["F_hold"] / low)])
    txt.append(md_table(["benchmark", "s", "F hold", "F lowest peak", "F_hold - F_low", "ln(F_hold / F_low)"], rows))
    txt.append("\n## Chosen schedules\n\n")
    rows = []
    for name, rec in out["benchmarks"].items():
        compared = [(p["scale"], peak, p["losses"]["1-F"]["schedules"][peak], p["losses"]["-logF"]["schedules"][peak])
                    for p in rec["exact"] for peak in p["losses"]["1-F"]["schedules"]]
        differ = [c for c in compared if c[2] != c[3]]
        rows.append([name, len(compared), len(differ),
                     "; ".join("s=%g peak %s: %s to %s" % c for c in differ) or "none"])
    txt.append(md_table(["benchmark", "(s, peak) levels", "levels where the loss changes the schedule",
                         "changes (1 - F to -log F)"], rows))
    txt.append("\n## Trained lam_a sweeps against brute force (21 lam_a in [0.01, 2], z0 = 0)\n\n")
    rows = [[name, t["loss"], "%g" % t["scale"], "%d/%d" % (t["optimal"], t["runs"]),
             sum(not m["in_band"] for m in t["misses"]), "%.2e" % max((m["excess_J"] for m in t["misses"]), default=0)]
            for name, rec in out["benchmarks"].items() for t in rec["training"]]
    txt.append(md_table(["benchmark", "loss", "s", "optimal", "misses outside +-15% of a flip", "max excess J"], rows))
    for kind in L.FIDELITY_LOSSES:
        runs = [t for rec in out["benchmarks"].values() for t in rec["training"] if t["loss"] == kind]
        outside = [m for t in runs for m in t["misses"] if not m["in_band"]]
        more = sum(m["trained"].count("1") > m["brute_force"].count("1") for m in outside)
        fewer = sum(m["trained"].count("1") < m["brute_force"].count("1") for m in outside)
        txt.append("\n%s: %d of %d trained runs optimal. Of the %d misses outside the band, %d free more gaps than "
                   "brute force and %d free fewer.\n"
                   % (kind, sum(t["optimal"] for t in runs), sum(t["runs"] for t in runs), len(outside), more, fewer))
    return "".join(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", default="log_fidelity")
    args = ap.parse_args()
    t0 = time.time()
    names = QUICK_BENCHMARKS if args.quick else NT.BENCHMARKS
    curve = NOISE_SCALES if args.quick else CURVE_SCALES
    train_scales = (0.0, 1.0) if args.quick else NOISE_SCALES
    config = NT.base_config("experiments/log_fidelity.py", args.quick)
    config.update(curve_scales=list(curve), train_scales=list(train_scales), lams=list(SWEEP_LAMS), steps=args.steps,
                  usable=NT.USABLE_FIDELITY)
    out = {"config": config, "benchmarks": {}}
    for name in names:
        t1 = time.time()
        points = [exact(name, s) for s in curve]
        fine = fine_points(name)
        out["benchmarks"][name] = {
            "exact": points,
            "fine": {"scales": [p["scale"] for p in fine],
                     **{k: [first_flip(p, k) for p in fine] for k in L.FIDELITY_LOSSES}},
            "monotone": readings(points, fine, curve),
            "training": [trained(name, s, k, args.steps) for k in L.FIDELITY_LOSSES for s in train_scales]}
        print("%s done (%.0fs)" % (name, time.time() - t1), flush=True)
    out["seconds"] = time.time() - t0
    write_json(args.out, out)
    (RESULTS / ("%s.md" % args.out)).write_text(markdown(out), encoding="utf-8")
    FIGURES.mkdir(exist_ok=True)
    plot(out, FIGURES / ("%s.png" % args.out))
    print(markdown(out))
    print("done in %.1fs" % out["seconds"])


if __name__ == "__main__":
    main()
