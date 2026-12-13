"""Study B: does noise-awareness change which schedule is chosen at a fixed peak?

    uv run python experiments/noise_aware.py [--quick]

For every benchmark, noise setting (s values and the gate x idle grid) and peak
level: the highest-fidelity schedule against the schedules a noiseless
objective (min depth, or min two-qubit count) picks. Writes
results/noise_aware.{json,md} and figures/noise_aware.png.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from common import FIGURES, INK, INK2, RESULTS, SEQUENTIAL, md_table, write_json
import noise_tables as NT

from noise import NoiseParams

SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
FULL_AXIS = tuple(float(2.0 ** (k / 2)) for k in range(-6, 7))
QUICK_AXIS = (0.25, 1.0, 4.0)
QUICK_SCALES = (0.5, 1.0, 2.0)
QUICK_BENCHMARKS = ("toy", "bench2", "overlap8")
RULES = {"min depth": ("depth", "two_qubit_equiv"), "min 2q": ("two_qubit_equiv", "depth")}
MEASURABLE = 0.005
USABLE = NT.USABLE_FIDELITY
SAME = 1e-12
COLUMNS = ["comparisons", "pick outside the tie set", "of those, gain >= %g" % MEASURABLE,
           "pick inside the tie set, gain >= %g" % MEASURABLE, "max gain"]


def compare(level, rule) -> dict:
    """The best schedule under noise against the tie set of a noiseless rule."""
    key = lambda row: tuple(row[k] for k in RULES[rule])
    best_key = min(map(key, level))
    tied = [row for row in level if key(row) == best_key]
    aware = max(level, key=lambda row: (row["fidelity"], -row["depth"]))
    F = [row["fidelity"] for row in tied]
    return {"aware": NT.bits(aware["d"]), "unaware": NT.bits(tied[0]["d"]), "tied": len(tied),
            "F_aware": aware["fidelity"], "F_unaware": float(np.mean(F)),
            "gain": aware["fidelity"] - float(np.mean(F)), "gain_best_tie": aware["fidelity"] - max(F),
            "differ": bool(aware["fidelity"] > max(F) + SAME)}


def study(name, settings) -> list:
    records = []
    for setting in settings:
        noise = NoiseParams().scaled_axes(setting["gate"], setting["idle"])
        rows = NT.table(name, noise)
        for peak in NT.peak_levels(rows):
            level = [row for row in rows if row["peak_ancillas"] == peak]
            if len(level) < 2:
                continue
            for rule in RULES:
                records.append({**setting, "peak": peak, "rule": rule, "schedules": len(level),
                                **compare(level, rule)})
    return records


def counts(records) -> dict:
    differ = [r for r in records if r["differ"]]
    return {"comparisons": len(records), "differ": len(differ),
            "measurable_differ": sum(r["gain"] >= MEASURABLE for r in differ),
            "measurable_tie": sum(r["gain"] >= MEASURABLE for r in records if not r["differ"]),
            "mean_gain_differ": float(np.mean([r["gain"] for r in differ])) if differ else 0.0,
            "max_gain": max((r["gain"] for r in records), default=0.0)}


def summarise(records) -> dict:
    return {**counts(records), "usable": counts([r for r in records if r["F_unaware"] >= USABLE])}


def regime(r) -> str:
    if r["gate"] == r["idle"]:
        return "idle = gate"
    return "idle > gate" if r["idle"] > r["gate"] else "gate > idle"


def gain_grid(records, axis, name):
    levels = sorted({r["peak"] for r in records})
    grid = np.zeros((len(axis), len(axis)))
    for r in records:
        if r["family"] == "grid" and r["rule"] == "min depth" and r["peak"] == levels[0]:
            grid[axis.index(r["gate"]), axis.index(r["idle"])] = r["gain"]
    return levels[0], grid


def plot(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    axis = out["config"]["axis"]
    names = [n for n, rec in out["benchmarks"].items() if rec["records"]]
    cols = 3
    rows = -(-len(names) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.0 * rows + 0.9), squeeze=False)
    cmap = LinearSegmentedColormap.from_list("blue", SEQUENTIAL)
    top = max([max(gain_grid(out["benchmarks"][n]["records"], axis, n)[1].max(), MEASURABLE) for n in names])
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    ticks = list(range(0, len(axis), 2 if len(axis) > 7 else 1))
    for ax, name in zip(axes.flat, names):
        level, grid = gain_grid(out["benchmarks"][name]["records"], axis, name)
        im = ax.imshow(grid, origin="lower", cmap=cmap, vmin=0, vmax=top)
        ax.set_xticks(ticks, ["%g" % round(axis[t], 3) for t in ticks], fontsize=7)
        ax.set_yticks(ticks, ["%g" % round(axis[t], 3) for t in ticks], fontsize=7)
        ax.set_xlabel("idle-decay scale (1/T1, 1/T2)", fontsize=8)
        ax.set_ylabel("gate-error scale (p1, p2)", fontsize=8)
        ax.set_title("%s, peak %d (max %.4f)" % (name, level, grid.max()), color=INK, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8, label="fidelity gained (F, 0 to 1)")
    fig.suptitle("Fidelity gained by the noise-aware schedule over min depth, at the lowest peak with a choice",
                 color=INK, fontsize=12)
    fig.text(0.5, 0.006, NT.noise_text(out["config"]) + " Gain over the mean of the min-depth ties.", ha="center",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cells(s) -> list:
    return [s["comparisons"], s["differ"], s["measurable_differ"], s["measurable_tie"], "%.4f" % s["max_gain"]]


def verdict(out) -> str:
    usable = {n: [s["usable"] for s in rec["summary"].values()] for n, rec in out["benchmarks"].items()}
    matters = [n for n, ss in usable.items() if any(s["measurable_differ"] + s["measurable_tie"] for s in ss)]
    rest = [n for n in usable if n not in matters]
    primary = [rec["summary"]["min depth"]["usable"] for rec in out["benchmarks"].values()]
    return ("**Hypothesis (noise-awareness changes the best schedule at a fixed peak, worth at least %g in F while "
            "the noiseless pick still has F >= %g): %s.** Comparisons under min depth where that gain needs a pick "
            "outside the noiseless objective's tie set: %d. Where it comes from choosing within the tie set: %d.\n"
            % (MEASURABLE, USABLE,
               ("supported on %s, not supported on %s" % (", ".join(matters), ", ".join(rest) or "none"))
               if matters else "not supported",
               sum(s["measurable_differ"] for s in primary), sum(s["measurable_tie"] for s in primary)))


def markdown(out) -> str:
    txt = ["# Study B: noise-aware against noise-unaware schedule choice\n\n", verdict(out), "\n",
           NT.noise_text(out["config"]),
           " Settings: s in %s plus the %d x %d gate x idle grid.\n\nA comparison is one (benchmark, noise setting, "
           "peak level with at least two schedules, noiseless rule). The noise-aware pick is outside the tie set "
           "when no schedule tied under the noiseless rule reaches the best fidelity. Gain is the best fidelity "
           "minus the mean fidelity of the tie set, the expected loss of a method that cannot tell the ties apart.\n"
           % (", ".join("%g" % s for s in out["config"]["scales"]), len(out["config"]["axis"]),
              len(out["config"]["axis"]))]
    for title, pick in (("Comparisons where the noiseless pick has F >= %g" % USABLE, lambda s: s["usable"]),
                        ("All comparisons, including those near the fidelity floor", lambda s: s)):
        rows = [[name, rule] + cells(pick(s)) for name, rec in out["benchmarks"].items()
                for rule, s in rec["summary"].items()]
        txt.append("\n## %s\n\n" % title)
        txt.append(md_table(["benchmark", "noiseless rule"] + COLUMNS, rows))
    txt.append("\n## By noise regime (min depth, all benchmarks, all comparisons)\n\n")
    records = [{**r, "name": n} for n, rec in out["benchmarks"].items() for r in rec["records"]
               if r["rule"] == "min depth" and r["family"] == "grid"]
    rows = [[label] + cells(counts([r for r in records if regime(r) == label]))
            for label in ("idle > gate", "idle = gate", "gate > idle")]
    txt.append(md_table(["regime"] + COLUMNS, rows))
    txt.append("\n## Picks outside the tie set worth at least %g with F >= %g (min depth)\n\n" % (MEASURABLE, USABLE))
    rows = [[r["name"], "%.3g" % r["gate"], "%.3g" % r["idle"], r["peak"], r["aware"], r["unaware"], r["tied"],
             "%.4f" % r["F_aware"], "%.4f" % r["F_unaware"], "%.4f" % r["gain"]]
            for r in records if r["differ"] and r["gain"] >= MEASURABLE and r["F_unaware"] >= USABLE]
    txt.append(md_table(["benchmark", "gate scale", "idle scale", "peak", "noise-aware d", "min-depth d (first tie)",
                         "tied", "F aware", "F min depth", "gain"], rows))
    txt.append("\n## By noise scale s (min depth)\n\n")
    rows = []
    for name, rec in out["benchmarks"].items():
        for r in rec["records"]:
            if r["family"] == "s" and r["rule"] == "min depth" and (r["differ"] or r["peak"] == rec["low_peak"]):
                rows.append([name, "%g" % r["gate"], r["peak"], r["aware"], r["unaware"], r["tied"],
                             "%.4f" % r["F_aware"], "%.4f" % r["F_unaware"], "%.4f" % r["gain"]])
    txt.append(md_table(["benchmark", "s", "peak", "noise-aware d", "min-depth d (first tie)", "tied",
                         "F aware", "F min depth (mean of ties)", "gain"], rows))
    return "".join(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="noise_aware")
    args = ap.parse_args()
    t0 = time.time()
    axis = QUICK_AXIS if args.quick else FULL_AXIS
    scales = QUICK_SCALES if args.quick else SCALES
    names = QUICK_BENCHMARKS if args.quick else NT.BENCHMARKS
    config = NT.base_config("experiments/noise_aware.py", args.quick)
    config.update(axis=list(axis), scales=list(scales), measurable=MEASURABLE, usable=USABLE)
    settings = [{"family": "s", "gate": s, "idle": s} for s in scales]
    settings += [{"family": "grid", "gate": g, "idle": i} for g in axis for i in axis]
    out = {"config": config, "benchmarks": {}}
    for name in names:
        t1 = time.time()
        records = study(name, settings)
        out["benchmarks"][name] = {
            "low_peak": NT.peak_levels(NT.structure(name))[0],
            "summary": {rule: summarise([r for r in records if r["rule"] == rule]) for rule in RULES},
            "records": records}
        print("%s done (%.0fs)" % (name, time.time() - t1), flush=True)
    out["seconds"] = time.time() - t0
    write_json(args.out, out, indent=None)
    (RESULTS / ("%s.md" % args.out)).write_text(markdown(out), encoding="utf-8")
    FIGURES.mkdir(exist_ok=True)
    plot(out, FIGURES / ("%s.png" % args.out))
    print(markdown(out))
    print("done in %.1fs" % out["seconds"])


if __name__ == "__main__":
    main()
