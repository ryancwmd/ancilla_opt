"""Before-and-after diagrams: the hold-all schedule against the trained schedule.

    uv run python experiments/demo_schedules.py [--lam-a 1.0] [--scale 1.0]

For chain6 and overlap8, takes the schedule that training (from z = 0, decoded) chose at the given lam_a and
noise scale in results/robustness_logF.json, draws it next to hold-all as physical circuits laid out by
layer, and writes figures/demo_<name>.png.
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from common import FIGURES, INK, INK2, RESULTS, SEQUENTIAL, SERIES, SURFACE, circuits

import evaluate as E
import problem as P

BENCHMARKS = ("chain6", "overlap8")
HELD = SEQUENTIAL[1]
INSERTED = SERIES[1]
BAND = "#f1f0ec"


def trained_schedule(name, lam_a, scale):
    runs = json.loads((RESULTS / "robustness_logF.json").read_text())["benchmarks"][name]["scales"][str(scale)]
    run = min(runs["runs"]["zero"], key=lambda r: abs(r["lam_a"] - lam_a))
    return tuple(run["decoded_d"]), run["lam_a"]


def ancilla_names(p):
    named = {dec.ancilla: dec.id.split("_gap")[0] for dec in p.decisions}
    scratch = [a.qubit for a in p.ancillas if a.qubit not in named]
    named.update({q: "s%d" % (k + 1) for k, q in enumerate(sorted(scratch))})
    return named


def data_names(p):
    ancillas = {a.qubit for a in p.ancillas}
    targets = sorted({P.target(g) for g in p.gates} - ancillas)
    controls = sorted(set(range(p.n_qubits)) - ancillas - set(targets))
    names = {q: "c%d" % (k + 1) for k, q in enumerate(controls)}
    names.update({q: "t%d" % (k + 1) for k, q in enumerate(targets)})
    return names


def inserted_flags(p, d):
    freed = [dec for di, dec in zip(d, p.decisions) if di]
    flags = []
    seen = {}
    for _, t in P.tagged_schedule(p, d):
        k = seen.get(t, 0)
        seen[t] = k + 1
        before = sum(len(dec.recompute) for dec in freed if dec.recompute_before == t)
        flags.append(k != before)
    return flags


def positions(gates):
    xs = [0.0] * len(gates)
    bands = []
    x = 0.0
    for layer in P.layers(gates):
        columns = []
        for i in layer:
            qs = gates[i][1]
            span = (min(qs), max(qs))
            for c, spans in enumerate(columns):
                if all(span[1] < lo or span[0] > hi for lo, hi in spans):
                    spans.append(span)
                    break
            else:
                c = len(columns)
                columns.append([span])
            xs[i] = x + c
        bands.append((x - 0.5, x + len(columns) - 0.5))
        x += len(columns) + 0.25
    return xs, bands, x - 0.25


def draw_gate(ax, qs, x, y_of, color):
    ys = [y_of[q] for q in qs]
    ax.plot([x, x], [min(ys), max(ys)], color=color, linewidth=1.2, zorder=3)
    for y in ys[:-1]:
        ax.add_patch(plt.Circle((x, y), 0.1, color=color, zorder=4))
    ax.add_patch(plt.Circle((x, ys[-1]), 0.2, facecolor=SURFACE, edgecolor=color, linewidth=1.2, zorder=4))
    ax.plot([x - 0.2, x + 0.2], [ys[-1], ys[-1]], color=color, linewidth=1.2, zorder=5)
    ax.plot([x, x], [ys[-1] - 0.2, ys[-1] + 0.2], color=color, linewidth=1.2, zorder=5)


def draw_schedule(ax, p, d, rows, title, width):
    gates = P.physical_schedule(p, d)
    tags = [t for _, t in P.tagged_schedule(p, d)]
    logical = P.build_schedule(p, d)
    flags = inserted_flags(p, d)
    xs, bands, end = positions(gates)
    y_of = {q: -k for k, q in enumerate(rows)}
    labels = {**data_names(p), **{q: "anc %d" % (k + 1) for k, q in enumerate(sorted(a.qubit for a in p.ancillas))}}
    used = {q for g in gates for q in g[1]}
    for k, (x0, x1) in enumerate(bands):
        if k % 2 == 0:
            ax.add_patch(Rectangle((x0, -len(rows) + 0.5), x1 - x0, len(rows), facecolor=BAND, edgecolor="none",
                                   zorder=0))
    for q in rows:
        on = q in used
        ax.plot([-0.8, width], [y_of[q], y_of[q]], color=INK2 if on else "#c9c8c3", linewidth=0.9,
                linestyle="-" if on else (0, (2, 2)), zorder=1)
        ax.text(-1.1, y_of[q], labels[q] if on else labels[q] + " (unused)", ha="right", va="center", fontsize=13,
                color=INK if on else INK2)
    names = ancilla_names(p)
    for (q, s, e), phys in P.assign_intervals(p, d).items():
        idx = [i for i, t in enumerate(tags) if s <= t <= e and q in logical[i][1]]
        x0, x1 = xs[idx[0]] - 0.4, xs[idx[-1]] + 0.4
        ax.add_patch(Rectangle((x0, y_of[phys] - 0.32), x1 - x0, 0.64, facecolor=HELD, edgecolor="none", zorder=2))
        ax.text(x0 + 0.08, y_of[phys] + 0.36, names[q], ha="left", va="bottom", fontsize=11, color=INK2, zorder=6)
    for (_, qs), x, inserted in zip(gates, xs, flags):
        draw_gate(ax, qs, x, y_of, INSERTED if inserted else INK)
    ax.set_xlim(-5.6, width + 0.5)
    ax.set_ylim(-len(rows) - 0.1, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("%s: %d qubits" % (title, E.assign_qubits(p, d)["physical_qubits"]), loc="left", color=INK,
                 fontsize=16, fontweight="bold")
    return end


def figure(name, lam_a, scale):
    p = circuits.BENCHMARKS[name]()
    trained, _ = trained_schedule(name, lam_a, scale)
    schedules = [(E.zeros(p), "Before (hold all)"), (trained, "After (trained)")]
    used = {q for d, _ in schedules for g in P.physical_schedule(p, d) for q in g[1]}
    rows = sorted(used)
    width = max(positions(P.physical_schedule(p, d))[2] for d, _ in schedules)
    fig, axes = plt.subplots(2, 1, figsize=(0.36 * (width + 7), 0.36 * 2 * (len(rows) + 2.4)))
    for ax, (d, title) in zip(axes, schedules):
        draw_schedule(ax, p, d, rows, title, width)
    handles = [Patch(facecolor=HELD, edgecolor="none", label="qubit holds an ancilla value (name above)"),
               Line2D([], [], color=INSERTED, linewidth=1.6, label="gates added to uncompute and recompute"),
               Patch(facecolor=BAND, edgecolor="none", label="alternate layers (depth)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / ("demo_%s.png" % name)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam-a", type=float, default=1.0)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()
    for name in BENCHMARKS:
        figure(name, args.lam_a, args.scale)


if __name__ == "__main__":
    main()
