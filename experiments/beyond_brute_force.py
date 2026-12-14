"""Trained + decode against greedy and random-restart local search, beyond brute force.

    uv run python experiments/beyond_brute_force.py [--quick] [--jobs 6] [--steps 100] [--lam-d 0.01]
                                                     [--fidelity-loss=-logF|1-F]

For each benchmark (circuits.LARGE_BENCHMARKS, N = 12-20 on at most 12 qubits), each noise scale and each
lam_a, compares:
  rounding            trained r rounded at 0.5
  decode              trained r through search.decode (rounding plus K Bernoulli(r) samples, local search)
  greedy              search.greedy from hold-all
  restarts@decode     search.local_search_restarts with decode's exact-evaluation budget
  restarts@pipeline   the same with decode's budget plus the training cost in exact-evaluation equivalents
  exhaustive          all 2^N schedules, where N <= --exact-max (ground truth)
Training runs from z = 0 with train.train_batch, one batch per (benchmark, noise scale), engine chosen by
train.resolve_method ("auto"); a v1 engine reuses the exhaustive table. Training cost per run is its share of
the batch wall time divided by the median time of one exact evaluation, plus 2^N / runs for a v1 table.
Every method's seconds are its own time plus its evaluations times the median exact-evaluation time, so
methods sharing a fidelity store are timed as if each ran alone. Where exhaustive search is out of reach, each method's J is
compared with the best J any method found.

(benchmark, noise scale) tasks run in --jobs worker processes. Each finished task is saved to
results/checkpoints/<out>/, and a rerun with the same settings and --out picks up from there; delete that folder
to start over. --benchmarks runs a subset. Writes results/beyond_brute_force.{json,md},
figures/beyond_brute_force.png, figures/beyond_brute_force_detail.png and results/problems/<name>.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from common import (FIGURES, INK, INK2, LOSS_TEXT, MARKERS, NOISE_SCALES, RESULTS, SERIES, _jsonable,
                    add_loss_argument, circuits, get_backend, git_rev, md_table, noise_dict, style_axes, write_json)

import problem as P
import search as S
import sim
import train as T

LAMS = (0.04, 0.1, 0.25, 0.6, 1.2)
STEPS = 100
EXACT_MAX = 13
CALIBRATION = 12
QUICK = {"names": ("chain6", "overlap8"), "scales": (0.0, 1.0), "lams": (0.05, 0.25), "steps": 30}
METHODS = ("rounding", "decode", "greedy", "restarts@decode", "restarts@pipeline")
COLORS = dict(zip(METHODS, SERIES + ["#7a5af5"]))
COLORS["rounding"] = INK2
TOL = 1e-12


def builders() -> dict:
    return {**circuits.BENCHMARKS, **circuits.LARGE_BENCHMARKS}


def method_row(store, res: S.SearchResult, lam, lam_d, fidelity_loss, extra=None) -> dict:
    row = S.Objective(store, lam, lam_d, fidelity_loss).row(res.d)
    return {"d": list(res.d), "J": res.J, "evaluations": res.evaluations, "seconds": res.seconds,
            "peak_ancillas": row["peak_ancillas"], "fidelity": row["fidelity"], "depth": row["depth"],
            **(extra or {})}


def run_task(name, s, lams, steps, lam_d, exact_max, samples, fidelity_loss) -> dict:
    make_noise, simulator, label = get_backend("a")
    p = builders()[name]()
    noise = make_noise(s)
    N = len(p.decisions)
    store = S.FidelityStore(p, noise, simulator)
    t_task = time.time()
    rec = {"benchmark": name, "scale": float(s), "N": N, "noise": noise_dict(noise), "backend": label}
    exact = N <= exact_max
    if exact:
        t0 = time.time()
        store.fidelities()
        rec["exhaustive_seconds"] = time.time() - t0
    method = T.resolve_method(p, "auto", steps, len(lams))
    engine = sim.Exact(p, noise, fids=store.fidelities()) if method == "v1" else None
    t0 = time.time()
    res = T.train_batch(p, noise, lams, lam_d=lam_d, steps=steps, method=method, engine=engine,
                        fidelity_loss=fidelity_loss)
    train_seconds = (time.time() - t0) / len(lams)
    rng = np.random.default_rng(0)
    for _ in range(CALIBRATION):
        store.metrics(tuple(int(x) for x in rng.integers(0, 2, N)))
    t_eval = store.median_seconds()
    train_equiv = train_seconds / t_eval + (2 ** N / len(lams) if method == "v1" else 0.0)
    rec.update(engine=method, steps=steps, train_seconds_per_run=train_seconds, eval_seconds_median=t_eval,
               train_eval_equivalents=train_equiv, runs=[])
    for lam, r in zip(lams, res["r"]):
        dec = S.decode(p, r, noise, lam, lam_d, samples=samples, seed=0, store=store, fidelity_loss=fidelity_loss)
        rounded = S.SearchResult(tuple(dec.info["rounded_d"]), dec.info["rounded_J"], 1, 0.0)
        budget = min(2 ** N, dec.evaluations + int(math.ceil(train_equiv)))
        methods = {
            "rounding": method_row(store, rounded, lam, lam_d, fidelity_loss),
            "decode": method_row(store, dec, lam, lam_d, fidelity_loss, {"pipeline_seconds": dec.seconds + train_seconds,
                                                          "pipeline_eval_equivalents": dec.evaluations + train_equiv,
                                                          "start_d": dec.info["start_d"]}),
            "greedy": method_row(store, S.greedy(p, noise, lam, lam_d, store=store, fidelity_loss=fidelity_loss),
                                 lam, lam_d, fidelity_loss),
            "restarts@decode": method_row(store, S.local_search_restarts(p, noise, lam, lam_d, k=None, seed=1,
                                                                         budget=dec.evaluations, store=store,
                                                                         fidelity_loss=fidelity_loss),
                                          lam, lam_d, fidelity_loss, {"budget": dec.evaluations}),
            "restarts@pipeline": method_row(store, S.local_search_restarts(p, noise, lam, lam_d, k=None, seed=2,
                                                                           budget=budget, store=store,
                                                                           fidelity_loss=fidelity_loss),
                                            lam, lam_d, fidelity_loss, {"budget": budget}),
        }
        if exact:
            methods["exhaustive"] = method_row(store, S.exhaustive(p, noise, lam, lam_d, store=store,
                                                                        fidelity_loss=fidelity_loss),
                                               lam, lam_d, fidelity_loss)
            ref_row, ref_kind = methods["exhaustive"], "exhaustive"
        else:
            ref_row, ref_kind = min(methods.values(), key=lambda m: m["J"]), "best found"
        ref, ref_peak = ref_row["J"], ref_row["peak_ancillas"]
        for m in methods.values():
            m["excess_J"] = m["J"] - ref
            m["best"] = m["J"] <= ref + TOL
            m["peak_above_reference"] = m["peak_ancillas"] > ref_peak
        rec["runs"].append({"lam_a": float(lam), "r": [float(x) for x in r], "reference": ref_kind,
                            "reference_J": ref, "reference_peak": ref_peak, "methods": methods})
    rec["seconds"] = time.time() - t_task
    return rec


def run_saved_task(path, settings, *task) -> dict:
    """run_task(*task), saved to `path` with its settings, or read back from there if the settings match."""
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["settings"] == settings:
            return saved["record"]
    rec = run_task(*task)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_jsonable({"settings": settings, "record": rec})), encoding="utf-8")
    os.replace(tmp, path)
    return json.loads(path.read_text(encoding="utf-8"))["record"]


def summarize(recs) -> dict:
    runs = [r for rec in recs for r in rec["runs"]]
    out = {}
    for m in METHODS + ("exhaustive",):
        rows = [r["methods"][m] for r in runs if m in r["methods"]]
        if not rows:
            continue
        out[m] = {"settings": len(rows), "best": float(np.mean([x["best"] for x in rows])),
                  "mean_excess_J": float(np.mean([x["excess_J"] for x in rows])),
                  "max_excess_J": float(max(x["excess_J"] for x in rows)),
                  "peak_above_reference": int(sum(x["peak_above_reference"] for x in rows)),
                  "misses_peak_above_reference": int(sum(x["peak_above_reference"] and not x["best"] for x in rows)),
                  "misses": int(sum(not x["best"] for x in rows)),
                  "mean_evaluations": float(np.mean([x["evaluations"] for x in rows])),
                  "mean_seconds": float(np.mean([x["seconds"] for x in rows]))}
    dec = [r["methods"]["decode"] for r in runs]
    out["decode"]["mean_pipeline_seconds"] = float(np.mean([x["pipeline_seconds"] for x in dec]))
    out["decode"]["mean_pipeline_eval_equivalents"] = float(np.mean([x["pipeline_eval_equivalents"] for x in dec]))
    out["decode_vs"] = {}
    for m in ("greedy", "restarts@decode", "restarts@pipeline"):
        diff = [r["methods"]["decode"]["J"] - r["methods"][m]["J"] for r in runs]
        out["decode_vs"][m] = {"better": int(sum(x < -TOL for x in diff)), "worse": int(sum(x > TOL for x in diff)),
                               "tied": int(sum(abs(x) <= TOL for x in diff))}
    return out


def plot_summary(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(out["benchmarks"])
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(12, 8.2), sharex=True)
    width = 0.8 / len(METHODS)
    for k, m in enumerate(METHODS):
        x = np.arange(len(names)) + (k - (len(METHODS) - 1) / 2) * width
        ax.bar(x, [out["benchmarks"][n]["summary"][m]["best"] for n in names], width, color=COLORS[m], label=m)
        ev = [out["benchmarks"][n]["summary"][m]["mean_evaluations"] for n in names]
        bx.bar(x, ev, width, color=COLORS[m])
        if m == "decode":
            pipe = [out["benchmarks"][n]["summary"]["decode"]["mean_pipeline_eval_equivalents"] for n in names]
            bx.bar(x, np.array(pipe) - np.array(ev), width, bottom=ev, color="white", edgecolor=COLORS[m],
                   hatch="//", label="decode: training cost")
    for n_i, n in enumerate(names):
        bx.plot([n_i - 0.4, n_i + 0.4], [2 ** out["benchmarks"][n]["N"]] * 2, color=INK, linewidth=1,
                linestyle=":")
    ax.set_ylabel("fraction of settings at the best J (unitless)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Share of (noise scale, λa) settings where each method reaches the reference J "
                 "(exhaustive for N ≤ %d, else the best any method found)" % out["config"]["exact_max"],
                 color=INK, fontsize=10)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=len(METHODS), loc="upper center")
    bx.set_yscale("log")
    bx.set_ylabel("exact evaluations per setting (count, log scale)")
    bx.set_title("Cost: distinct schedules scored exactly; hatched = training in evaluation equivalents; "
                 "dotted = 2^N", color=INK, fontsize=10)
    bx.legend(frameon=False, fontsize=8, loc="upper left")
    bx.set_xticks(np.arange(len(names)))
    bx.set_xticklabels(["%s\nN = %d" % (n, out["benchmarks"][n]["N"]) for n in names], fontsize=8)
    bx.set_xlabel("benchmark")
    for a in (ax, bx):
        style_axes(a)
    fig.text(0.5, 0.01, caption(out), ha="center", fontsize=7.5, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_detail(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(out["benchmarks"])
    scales = out["config"]["scales"]
    fig, axes = plt.subplots(len(scales), len(names), figsize=(2.6 * len(names) + 1, 2.3 * len(scales) + 1.2),
                             sharex=True, squeeze=False)
    for j, n in enumerate(names):
        for i, s in enumerate(scales):
            ax = axes[i, j]
            rec = out["benchmarks"][n]["scales"][str(float(s))]
            lams = [r["lam_a"] for r in rec["runs"]]
            for k, m in enumerate(METHODS):
                ax.plot(lams, [r["methods"][m]["excess_J"] for r in rec["runs"]], color=COLORS[m],
                        marker=(MARKERS * 2)[k], markersize=4, linewidth=1.3, label=m)
            ax.set_xscale("log")
            ax.set_yscale("symlog", linthresh=1e-3)
            ax.set_ylim(bottom=-1e-4)
            ax.set_title("%s, %s" % (n, "noiseless" if s == 0 else "s = %g" % s), fontsize=8, color=INK)
            if j == 0:
                ax.set_ylabel("J - reference J (unitless)", fontsize=7)
            if i == len(scales) - 1:
                ax.set_xlabel("λa (loss units per ancilla)", fontsize=7)
            ax.tick_params(labelsize=6)
            style_axes(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=len(METHODS), fontsize=8)
    fig.text(0.5, 0.005, caption(out), ha="center", fontsize=7, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def caption(out) -> str:
    c = out["config"]
    n = c["noise"]
    return ("Noise at s = 1: p1 = %g, p2 = %g, p3 = 1-(1-p2)^6, t_layer = %g µs, T1 = %s µs, T2 = %s µs; s scales error "
            "rates by s and T1, T2 by 1/s. Fidelity loss %s, lam_d = %g. Training: %d Adam steps from z = 0, lr 0.1, beta 2 -> 20; "
            "decode K = %d." % (n["p1"], n["p2"], n["t_layer_us"], n["T1_us"], n["T2_us"],
                                LOSS_TEXT[c["fidelity_loss"]], c["lam_d"], c["steps"],
                                c["decode_samples"]))


def bits(d) -> str:
    return "".join(map(str, d))


def markdown(out) -> str:
    c = out["config"]
    txt = ["# Beyond brute force: trained + decode vs greedy and restarts\n\n",
           "Settings per benchmark: %d noise scales x %d lam_a = %s. %d Adam steps from z = 0, lr 0.1, beta 2 -> 20, "
           "fidelity loss %s, lam_d = %g, decode K = %d. Reference J: exhaustive search for N <= %d, otherwise the best J any method "
           "found. Evaluations are distinct schedules scored exactly; decode's training cost is given separately in "
           "evaluation equivalents (training wall time / median exact-evaluation time, plus 2^N / runs for a v1 "
           "table). Seconds are each search's own time plus its evaluations times the median exact-evaluation time. "
           "Total wall time %.0f s with %d workers.\n\n" % (len(c["scales"]), len(c["lams"]), list(c["lams"]), c["steps"],
                             LOSS_TEXT[c["fidelity_loss"]], c["lam_d"],
                             c["decode_samples"], c["exact_max"], out["seconds"], c["jobs"])]
    rows = []
    for n, b in out["benchmarks"].items():
        sm = b["summary"]
        for m in METHODS + ("exhaustive",):
            if m not in sm:
                continue
            x = sm[m]
            extra = ("%.0f (%.1f s)" % (x["mean_pipeline_eval_equivalents"], x["mean_pipeline_seconds"])
                     if m == "decode" else "")
            rows.append([n, b["N"], m, "%.2f" % x["best"], "%.4f" % x["mean_excess_J"], "%.4f" % x["max_excess_J"],
                         "%d / %d" % (x["misses_peak_above_reference"], x["misses"]),
                         "%.0f" % x["mean_evaluations"], "%.2f" % x["mean_seconds"], extra])
    txt.append(md_table(["benchmark", "N", "method", "share at reference J", "mean excess J", "max excess J",
                         "misses stuck at a higher peak / all misses", "mean evaluations", "mean seconds",
                         "with training: eval equivalents (seconds)"], rows))
    txt.append("\nA miss stuck at a higher peak ends at a schedule whose peak is above the reference schedule's: "
               "lowering the peak needed gaps freed together that single flips did not reach.\n")
    txt.append("\n## decode against each baseline, per setting (better / tied / worse J)\n\n")
    vrows = [[n, b["N"], b["engines"]] + ["%d / %d / %d" % (v["better"], v["tied"], v["worse"])
                                           for v in b["summary"]["decode_vs"].values()]
             for n, b in out["benchmarks"].items()]
    txt.append(md_table(["benchmark", "N", "training engine", "vs greedy", "vs restarts@decode",
                         "vs restarts@pipeline"], vrows))
    txt.append("\n## Every setting\n\n")
    srows = []
    for n, b in out["benchmarks"].items():
        for s, rec in b["scales"].items():
            for r in rec["runs"]:
                ms = r["methods"]
                srows.append([n, s, "%.3g" % r["lam_a"], r["reference"], "%.4f" % r["reference_J"],
                              bits(ms["decode"]["d"]), ms["decode"]["peak_ancillas"], "%.4f" % ms["decode"]["fidelity"]]
                             + ["%.4f (%d)" % (ms[m]["excess_J"], ms[m]["evaluations"]) for m in METHODS])
    txt.append(md_table(["benchmark", "s", "lam_a", "reference", "reference J", "decode d", "decode peak",
                         "decode F"] + ["%s: excess J (evals)" % m for m in METHODS], srows))
    return "".join(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--benchmarks", nargs="+", default=None, choices=sorted(builders()))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--lam-d", type=float, default=0.01)
    add_loss_argument(ap)
    ap.add_argument("--exact-max", type=int, default=EXACT_MAX)
    ap.add_argument("--samples", type=int, default=S.DEFAULT_SAMPLES)
    ap.add_argument("--out", default="beyond_brute_force")
    args = ap.parse_args()
    names = tuple(args.benchmarks or (QUICK["names"] if args.quick else circuits.LARGE_BENCHMARKS))
    scales = QUICK["scales"] if args.quick else NOISE_SCALES
    lams = QUICK["lams"] if args.quick else LAMS
    steps = QUICK["steps"] if args.quick else args.steps
    make_noise, _, label = get_backend("a")
    out = {"config": {"script": "experiments/beyond_brute_force.py", "quick": args.quick, "benchmarks": list(names),
                      "scales": list(scales), "lams": list(lams), "steps": steps, "lam_d": args.lam_d,
                      "fidelity_loss": args.fidelity_loss,
                      "exact_max": args.exact_max, "decode_samples": args.samples, "jobs": args.jobs,
                      "backend": label, "noise": noise_dict(make_noise(1.0)), "git": git_rev()},
           "benchmarks": {}}
    t0 = time.time()
    (RESULTS / "problems").mkdir(parents=True, exist_ok=True)
    for n in names:
        if n in circuits.LARGE_BENCHMARKS:
            P.to_json(builders()[n](), RESULTS / "problems" / ("%s.json" % n))
    tasks = [(n, s) for n in names for s in scales]
    recs = {}
    checkpoints = RESULTS / "checkpoints" / args.out
    checkpoints.mkdir(parents=True, exist_ok=True)
    settings = {"lams": list(lams), "steps": steps, "lam_d": args.lam_d, "exact_max": args.exact_max,
                "samples": args.samples, "fidelity_loss": args.fidelity_loss}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(run_saved_task, checkpoints / ("%s_s%g.json" % (n, s)), settings, n, s, lams, steps,
                            args.lam_d, args.exact_max, args.samples,
                            args.fidelity_loss): (n, s)
                for n, s in tasks}
        for f in as_completed(futs):
            n, s = futs[f]
            rec = f.result()
            recs[(n, s)] = rec
            print("%s s=%g: engine %s, %.0fs, decode at reference %d/%d, greedy %d/%d"
                  % (n, s, rec["engine"], rec["seconds"],
                     sum(r["methods"]["decode"]["best"] for r in rec["runs"]), len(rec["runs"]),
                     sum(r["methods"]["greedy"]["best"] for r in rec["runs"]), len(rec["runs"])), flush=True)
    for n in names:
        rs = [recs[(n, s)] for s in scales]
        out["benchmarks"][n] = {"N": rs[0]["N"], "engines": "/".join(sorted({r["engine"] for r in rs})),
                                "scales": {str(float(s)): recs[(n, s)] for s in scales}, "summary": summarize(rs)}
    out["seconds"] = time.time() - t0
    write_json(args.out, out)
    (RESULTS / ("%s.md" % args.out)).write_text(markdown(out), encoding="utf-8")
    FIGURES.mkdir(exist_ok=True)
    plot_summary(out, FIGURES / ("%s.png" % args.out))
    plot_detail(out, FIGURES / ("%s_detail.png" % args.out))
    print("done in %.1fs" % out["seconds"])


if __name__ == "__main__":
    main()
