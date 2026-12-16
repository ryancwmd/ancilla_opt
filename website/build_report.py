"""Build the standalone final report.

    uv run python website/build_report.py

Fills report_source.html's {{tokens}} from results/*.json and reqomp_adapter/results/*.json,
inlines every ../figures/*.png as a data URI, and writes website/report.html.
"""
from __future__ import annotations

import base64
import json
import math
import pathlib
import re
from datetime import date

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SITE = ROOT / "website"
SCALES = ("0.0", "0.5", "1.0", "2.0")
SMALL = ("toy", "bench2", "chain6", "chain10", "overlap8", "overlap9")
NAMES = {"toy": "toy", "bench2": "benchmark 2"}
METHODS = ("rounding", "decode", "greedy", "restarts@decode", "restarts@pipeline")
TESTS = 218
E4_EXAMPLE = "chain10"
E4_SCALES = ("0.25", "0.5", "1")


def load(name: str) -> dict:
    return json.loads((RESULTS / ("%s.json" % name)).read_text(encoding="utf-8"))


def scale_label(s: str) -> str:
    return "noiseless" if float(s) == 0 else "s = %g" % float(s)


def frac(a: int, b: int) -> str:
    return "%d/%d" % (a, b)


def span(values, fmt="%.2f") -> str:
    lo, hi = min(values), max(values)
    return fmt % lo if fmt % lo == fmt % hi else "%s-%s" % (fmt % lo, fmt % hi)


def table(head, rows, classes=None) -> str:
    th = "".join('<th class="l">%s</th>' % h if i == 0 or (classes and classes[i] == "l") else "<th>%s</th>" % h
                 for i, h in enumerate(head))
    body = []
    for r in rows:
        if isinstance(r, str):
            body.append('<tr class="group"><td colspan="%d">%s</td></tr>' % (len(head), r))
            continue
        cells = []
        for i, c in enumerate(r):
            cls = "num" if i else ""
            if isinstance(c, tuple):
                c, extra = c
                cls = (cls + " " + extra).strip()
            if classes and classes[i] == "l":
                cls = cls.replace("num", "").strip()
            cells.append('<td class="%s">%s</td>' % (cls, c) if cls else "<td>%s</td>" % c)
        body.append("<tr>%s</tr>" % "".join(cells))
    return ('<div class="table-wrap"><table><thead><tr>%s</tr></thead><tbody>%s</tbody></table></div>'
            % (th, "".join(body)))


def noise_text(cfg) -> str:
    n = cfg["noise"]["1.0"]
    p3 = 1 - (1 - n["p2"]) ** 6
    return ("p<sub>1</sub> = %g, p<sub>2</sub> = %g, p<sub>3</sub> = 1 − (1 − p<sub>2</sub>)<sup>6</sup> ≈ %.4f "
            "(one- to three-qubit gates), t<sub>layer</sub> = %g µs, T<sub>1</sub> = %g µs, T<sub>2</sub> = %g µs"
            % (n["p1"], n["p2"], p3, n["t_layer_us"], n["T1_us"], n["T2_us"]))


def schedule_rows(name: str) -> list[dict]:
    return [r for r in load("%s_logF_table" % name)["rows"] if not r["schedule"].startswith("reqomp")]


def schedule_label(row: dict, ids: list[str]) -> str:
    if not row["schedule"].startswith("d = "):
        return row["schedule"]
    freed = [i for i, bit in zip(ids, row["d"]) if bit]
    what = "free both" if len(freed) == len(ids) > 1 else "free " + ", ".join(freed)
    return "%s (%s)" % (row["schedule"], what)


def bench2_table() -> str:
    ids = load("bench2_logF_table")["config"]["decision_ids"]
    head = ["schedule", "peak<br>ancillas", "physical<br>qubits", "depth<br>(layers)", "2q-equiv.<br>gates"] + \
           ["F<br>%s" % scale_label(s) for s in SCALES]
    rows = [[schedule_label(r, ids), r["peak_ancillas"], r["physical_qubits"], r["depth"], r["two_qubit_equiv"]] +
            ["%.4f" % r["fidelity"][s] for s in SCALES] for r in schedule_rows("bench2")]
    return table(head, rows)


def toy_costs() -> dict:
    rows = schedule_rows("toy")
    hold = next(r for r in rows if r["schedule"] == "hold, reassigned")
    free = next(r for r in rows if list(r["d"]) == [1])
    return {"toy_qubits_saved": str(hold["physical_qubits"] - free["physical_qubits"]),
            "toy_extra_depth": str(free["depth"] - hold["depth"]),
            "toy_extra_2q": str(free["two_qubit_equiv"] - hold["two_qubit_equiv"])}


def flip_check() -> str:
    head = ["circuit", "noise", "log(F<sub>hold</sub> / F<sub>free</sub>)", "extra depth", "predicted λ<sub>a</sub>*",
            "brute-force flip"]
    rows = []
    for name in ("toy", "bench2"):
        res = load("%s_logF" % name)
        lam_d = res["config"]["lam_d"]
        n = len(res["config"]["decision_ids"])
        sched = schedule_rows(name)
        hold = next(r for r in sched if r["schedule"] == "hold, reassigned")
        free = next(r for r in sched if list(r["d"]) == [1] * n)
        for s in SCALES:
            gap = math.log(hold["fidelity"][s] / free["fidelity"][s])
            dd = free["depth"] - hold["depth"]
            pred = (gap + lam_d * dd) / (hold["peak_ancillas"] - free["peak_ancillas"])
            brute = res["brute_force"]["flip_thresholds"][s][0]["lam_a"]
            rows.append([NAMES[name], scale_label(s), "%.4f" % gap, dd, "%.4f" % pred, "%.4f" % brute])
    return table(head, rows, ["l", "l", "", "", "", ""])


def sweep_counts(key: str) -> tuple[int, int]:
    good = total = 0
    for name in ("toy", "bench2"):
        res = load("%s_logF" % name)
        n = len(res["config"]["sweep_lams"]) * len(res["config"]["noise_scales"])
        good += n - sum(len(v) for v in res[key].values())
        total += n
    return good, total


def flips(name: str) -> str:
    res = load("%s_logF" % name)
    return ", ".join("%.3f" % res["brute_force"]["flip_thresholds"][s][0]["lam_a"] for s in SCALES)


def e4_tokens() -> dict:
    lf = load("log_fidelity")
    ex = {"%g" % float(row["scale"]): row for row in lf["benchmarks"][E4_EXAMPLE]["exact"]}
    first = lambda s, k: ex[s]["losses"][k]["flips"][0]["lam_a"]
    mono = {k: sum(b["monotone"][k]["usable"] for b in lf["benchmarks"].values()) for k in ("1-F", "-logF")}
    nb = len(lf["benchmarks"])
    trained = {k: [sum(t[f] for b in lf["benchmarks"].values() for t in b["training"] if t["loss"] == k)
                   for f in ("optimal", "runs")] for k in ("1-F", "-logF")}
    return {"e4_1f": " → ".join("%.3f" % first(s, "1-F") for s in E4_SCALES),
            "e4_log": " → ".join("%.3f" % first(s, "-logF") for s in E4_SCALES),
            "e4_fhold": "%.2f" % ex[E4_SCALES[-1]]["F_hold"],
            "e4_diff": " → ".join("%.3f" % (ex[s]["F_hold"] - ex[s]["losses"]["1-F"]["F_low_peak"])
                                  for s in E4_SCALES[1:]),
            "e4_ratio": " → ".join("%.3f" % math.log(ex[s]["F_hold"] / ex[s]["losses"]["-logF"]["F_low_peak"])
                                   for s in E4_SCALES[1:]),
            "e4_mono_log": frac(mono["-logF"], nb), "e4_mono_1f": frac(mono["1-F"], nb),
            "e4_train_log": frac(*trained["-logF"]), "e4_train_1f": frac(*trained["1-F"])}


def robust_tokens() -> dict:
    rb = load("robustness_logF")
    rows, grid = [], {}
    for name, rec in rb["benchmarks"].items():
        s = rec["summary"]
        rows.append([NAMES.get(name, name), rec["N"], s["runs"], "%.3f" % s["optimal"],
                     ("%.3f" % s["decode_optimal"], "hi"), "%d → %d" % (s["outside_band"], s["decode_outside_band"]),
                     "%.3f → %.3f" % (s["max_excess_J"], s["decode_max_excess_J"]),
                     "%.1f" % s["decode_mean_evaluations"], 2 ** rec["N"]])
        for sc in rec["scales"].values():
            for h in sc["hyper"]:
                key = (tuple(h["beta"]), h["lr"], h["steps"])
                g = grid.setdefault(key, [0.0, 0.0, 0])
                g[0] += h["optimal"] * h["runs"]
                g[1] += h["decode_optimal"] * h["runs"]
                g[2] += h["runs"]
    head = ["circuit", "<i>N</i>", "runs", "rounding<br>optimal", "decoding<br>optimal",
            "misses outside band<br>(rounding → decoding)", "worst excess <i>J</i><br>(rounding → decoding)",
            "decoding<br>evaluations (mean)", "brute force<br>evaluations"]
    allrows = [r for rec in rb["benchmarks"].values() for sc in rec["scales"].values()
               for runs in sc["runs"].values() for r in runs]
    bm = load("benchmarks")["benchmarks"]
    works = lambda name, s: bm[name]["scales"][s]["hold_all_reassigned"]["fidelity"] >= 0.1
    split = {True: [], False: []}
    for name, rec in rb["benchmarks"].items():
        for s, sc in rec["scales"].items():
            split[works(name, s)] += [r for runs in sc["runs"].values() for r in runs]
    share = lambda rs, k: "%.1f%%" % (100.0 * sum(r[k] for r in rs) / len(rs))
    floor = sorted({"%s at %s (hold-all F = %.3f)" % (NAMES.get(n, n), scale_label(s),
                                                     bm[n]["scales"][s]["hold_all_reassigned"]["fidelity"])
                    for n, rec in rb["benchmarks"].items() for s, sc in rec["scales"].items()
                    if not works(n, s) and any(not r["decode_optimal"] for runs in sc["runs"].values() for r in runs)})
    o9 = [r["decode_excess_J"] for s, sc in rb["benchmarks"]["overlap9"]["scales"].items() if works("overlap9", s)
          for runs in sc["runs"].values() for r in runs if not r["decode_optimal"]]
    o8 = rb["benchmarks"]["overlap8"]["scales"]["0.0"]["all_starts"]
    misses = {}
    for rec in rb["benchmarks"].values():
        for k, v in rec["summary"]["decode_miss_types"].items():
            misses[k] = misses.get(k, 0) + v
    return {"robust_table": table(head, rows),
            "r2_runs": str(next(iter(rb["benchmarks"].values()))["summary"]["runs"]),
            "r2_round_all": "%.3f" % (sum(r["optimal"] for r in allrows) / len(allrows)),
            "r2_decode_all": "%.3f" % (sum(r["decode_optimal"] for r in allrows) / len(allrows)),
            "r2_decode_range": span([rec["summary"]["decode_optimal"] for rec in rb["benchmarks"].values()], "%.3f"),
            "r2_round_range": span([rec["summary"]["optimal"] for rec in rb["benchmarks"].values()], "%.3f"),
            "r2_out_round": str(sum(rec["summary"]["outside_band"] for rec in rb["benchmarks"].values())),
            "r2_out_decode": str(sum(rec["summary"]["decode_outside_band"] for rec in rb["benchmarks"].values())),
            "r2_hyper": "rounding is optimal in %s%% of runs and decoding in %s%%, across all 27 settings"
                        % (span([100 * g[0] / g[2] for g in grid.values()], "%.1f"),
                           span([100 * g[1] / g[2] for g in grid.values()], "%.1f")),
            "r2_ok_decode": share(split[True], "decode_optimal"), "r2_ok_round": share(split[True], "optimal"),
            "r2_floor_decode": share(split[False], "decode_optimal"), "r2_floor": " and ".join(floor),
            "r2_o9_excess": "%.3f" % max(o9) if o9 else "0",
            "r2_o8_noiseless": "%.0f%%" % (100 * o8["optimal"]),
            "r2_o8_noiseless_decode": "%.0f%%" % (100 * o8["decode_optimal"]),
            "r2_miss_joint": str(misses.get("joint_peak", 0)), "r2_miss_same": str(misses.get("same_peak", 0)),
            "r2_miss_single": str(misses.get("single_flip_peak", 0)),
            "r2_decode_evals": span([rec["summary"]["decode_mean_evaluations"] for rec in rb["benchmarks"].values()],
                                    "%.0f")}


def beyond_tokens() -> dict:
    bb = load("beyond_brute_force_logF")
    rows, totals, settings = [], {m: 0 for m in METHODS}, 0
    vs = {}
    greedy_high = greedy_miss = 0
    greedy_max = 0.0
    pipe, gcost = [], []
    for name, rec in bb["benchmarks"].items():
        s = rec["summary"]
        n = s["decode"]["settings"]
        settings += n
        for m in METHODS:
            totals[m] += round(s[m]["best"] * n)
        for other, v in s["decode_vs"].items():
            acc = vs.setdefault(other, {"better": 0, "worse": 0, "tied": 0})
            for k in acc:
                acc[k] += v[k]
        greedy_high += s["greedy"]["misses_peak_above_reference"]
        greedy_miss += s["greedy"]["misses"]
        greedy_max = max(greedy_max, s["greedy"]["max_excess_J"])
        pipe.append(s["decode"]["mean_pipeline_eval_equivalents"])
        gcost.append(s["greedy"]["mean_evaluations"])
        cells = [(("%.2f" % s[m]["best"]), "hi" if s[m]["best"] >= 0.999 else "") for m in METHODS]
        rows.append([name, rec["N"]] + cells + ["%.0f" % s["decode"]["mean_pipeline_eval_equivalents"],
                                                "%.0f" % s["greedy"]["mean_evaluations"], 2 ** rec["N"]])
    head = ["circuit", "<i>N</i>", "rounding", "trained +<br>decoding", "greedy", "restarts,<br>decoding's budget",
            "restarts,<br>pipeline's budget", "trained + decoding<br>cost (eval. equiv.)", "greedy cost<br>(evals)",
            "2<sup><i>N</i></sup>"]
    tok = {"beyond_table": table(head, rows), "r3_settings": str(settings),
           "r3_lams": "{" + ", ".join("%g" % x for x in bb["config"]["lams"]) + "}",
           "r3_greedy_high": frac(greedy_high, greedy_miss), "r3_greedy_max": "%.2f" % greedy_max,
           "r3_pipe_cost": span(pipe, "%.0f"), "r3_greedy_cost": span(gcost, "%.0f")}
    miss_f = [r["methods"]["decode"]["fidelity"] for rec in bb["benchmarks"].values()
              for sc in rec["scales"].values() for r in sc["runs"] if r["methods"]["decode"]["J"] - r["reference_J"] > 1e-9]
    slow = max(((name, sc["train_seconds_per_run"]) for name, rec in bb["benchmarks"].items()
                for sc in rec["scales"].values()), key=lambda x: x[1])
    tok.update({"r3_miss_f": "%.3f" % max(miss_f), "r3_slow_name": NAMES.get(slow[0], slow[0]),
                "r3_slow_min": "%.0f" % (slow[1] / 60), "r3_slow_n": str(bb["benchmarks"][slow[0]]["N"]),
                "r3_slow_brute": str(2 ** bb["benchmarks"][slow[0]]["N"])})
    for m in METHODS:
        tok["r3_%s" % m.replace("@", "_")] = frac(totals[m], settings)
    for other, v in vs.items():
        tok["r3_vs_%s" % other.replace("@", "_")] = "better in %d, worse in %d, tied in %d" % (
            v["better"], v["worse"], v["tied"])
        tok["r3_vs_%s_better" % other.replace("@", "_")] = "%d settings and worse in %d" % (v["better"], v["worse"])
    tok["r3_decode_miss"] = str(len(miss_f))
    return tok


def explained(values, labels) -> float:
    mean = sum(values) / len(values)
    total = sum((v - mean) ** 2 for v in values)
    groups = {}
    for v, lab in zip(values, labels):
        groups.setdefault(lab, []).append(v)
    within = sum(sum((v - sum(g) / len(g)) ** 2 for v in g) for g in groups.values())
    return 1.0 - within / total if total else 1.0


def axes_tokens() -> dict:
    ax = load("noise_axes_logF")
    axis = ax["config"]["axis"]
    usable = 0.1
    r2, best, same, rises, train = {}, {}, 0, {"gate": [], "idle": []}, [0, 0, 0, 0]
    for b in ax["benchmarks"].values():
        cell = {(c["gate"], c["idle"]): c for c in b["cells"]}
        ok = [c for c in b["cells"] if c["F_hold"] >= usable]
        gi = [axis.index(c["gate"]) for c in ok]
        ii = [axis.index(c["idle"]) for c in ok]
        flips = [c["first_flip"] for c in ok]
        groups = {"ratio": [i - g for g, i in zip(gi, ii)], "strength": [i + g for g, i in zip(gi, ii)],
                  "gate": gi, "idle": ii}
        ev = {k: explained(flips, v) for k, v in groups.items()}
        for k, v in ev.items():
            r2.setdefault(k, []).append(v)
        top = max(ev, key=ev.get)
        best[top] = best.get(top, 0) + 1
        same += len({c["schedule"] for c in ok}) == 1
        for a, b2 in zip(axis, axis[1:]):
            for x in axis:
                for kind, lo, hi in (("idle", (x, a), (x, b2)), ("gate", (a, x), (b2, x))):
                    if cell[lo]["F_hold"] >= usable and cell[hi]["F_hold"] >= usable:
                        rises[kind].append(cell[hi]["first_flip"] >= cell[lo]["first_flip"] - 1e-12)
        for t in b["training"]:
            k = 0 if cell[(t["gate"], t["idle"])]["F_hold"] >= usable else 2
            train[k] += t["optimal"]
            train[k + 1] += t["runs"]
    n = len(ax["benchmarks"])
    rate = lambda xs: 100.0 * sum(xs) / len(xs)
    per_bench_idle = []
    for b in ax["benchmarks"].values():
        cell = {(c["gate"], c["idle"]): c for c in b["cells"]}
        xs = [cell[(x, b2)]["first_flip"] >= cell[(x, a)]["first_flip"] - 1e-12 for a, b2 in zip(axis, axis[1:])
              for x in axis if cell[(x, a)]["F_hold"] >= usable and cell[(x, b2)]["F_hold"] >= usable]
        per_bench_idle.append(rate(xs))
    return {"r4a_ratio": span([100 * v for v in r2["ratio"]], "%.0f"),
            "r4a_gate_r2": span([100 * v for v in r2["gate"]], "%.0f"),
            "r4a_strength_r2": span([100 * v for v in r2["strength"]], "%.0f"),
            "r4a_best_ratio": frac(best.get("ratio", 0), n), "r4a_best_gate": frac(best.get("gate", 0), n),
            "r4a_best_strength": frac(best.get("strength", 0), n), "r4a_same": frac(same, n),
            "r4a_gate_up": "%.0f%%" % rate(rises["gate"]), "r4a_idle_up": span(per_bench_idle, "%.0f") + "%",
            "r4a_train_ok": frac(train[0], train[1]), "r4a_train_floor": frac(train[2], train[3]),
            "r4a_train_floor_1f": frac(*floor_training("noise_axes"))}


def floor_training(name: str) -> tuple[int, int]:
    good = total = 0
    for b in load(name)["benchmarks"].values():
        cell = {(c["gate"], c["idle"]): c for c in b["cells"]}
        for t in b["training"]:
            if cell[(t["gate"], t["idle"])]["F_hold"] < 0.1:
                good += t["optimal"]
                total += t["runs"]
    return good, total


def aware_tokens() -> dict:
    na = load("noise_aware")
    per = {k: v["summary"]["min depth"]["usable"] for k, v in na["benchmarks"].items()}
    gains = {k: v["measurable_differ"] + v["measurable_tie"] for k, v in per.items()}
    return {"r4b_total": str(sum(gains.values())),
            "r4b_where": ", ".join("%d on %s" % (v, k) for k, v in gains.items() if v),
            "r4b_none": ", ".join(NAMES.get(k, k) for k, v in gains.items() if not v),
            "r4b_outside": str(sum(v["measurable_differ"] for v in per.values())),
            "r4b_max": "%.3f" % max(v["max_gain"] for v in per.values())}


def sensitivity_tokens() -> dict:
    se = load("sensitivity_logF")
    budget = [r["optimal"] for rec in se["benchmarks"].values() for rs in rec["budget"].values() for r in rs]
    fr = [(name, s, ld, v["optimal_fraction"]) for name, rec in se["benchmarks"].items()
          for s, per in rec["lam_d"].items() for ld, v in per.items()]
    low = [f for f in fr if f[3] < 0.95]
    miss = [(name, s, r) for name, rec in se["benchmarks"].items() for s, rs in rec["budget"].items() for r in rs
            if not r["optimal"]]
    tie = sum(name.startswith("overlap") and float(s) == 0 for name, s, _ in miss)
    strict = sum(r["trained_peak"] < r["brute_force_peak"] for _, _, r in miss)
    return {"r5_budget": frac(sum(budget), len(budget)), "r5_miss": str(len(miss)), "r5_miss_tie": str(tie),
            "r5_miss_strict": str(strict), "r5_miss_other": str(len(miss) - tie - strict),
            "r5_lamd_ok": frac(len(fr) - len(low), len(fr)),
            "r5_lamd_min": "%.2f" % min(f[3] for f in fr),
            "r5_lamd_low": ", ".join(sorted({"%s at %s" % (NAMES.get(n, n), scale_label(s)) for n, s, _, _ in low}))
                           or "none"}


def scaling_tokens() -> dict:
    sc = load("scaling")["runs"]
    by = {r["problem"]: r for fam in sc.values() for r in fam}
    v1 = [r["v1_seconds"] for fam in sc.values() for r in fam if r.get("v1_seconds")]
    bf = [r["brute_seconds"] for fam in sc.values() for r in fam if r.get("brute_seconds")]
    ov = sc["overlap"][-1]
    chain = [r for r in sc["chain"] if "brute_seconds" in r]
    lose = max((r for r in chain if r["brute_seconds"] < r["v2_seconds"]), key=lambda r: r["N"])
    win = min((r for r in chain if r["brute_seconds"] > r["v2_seconds"]), key=lambda r: r["N"])
    bb = load("beyond_brute_force_logF")["benchmarks"]["overlap15"]
    o15 = bb["scales"]["1.0"]
    return {"r6_lose_n": str(lose["N"]), "r6_lose_v2": "%.0f" % lose["v2_seconds"],
            "r6_lose_bf": "%.0f" % lose["brute_seconds"], "r6_win_n": str(win["N"]),
            "r6_win_v2": "%.0f" % win["v2_seconds"], "r6_win_bf": "%.0f" % win["brute_seconds"],
            "r6_bf_growth": "%.0f" % (win["brute_seconds"] / lose["brute_seconds"]),
            "r6_v2_growth": "%.1f" % (win["v2_seconds"] / lose["v2_seconds"]),
            "r6_o15_bf_min": "%.0f" % (2 ** bb["N"] * o15["eval_seconds_median"] / 60),
            "r6_o15_train": "%.0f" % (o15["train_seconds_per_run"] * 300 / o15["steps"]),"r6_chain2": "%.0f" % by["chain2"]["v2_seconds"], "r6_chain20": "%.0f" % by["chain20"]["v2_seconds"],
            "r6_overlap_v2": "%.0f" % ov["v2_seconds"], "r6_overlap_n": str(ov["N"]),
            "r6_v1": span(v1, "%.1f"), "r6_brute": span(bf, "%.1f"),
            "r6_match": frac(sum(bool(r.get("v2_matches_brute")) for fam in sc.values() for r in fam
                                 if r.get("brute_seconds")),
                             sum(1 for fam in sc.values() for r in fam if r.get("brute_seconds")))}


def reqomp_tokens() -> dict:
    bm = load("benchmarks")["benchmarks"]
    rows = []
    for name in SMALL:
        sc = bm[name]["scales"]["1.0"]
        cols = sc["table"]["columns"]
        sched = [dict(zip(cols, r)) for r in sc["table"]["rows"]]
        hold = sc["hold_all_reassigned"]
        low_peak = min(r["peak_ancillas"] for r in sched)
        best_low = max((r for r in sched if r["peak_ancillas"] == low_peak), key=lambda r: r["fidelity"])
        runs = json.loads((ROOT / "reqomp_adapter" / "results" / ("%s.json" % name)).read_text(encoding="utf-8"))["runs"]
        rq = min(runs, key=lambda r: (r["qubits"], -r["fidelity_1.0"]))
        same = len({(r["qubits"], r["depth"], r["two_qubit_equiv"]) for r in runs}) == 1 and len(runs) > 1
        fewest = min(best_low["physical_qubits"], rq["qubits"])
        top = max(f for q, f in ((best_low["physical_qubits"], best_low["fidelity"]), (rq["qubits"], rq["fidelity_1.0"]))
                  if q == fewest)
        mark = lambda f: ("%.3f" % f, "hi") if abs(f - top) < 1e-12 else "%.3f" % f
        rows.append([NAMES.get(name, name), hold["physical_qubits"], hold["depth"], "%.3f" % hold["fidelity"],
                     best_low["physical_qubits"], best_low["depth"], mark(best_low["fidelity"]),
                     rq["qubits"], rq["depth"], mark(rq["fidelity_1.0"]), "budget ignored" if same else ""])
    head = ["circuit", "hold all:<br>qubits", "depth", "F", "fewest qubits:<br>qubits", "depth", "F",
            "Reqomp:<br>qubits", "depth", "F", "note"]
    return {"reqomp_table": table(head, rows, ["l"] + [""] * 9 + ["l"])}


def inline_figures(html: str) -> str:
    def repl(m):
        data = base64.b64encode((FIGURES / m.group(1)).read_bytes()).decode("ascii")
        return 'src="data:image/png;base64,%s"' % data
    return re.sub(r'src="\.\./figures/([\w.-]+\.png)"', repl, html)


def main():
    toy = load("toy_logF")["config"]
    tokens = {"date": date.today().strftime("%B %d, %Y").replace(" 0", " "), "tests": str(TESTS),
              "lam_d": "%g" % toy["lam_d"], "steps": str(toy["steps"]), "noise": noise_text(toy),
              "lam_top": "%g" % toy["sweep_lams"][-1], "bench2_table": bench2_table(), "flip_check": flip_check(),
              "bench2_flips": flips("bench2"), "toy_flips": flips("toy"),
              "r1_matches": frac(*sweep_counts("mismatches")), "r1_rounding": frac(*sweep_counts("rounding_mismatches")),
              "landscape_flip": "λ<sub>a</sub> = %.3f" % load("bench2_landscape_logF")["flip_thresholds"][0]["lam_a"]}
    tokens.update(toy_costs())
    tokens.update(e4_tokens())
    tokens.update(aware_tokens())
    tokens.update(scaling_tokens())
    for part in (reqomp_tokens, robust_tokens, beyond_tokens, axes_tokens, sensitivity_tokens):
        tokens.update(part())
    html = (SITE / "report_source.html").read_text(encoding="utf-8")
    for key, value in tokens.items():
        html = html.replace("{{%s}}" % key, value)
    left = sorted(set(re.findall(r"\{\{\w+\}\}", html)))
    if left:
        raise SystemExit("unfilled tokens: %s" % left)
    html = inline_figures(html)
    out = SITE / "report.html"
    out.write_text(html, encoding="utf-8")
    print("wrote %s (%.0f KB)" % (out, out.stat().st_size / 1024))
    return tokens


if __name__ == "__main__":
    main()
