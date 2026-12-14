"""Build the standalone final-experiments report.

    uv run python website/build_final.py

Fills final_experiments_source.html's {{tokens}} from results/*.md, results/*.json and
reqomp_adapter/results/*.json, inlines the figures it names as data URIs, and writes
website/final_experiments.html.
"""
import base64
import json
import re
import subprocess
from datetime import date
from pathlib import Path

root = Path(__file__).resolve().parents[1]
tpl = (root / "website" / "final_experiments_source.html").read_text(encoding="utf-8")
out = root / "website" / "final_experiments.html"


def md_table(text, header_start):
    lines = text.splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith(header_start))
    rows = []
    for l in lines[i + 2:]:
        if not l.startswith("|"):
            break
        rows.append([c.strip() for c in l.strip().strip("|").split("|")])
    return rows


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


def fmt(x):
    return "n/a" if x is None else f"{x:.1f}"


scaling = md_table((root / "results/scaling.md").read_text(encoding="utf-8"), "| family")


def scaling_rows(family):
    html = []
    for r in scaling:
        if r[0] != family:
            continue
        name, N, group, v2, v1, bf = r[1], r[2], r[4], num(r[6]), num(r[7]), num(r[8])
        fastest = min(x for x in (v2, v1, bf) if x is not None)
        cells = []
        for x in (v2, v1, bf):
            cls = "best" if x is not None and x == fastest else ""
            cells.append(f'<td class="{cls}" data-v="{x if x is not None else 1e9}">{fmt(x)}</td>')
        html.append(f"<tr><td>{name}</td><td>{N}</td><td>{group}</td>{''.join(cells)}</tr>")
    return "\n".join(html)


robust = md_table((root / "results/robustness.md").read_text(encoding="utf-8"), "| benchmark | N | runs")
robust_html = []
for r in robust:
    ro, de = float(r[4]), float(r[6])
    cls = "best" if de > ro else ""
    robust_html.append(
        f"<tr><td>{r[0]}</td><td>{r[1]}</td><td>{ro:.3f}</td><td class=\"{cls}\">{de:.3f}</td>"
        f"<td>{r[9]} &rarr; {r[10]}</td><td>{r[7]} &rarr; {r[8]}</td><td>{r[11].split('/')[0].strip()}</td><td>{r[12]}</td></tr>")

def beyond_rows(name):
    by = {}
    for r in md_table((root / f"results/{name}.md").read_text(encoding="utf-8"), "| benchmark | N | method"):
        by.setdefault((r[0], r[1]), {})[r[2]] = r
    return by


# -log F where it was run; benchmarks run only under 1 - F are marked.
by = beyond_rows("beyond_brute_force_logF")
for (b, N), m in beyond_rows("beyond_brute_force").items():
    if (b, N) not in by:
        by[(b + " (1 &minus; F)", N)] = m
beyond_html = []
for (b, N), m in by.items():
    def share(k):
        v = float(m[k][3])
        cls = "best" if v >= 0.999 else ("worse" if v < 0.6 else "")
        return f'<td class="{cls}">{v:.2f}</td>'
    pipe = m["decode"][9].split(" ")[0]
    beyond_html.append(
        f"<tr><td>{b}</td><td>{N}</td>{share('rounding')}{share('decode')}{share('greedy')}"
        f"{share('restarts@decode')}{share('restarts@pipeline')}<td>{pipe}</td><td>{m['greedy'][7]}</td></tr>")

beyond_json = json.loads((root / "results/beyond_brute_force_logF.json").read_text(encoding="utf-8"))
settings = []
for b, rec in beyond_json["benchmarks"].items():
    hold_peak = {"chain": 2, "overl": 3}[b[:5]]
    for s, sc in rec["scales"].items():
        settings += [(float(s), run["reference_peak"] < hold_peak, run["methods"]) for run in sc["runs"]]
regimes_html = []
for label, keep in (("all", lambda s, lower: True), ("best schedule lowers the peak", lambda s, lower: lower),
                    ("best schedule keeps the peak", lambda s, lower: not lower), ("noise up to s = 1", lambda s, lower: s <= 1),
                    ("noise s = 2", lambda s, lower: s == 2)):
    ms = [m for s, lower, m in settings if keep(s, lower)]
    cells = "".join(f"<td>{sum(m[k]['best'] for m in ms)}</td>"
                    for k in ("rounding", "decode", "greedy", "restarts@decode", "restarts@pipeline"))
    regimes_html.append(f'<tr><td class="l">{label}</td><td>{len(ms)}</td>{cells}</tr>')

headline_html = []
for b in ("toy", "bench2"):
    for suffix, loss in (("", "&minus;log F"), ("_1mF", "1 &minus; F")):
        res = json.loads((root / f"results/{b}{suffix}.json").read_text(encoding="utf-8"))
        flips = res["brute_force"]["flip_thresholds"]
        points = sum(len(x["rounded"]) for x in res["sweep"].values())
        wrong = sum(len(x) for x in res["rounding_mismatches"].values())
        headline_html.append(f"<tr><td>{b}</td><td class=\"l\">{loss}</td>" + "".join(
            f"<td>{flips[s][0]['lam_a']:.4f}</td>" for s in ("0.0", "0.5", "1.0", "2.0"))
            + f"<td>{points - wrong} / {points}</td></tr>")

bench_md = (root / "results/benchmarks.md").read_text(encoding="utf-8")
scales = ["0.0", "0.5", "1.0", "2.0"]
labels = {"0.0": "noiseless", "0.5": "s = 0.5", "1.0": "s = 1", "2.0": "s = 2"}
benches = ["toy", "bench2", "chain6", "chain10", "overlap8", "overlap9"]


def our_rows(name):
    sec = bench_md.split(f"## {name} (")[1].split("\n## ")[0]
    picked = []
    for r in md_table(sec, "| schedule"):
        if r[0].startswith("d = ") and set(r[0][4:]) == {"0"}:
            continue
        picked.append({"schedule": r[0], "qubits": int(r[2]), "peak": int(r[1]), "depth": int(r[3]),
                       "q2": int(r[4]), "F": {s: float(r[5 + i]) for i, s in enumerate(scales)}})
    return picked


tabs, tables = [], []
for s in scales:
    tabs.append(f'<button class="{"on" if s == "1.0" else ""}" data-show="rq-{s}">{labels[s]}</button>')
    body = []
    for b in benches:
        rq = json.loads((root / f"reqomp_adapter/results/{b}.json").read_text(encoding="utf-8"))["runs"]
        seen, rqs = set(), []
        for r in rq:
            k = (r["qubits"], r["depth"], r["two_qubit_equiv"])
            if k in seen:
                continue
            seen.add(k)
            rqs.append({"schedule": f"Reqomp (budget {r['budget']})", "qubits": r["qubits"],
                        "peak": r.get("peak_ancillas", ""), "depth": r["depth"], "q2": r["two_qubit_equiv"],
                        "F": {sc: r[f"fidelity_{sc}"] for sc in scales}, "rq": True})
        allrows = our_rows(b) + rqs
        best = max(x["F"][s] for x in allrows)
        for j, x in enumerate(allrows):
            first = f'<td rowspan="{len(allrows)}" style="font-weight:650">{b}</td>' if j == 0 else ""
            fcls = "best" if s != "0.0" and abs(x["F"][s] - best) < 1e-9 else ""
            body.append(f'<tr class="{"reqomp" if x.get("rq") else ""}">{first}<td class="l">{x["schedule"]}</td>'
                        f'<td>{x["qubits"]}</td><td>{x["peak"]}</td><td>{x["depth"]}</td><td>{x["q2"]}</td>'
                        f'<td class="{fcls}">{x["F"][s]:.4f}</td></tr>')
    tables.append(
        f'<div class="scroll" id="rq-{s}" {"" if s == "1.0" else "hidden"}><table><thead><tr>'
        '<th class="nosort l">benchmark</th><th class="nosort l">schedule</th><th class="nosort">physical qubits</th>'
        '<th class="nosort">peak ancillas</th><th class="nosort">depth</th><th class="nosort">2q-equiv</th>'
        f'<th class="nosort">F ({labels[s]})</th></tr></thead><tbody>' + "\n".join(body) + "</tbody></table></div>")

head = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
html = (tpl.replace("{{SCALING_CHAIN}}", scaling_rows("chain"))
        .replace("{{SCALING_OVERLAP}}", scaling_rows("overlap"))
        .replace("{{ROBUST}}", "\n".join(robust_html))
        .replace("{{BEYOND}}", "\n".join(beyond_html))
        .replace("{{BEYOND_REGIMES}}", "\n".join(regimes_html))
        .replace("{{HEADLINE}}", "\n".join(headline_html))
        .replace("{{RQ_TABS}}", "".join(tabs))
        .replace("{{RQ_TABLES}}", "\n".join(tables))
        .replace("{{HEAD}}", head)
        .replace("{{DATE}}", date.today().strftime("%B %d, %Y").replace(" 0", " ")))
for name in set(re.findall(r"\{\{IMG:([^}]+)\}\}", html)):
    data = base64.b64encode((root / "figures" / name).read_bytes()).decode()
    html = html.replace("{{IMG:" + name + "}}", "data:image/png;base64," + data)
left = re.findall(r"\{\{[^}]+\}\}", html)
assert not left, left
out.write_text(html, encoding="utf-8")
print(out, len(html) // 1024, "KB")
