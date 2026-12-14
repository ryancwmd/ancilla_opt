"""End-to-end runs of each final-report experiment script on its --quick path."""
import json
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("script,figures", [("scaling", ["{}.png"]), ("robustness", ["{}.png"]),
                                            ("sensitivity", ["{}_lam_d.png", "{}_budget.png"]),
                                            ("beyond_brute_force", ["{}.png", "{}_detail.png"])])
def test_quick_run_writes_results_and_figures(script, figures):
    out = "test_quick_%s" % script
    paths = [ROOT / "results" / ("%s.json" % out), ROOT / "results" / ("%s.md" % out)] + \
        [ROOT / "figures" / f.format(out) for f in figures]
    try:
        proc = subprocess.run([sys.executable, str(ROOT / "experiments" / ("%s.py" % script)), "--quick", "--out", out],
                              cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert proc.returncode == 0, proc.stderr[-3000:]
        assert all(p.exists() for p in paths)
        data = json.loads(paths[0].read_text(encoding="utf-8"))
        assert data["config"]["quick"] is True
        if script == "scaling":
            runs = [r for fam in data["runs"].values() for r in fam]
            assert runs and all(r["v2_seconds"] > 0 and r["brute_seconds"] > 0 for r in runs)
        elif script == "robustness":
            for rec in data["benchmarks"].values():
                assert rec["summary"]["optimal"] == 1.0 and rec["v2_check"]["same_rounding"]
                assert rec["summary"]["decode_optimal"] == 1.0
                assert rec["summary"]["decode_max_evaluations"] <= 2 ** rec["N"]
        elif script == "beyond_brute_force":
            for rec in data["benchmarks"].values():
                for sc in rec["scales"].values():
                    for run in sc["runs"]:
                        ms = run["methods"]
                        assert run["reference"] == "exhaustive"
                        assert all(m["J"] >= ms["exhaustive"]["J"] - 1e-12 for m in ms.values())
                        assert ms["decode"]["J"] <= ms["rounding"]["J"] + 1e-12
                        assert ms["restarts@decode"]["evaluations"] <= ms["decode"]["evaluations"]
                        assert ms["exhaustive"]["evaluations"] == 2 ** rec["N"]
        else:
            rows = [r for rec in data["benchmarks"].values() for rs in rec["budget"].values() for r in rs]
            # At B = 1.5 the toy's two schedules nearly tie under -log F, and training takes the other one.
            assert rows and all(r["excess_J"] < 0.01 for r in rows)
    finally:
        for p in paths:
            p.unlink(missing_ok=True)
        shutil.rmtree(ROOT / "results" / "checkpoints" / out, ignore_errors=True)


def test_benchmarks_json_stores_tables_compactly():
    sys.path.insert(0, str(ROOT / "experiments"))
    import benchmarks as BM
    path = ROOT / "results" / "benchmarks.json"
    assert path.stat().st_size < 4 * 2 ** 20
    res = json.loads(path.read_text())
    for name, rec in res["benchmarks"].items():
        for sc in rec["scales"].values():
            rows = BM.table_rows(sc["table"])
            assert len(rows) == 2 ** len(rec["decisions"])
            assert BM.table_columns(rows) == sc["table"]
            assert all(0 <= r["fidelity"] <= 1 + 1e-12 for r in rows)
