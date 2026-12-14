"""Noise-axis, noise-awareness and -log F studies: library options and end-to-end --quick runs."""
import dataclasses
import json
import math
import pathlib
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import baselines as B
import circuits
import evaluate as E
import loss as L
import sim
import train as T
from noise import NoiseParams

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import noise_tables as NT  # noqa: E402


def test_scaled_axes_matches_scaled_on_the_diagonal_and_separates_the_sources():
    base = NoiseParams()
    for s in (0.5, 1.0, 4.0):
        np.testing.assert_allclose(sim.noise_rates(base.scaled_axes(s, s))[0], sim.noise_rates(base.scaled(s))[0],
                                   rtol=1e-12)
    gate, idle = base.scaled_axes(gate=2.0), base.scaled_axes(inv_t1=2.0)
    assert (gate.p1, gate.p2, gate.gamma, gate.lam) == (2 * base.p1, 2 * base.p2, base.gamma, base.lam)
    assert (idle.p1, idle.p2, idle.T1_us, idle.T2_us) == (base.p1, base.p2, base.T1_us / 2, base.T2_us / 2)
    assert base.scaled_axes(0.0, 0.0).is_noiseless()
    split = base.scaled_axes(1.0, 1.0, 2.0)
    assert (split.T1_us, split.T2_us) == (base.T1_us, base.T2_us / 2)
    with pytest.raises(ValueError):
        base.scaled_axes(-1.0)
    with pytest.raises(ValueError):
        base.scaled_axes(1.0, 4.0, 1.0)


@pytest.mark.parametrize("name", NT.BENCHMARKS)
def test_schedule_fidelities_equal_single_schedule_simulation(name, monkeypatch):
    p = NT.problem(name)
    N = len(p.decisions)
    noise = NoiseParams().scaled_axes(2.0, 0.5)
    single = sim.discrete_fidelity
    with monkeypatch.context() as m:
        m.setattr(sim, "discrete_fidelity", None)
        fids = sim.schedule_fidelities(p, noise)
        np.testing.assert_allclose(sim.schedule_fidelities(p, NoiseParams.none()), 1.0, atol=1e-12)
    schedules = sim.all_schedules(N)
    for i in np.unique(np.linspace(0, 2 ** N - 1, 16).astype(int)):
        assert fids[i] == pytest.approx(single(p, schedules[i], noise), abs=1e-12)
    assert [tuple(row["d"]) for row in NT.table(name, noise)] == schedules


def test_schedule_fidelities_fall_back_to_single_runs(monkeypatch):
    p = circuits.bench2()
    noise = NoiseParams().scaled_axes(3.0, 0.25)
    fast = sim.schedule_fidelities(p, noise)
    barriered = [sim.discrete_fidelity(p, d, noise, barrier=True) for d in sim.all_schedules(2)]
    np.testing.assert_allclose(sim.schedule_fidelities(p, noise, barrier=True), barriered, atol=1e-12)
    monkeypatch.setattr(sim, "EXACT_STATE_BYTES", 0)
    sim._schedule_fidelities.cache_clear()
    slow = sim.schedule_fidelities(p, noise)
    np.testing.assert_allclose(slow, fast, atol=1e-12)
    held = dataclasses.replace(p, decisions=())
    np.testing.assert_allclose(sim.schedule_fidelities(held, noise), slow[:1], atol=1e-12)
    monkeypatch.undo()
    sim._schedule_fidelities.cache_clear()
    np.testing.assert_allclose(sim.schedule_fidelities(held, noise), slow[:1], atol=1e-12)


@pytest.mark.parametrize("name", ["toy", "bench2", "chain6"])
def test_brute_force_table_matches_per_schedule_evaluation(name):
    p = NT.problem(name)
    noise = NoiseParams()
    table = B.schedule_table(p, noise, sim.run_discrete)
    each = [E.evaluate(p, d, noise, sim.run_discrete) for d in E.all_schedules(p)]
    for row, one in zip(table, each):
        assert row == {**one, "fidelity": pytest.approx(one["fidelity"], abs=1e-12)}
    assert len(table) == len(each)


def test_log_fidelity_loss_and_its_gradient():
    p = circuits.bench2()
    noise = NoiseParams()
    engine = sim.soft_fidelity(p, noise, "v1")
    z = np.array([0.3, -0.7])

    def value(zz, kind):
        return float(L.total_loss(zz, p, noise, 0.1, engine=engine, fidelity_loss=kind))

    F = float(engine.value(1 / (1 + np.exp(-z)))[0])
    assert value(z, "-logF") - value(z, "1-F") == pytest.approx(-math.log(F) - (1 - F), abs=1e-12)
    assert value(z, "1-F") == float(L.total_loss(z, p, noise, 0.1, engine=engine))
    for kind in L.FIDELITY_LOSSES:
        grad = jax.grad(lambda zz: L.total_loss(zz, p, noise, 0.1, engine=engine, fidelity_loss=kind))(jnp.asarray(z))
        for i in range(2):
            step = np.eye(2)[i] * 1e-6
            assert grad[i] == pytest.approx((value(z + step, kind) - value(z - step, kind)) / 2e-6, abs=1e-6)
    with pytest.raises(ValueError):
        value(z, "log")


@pytest.mark.parametrize("kind", L.FIDELITY_LOSSES)
def test_flip_thresholds_bracket_the_brute_force_argmin(kind):
    rows = NT.table("overlap8", NoiseParams())
    flips = B.flip_thresholds(rows, 0.01, kind)
    assert flips
    for f in flips:
        below = B.argmin_table(rows, f["lam_a"] * (1 - 1e-6), 0.01, kind)
        above = B.argmin_table(rows, f["lam_a"] * (1 + 1e-6), 0.01, kind)
        assert (below["d"], above["d"]) == (f["from"], f["to"])
    with pytest.raises(ValueError):
        B.flip_thresholds(rows, 0.01, "log")


@pytest.mark.parametrize("name", ["toy", "bench2"])
def test_log_fidelity_sweep_matches_brute_force(name):
    p = circuits.BENCHMARKS[name]()
    rows = B.schedule_table(p, NoiseParams(), sim.run_discrete)
    flip = B.flip_thresholds(rows, 0.01, "-logF")[0]["lam_a"]
    lams = [flip / 3, flip / 1.5, flip * 1.5, flip * 3]
    res = T.sweep_lambda(p, scales=(1.0,), lam_as=lams, fidelity_loss="-logF", out=False)
    assert res["config"]["fidelity_loss"] == "-logF"
    for lam, r in zip(lams, res["runs"]["1.0"]["r"]):
        assert E.round_decisions(r) == B.brute_force(p, None, lam, table=rows, fidelity_loss="-logF")["argmin"]


@pytest.mark.parametrize("script,figures", [("noise_axes", ["{}_flips.png", "{}_schedules.png"]),
                                            ("noise_aware", ["{}.png"]), ("log_fidelity", ["{}.png"])])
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
        assert "**Hypothesis" in paths[1].read_text(encoding="utf-8")
        records = data["benchmarks"]
        if script == "noise_axes":
            for rec in records.values():
                assert len(rec["cells"]) == len(data["config"]["axis"]) ** 2
                assert all(t["misses_outside_band"] == 0 for t in rec["training"])
        elif script == "noise_aware":
            assert records["overlap8"]["summary"]["min depth"]["differ"] > 0
            assert records["toy"]["records"] == []
        else:
            assert all(rec["monotone"]["-logF"]["usable"] and rec["monotone"]["-logF"]["fine"]
                       for rec in records.values())
            for rec in records.values():
                assert rec["training"] and all(m["in_band"] for t in rec["training"] for m in t["misses"])
    finally:
        for p in paths:
            p.unlink(missing_ok=True)
