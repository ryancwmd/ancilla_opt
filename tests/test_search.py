import numpy as np
import pytest

import baselines as B
import circuits
import evaluate as E
import search as S
import sim
from noise import NoiseParams


@pytest.fixture(scope="module")
def overlap8():
    p = circuits.overlap8()
    noise = NoiseParams.none()
    return p, noise, B.schedule_table(p, noise, sim.run_discrete)


@pytest.fixture(scope="module")
def chain6_noisy():
    p = circuits.chain6()
    noise = NoiseParams()
    return p, noise, B.schedule_table(p, noise, sim.run_discrete)


def test_objective_matches_brute_force_objective(chain6_noisy):
    p, noise, table = chain6_noisy
    store = S.FidelityStore(p, noise)
    obj = S.Objective(store, 0.07, 0.01)
    depth0 = table[0]["depth"]
    for row in table[::5]:
        assert obj(row["d"]) == pytest.approx(B.objective(row, depth0, 0.07, 0.01), abs=1e-12)
    assert obj.evaluations == len(table[::5]) == store.simulated


@pytest.mark.parametrize("kind,lam_a", [("1-F", 0.01), ("1-F", 0.06), ("1-F", 0.15), ("1-F", 0.3),
                                        ("-logF", 0.1), ("-logF", 0.3), ("-logF", 0.5), ("-logF", 0.6)])
def test_exhaustive_equals_brute_force(chain6_noisy, kind, lam_a):
    p, noise, table = chain6_noisy
    store = S.FidelityStore(p, noise, table=table)
    res = S.exhaustive(p, noise, lam_a, 0.01, store=store, fidelity_loss=kind)
    bf = B.brute_force(p, noise, lam_a, 0.01, table=table, fidelity_loss=kind)
    assert res.d == bf["argmin"] and res.J == pytest.approx(bf["J"], abs=1e-12)
    assert res.evaluations == 2 ** len(p.decisions)


def test_searches_score_the_requested_fidelity_loss(chain6_noisy):
    p, noise, table = chain6_noisy
    store = S.FidelityStore(p, noise, table=table)
    rows = {tuple(row["d"]): row for row in table}
    r = np.full(len(p.decisions), 0.6)
    for kind in ("1-F", "-logF"):
        for res in (S.decode(p, r, noise, 0.4, store=store, fidelity_loss=kind),
                    S.greedy(p, noise, 0.4, store=store, fidelity_loss=kind),
                    S.local_search_restarts(p, noise, 0.4, k=2, store=store, fidelity_loss=kind)):
            assert res.J == pytest.approx(B.objective(rows[res.d], table[0]["depth"], 0.4, 0.01, kind), abs=1e-12)


def test_decode_resolves_interchangeable_tie(overlap8):
    p, noise, table = overlap8
    lam_a = 0.1081
    bf = B.brute_force(p, noise, lam_a, 0.01, table=table)
    r = np.full(len(p.decisions), 0.48)
    r[[1, 6]] = 0.9
    assert E.round_decisions(r) == (0, 1, 0, 0, 0, 0, 1, 0)
    store = S.FidelityStore(p, noise, table=table)
    plain = S.decode(p, r, noise, lam_a, samples=0, store=store)
    assert plain.info["rounded_J"] > bf["J"] + 0.05
    assert plain.J == pytest.approx(bf["J"], abs=1e-12)
    assert plain.evaluations <= 1 + 3 * len(p.decisions)


@pytest.mark.parametrize("seed", range(6))
def test_decode_with_samples_is_never_worse_than_without(overlap8, seed):
    p, noise, table = overlap8
    store = S.FidelityStore(p, noise, table=table)
    r = np.random.default_rng(seed).uniform(0.2, 0.8, len(p.decisions))
    for lam_a in (0.1, 0.2, 0.3):
        base = S.decode(p, r, noise, lam_a, samples=0, store=store)
        for k in (1, 4, 16):
            assert S.decode(p, r, noise, lam_a, samples=k, seed=seed, store=store).J <= base.J + S.TOL


def test_decode_scores_each_schedule_once():
    p = circuits.chain6()
    noise = NoiseParams()
    store = S.FidelityStore(p, noise)
    r = np.array([0.9, 0.2, 0.6, 0.5, 0.1, 0.7])
    first = S.decode(p, r, noise, 0.1, samples=32, seed=3, store=store)
    simulated, spent = store.simulated, store.spent
    assert first.evaluations == simulated
    again = S.decode(p, r, noise, 0.1, samples=32, seed=3, store=store)
    assert store.simulated == simulated and store.spent == spent
    assert (again.d, again.J, again.evaluations) == (first.d, first.J, first.evaluations)
    assert again.seconds == pytest.approx(first.seconds, rel=0.5)


def test_greedy_and_restarts_end_at_local_optima(chain6_noisy):
    p, noise, table = chain6_noisy
    store = S.FidelityStore(p, noise, table=table)
    obj = S.Objective(store, 0.1)
    for res in (S.greedy(p, noise, 0.1, store=store), S.local_search_restarts(p, noise, 0.1, k=4, seed=1, store=store)):
        assert all(obj(S.flip(res.d, i)) >= res.J - S.TOL for i in range(len(p.decisions)))
        assert res.J == pytest.approx(obj(res.d))


@pytest.mark.parametrize("name,N", [("chain12", 12), ("chain16", 16), ("chain20", 20), ("overlap12", 12),
                                    ("overlap13", 13), ("overlap15", 15), ("overlap19", 19)])
def test_large_benchmarks_fit_the_qubit_limit(name, N):
    p = circuits.LARGE_BENCHMARKS[name]()
    assert p.name == name and len(p.decisions) == N and p.n_qubits <= circuits.MAX_QUBITS
    assert all(d.extra_depth >= 0 for d in p.decisions)


def test_restarts_respect_budget_and_seed(overlap8):
    p, noise, table = overlap8
    store = S.FidelityStore(p, noise, table=table)
    a = S.local_search_restarts(p, noise, 0.15, k=None, seed=5, budget=40, store=store)
    b = S.local_search_restarts(p, noise, 0.15, k=None, seed=5, budget=40, store=store)
    assert a.evaluations == 40 and (a.d, a.J, a.info) == (b.d, b.J, b.info)
    full = S.local_search_restarts(p, noise, 0.15, k=None, seed=5, budget=10 ** 6, store=store)
    assert full.evaluations == 2 ** len(p.decisions)
    assert full.J == pytest.approx(B.brute_force(p, noise, 0.15, table=table)["J"], abs=1e-12)
