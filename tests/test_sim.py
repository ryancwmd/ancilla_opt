"""Tests for sim.py (workstream A)."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

import problem as P
import sim
from noise import NoiseParams
from circuits import bench2, toy as toy_problem

TOL = 1e-10


def random_unitary(dim, rng):
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(a)
    return q * (np.diag(r) / np.abs(np.diag(r)))


def random_rho(n, rng, rank=3):
    a = rng.normal(size=(2 ** n, rank)) + 1j * rng.normal(size=(2 ** n, rank))
    rho = a @ a.conj().T
    return rho / np.trace(rho)


def embed(U, qs, n):
    """Full 2^n x 2^n matrix of U on qubits qs, by Kronecker product + axis permutation."""
    k = len(qs)
    order = list(qs) + [q for q in range(n) if q not in qs]
    M = np.kron(U, np.eye(2 ** (n - k))).reshape((2,) * (2 * n))
    perm = [order.index(j) for j in range(n)]
    M = M.transpose(perm + [n + p for p in perm])
    return M.reshape(2 ** n, 2 ** n)


# ---------------------------------------------------------------------------
# Core operations
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("qs", [(0,), (3,), (1, 2), (3, 0), (2, 1), (0, 2, 3), (3, 1, 0), (2, 0, 1)])
def test_apply_op_matches_full_matrix(qs):
    rng = np.random.default_rng(hash(qs) % 2 ** 32)
    n = 4
    U = random_unitary(2 ** len(qs), rng)
    rho = random_rho(n, rng)
    full = embed(U, qs, n)
    expect = full @ rho @ full.conj().T
    got = np.asarray(sim.apply_op(jnp.asarray(rho), U, qs, n))
    assert np.max(np.abs(got - expect)) < TOL


def test_gate_matrices_msb_convention():
    # cx on (0, 1): |10> -> |11>; with qubit 0 most significant, index 2 -> 3
    psi = sim.statevector([("x", (0,)), ("cx", (0, 1))], 2)
    assert abs(psi[3] - 1) < TOL
    psi = sim.statevector([("x", (0,)), ("x", (1,)), ("ccx", (0, 1, 2))], 3)
    assert abs(psi[7] - 1) < TOL
    # reversed control/target
    psi = sim.statevector([("x", (2,)), ("cx", (2, 0))], 3)
    assert abs(psi[0b101] - 1) < TOL
    # density-matrix sim agrees with statevector
    rho = sim.zero_state(3)
    for g in [("x", (2,)), ("h", (1,)), ("cx", (2, 0)), ("ccx", (0, 1, 2))]:
        rho = sim.apply_gate(rho, g, 3)
    psi = sim.statevector([("x", (2,)), ("h", (1,)), ("cx", (2, 0)), ("ccx", (0, 1, 2))], 3)
    assert np.max(np.abs(np.asarray(rho) - np.outer(psi, psi.conj()))) < TOL


def test_random_circuit_with_noise_is_valid_density_matrix():
    rng = np.random.default_rng(1)
    n = 4
    rho = sim.zero_state(n)
    nz = NoiseParams(p1=0.05, p2=0.1, p3=0.2, T1_us=20.0, T2_us=15.0)
    idle = sim._idle_kraus(nz)
    for _ in range(30):
        k = int(rng.integers(1, 4))
        qs = tuple(int(q) for q in rng.choice(n, size=k, replace=False))
        rho = sim.apply_op(rho, random_unitary(2 ** k, rng), qs, n)
        rho = sim.apply_depolarizing(rho, nz.p_gate(k), qs, n)
        rho = sim.apply_kraus(rho, idle, (int(rng.integers(n)),), n)
    rho = np.asarray(rho)
    assert abs(np.trace(rho) - 1) < TOL
    assert np.max(np.abs(rho - rho.conj().T)) < TOL
    assert np.linalg.eigvalsh(rho).min() > -1e-10


def test_matches_pennylane_default_mixed():
    qml = pytest.importorskip("pennylane")
    rng = np.random.default_rng(7)
    n = 4
    p_dep, gamma, lam = 0.08, 0.12, 0.2
    ops = []
    for _ in range(14):
        kind = rng.choice(["u1", "u2", "cx", "ccx", "h", "dep", "ad", "pd"])
        if kind in ("u1", "u2"):
            k = 1 if kind == "u1" else 2
            qs = tuple(int(q) for q in rng.choice(n, size=k, replace=False))
            ops.append(("U", random_unitary(2 ** k, rng), qs))
        elif kind == "cx":
            ops.append(("G", "cx", tuple(int(q) for q in rng.choice(n, 2, replace=False))))
        elif kind == "ccx":
            ops.append(("G", "ccx", tuple(int(q) for q in rng.choice(n, 3, replace=False))))
        elif kind == "h":
            ops.append(("G", "h", (int(rng.integers(n)),)))
        else:
            ops.append((kind, None, (int(rng.integers(n)),)))

    dev = qml.device("default.mixed", wires=n)

    @qml.qnode(dev)
    def circuit():
        for kind, a, qs in ops:
            if kind == "U":
                qml.QubitUnitary(a, wires=list(qs))
            elif kind == "G":
                {"cx": qml.CNOT, "ccx": qml.Toffoli, "h": qml.Hadamard}[a](wires=list(qs))
            elif kind == "dep":
                qml.DepolarizingChannel(3 * p_dep / 4, wires=qs[0])  # PL puts p/3 on each Pauli
            elif kind == "ad":
                qml.AmplitudeDamping(gamma, wires=qs[0])
            elif kind == "pd":
                qml.PhaseDamping(lam, wires=qs[0])
        return qml.density_matrix(wires=list(range(n)))

    expect = np.asarray(circuit())

    import noise as N
    rho = sim.zero_state(n)
    for kind, a, qs in ops:
        if kind == "U":
            rho = sim.apply_op(rho, a, qs, n)
        elif kind == "G":
            rho = sim.apply_gate(rho, (a, qs), n)
        elif kind == "dep":
            rho = sim.apply_depolarizing(rho, p_dep, qs, n)
        elif kind == "ad":
            rho = sim.apply_kraus(rho, N.amplitude_damping_kraus(gamma), qs, n)
        elif kind == "pd":
            rho = sim.apply_kraus(rho, N.phase_damping_kraus(lam), qs, n)
    assert np.max(np.abs(np.asarray(rho) - expect)) < 1e-10


# ---------------------------------------------------------------------------
# Toy circuit
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def toy():
    p = toy_problem()
    P.validate(p)
    return p


@pytest.mark.parametrize("d", [(0,), (1,)])
def test_toy_noiseless_fidelity_one(toy, d):
    rho = sim.run_discrete(toy, d, NoiseParams.none())
    psi = sim.target_vector(toy)
    assert abs(float(sim.fidelity(rho, psi)) - 1.0) < TOL
    assert np.max(np.abs(np.asarray(rho) - np.outer(psi, psi.conj()))) < TOL


@pytest.mark.parametrize("make", [toy_problem, bench2])
def test_target_matches_independent_statevector(make):
    # B's target_state (circuits.py's numpy reference) equals A's independent
    # statevector of prep + base gates.
    p = make()
    ref = np.asarray(sim.statevector(list(p.prep) + list(p.gates), p.n_qubits))
    assert np.max(np.abs(np.array(p.target_state) - ref)) < TOL


@pytest.mark.parametrize("s,f_hold,f_free", [(0.5, 0.734, 0.685), (1.0, 0.543, 0.475), (2.0, 0.306, 0.238)])
def test_toy_reference_numbers(toy, s, f_hold, f_free):
    # Sanity check against the spec's reference run (3 digits), not exact values.
    F = sim.schedule_fidelities(toy, NoiseParams().scaled(s))
    assert abs(F[0] - f_hold) < 1e-3 and abs(F[1] - f_free) < 1e-3


@pytest.mark.parametrize("r", [0.2, 0.5, 0.8])
def test_toy_soft_fidelity_linear_in_r(toy, r):
    nz = NoiseParams()
    psi = sim.target_vector(toy)
    F_hold = float(sim.fidelity(sim.run_discrete(toy, (0,), nz), psi))
    F_free = float(sim.fidelity(sim.run_discrete(toy, (1,), nz), psi))
    F_soft = float(sim.fidelity(sim.simulate_mixture(toy, jnp.array([r]), nz), psi))
    assert abs(F_soft - (r * F_free + (1 - r) * F_hold)) < TOL
    assert F_hold > F_free  # noisy toy: holding is better at equal qubit cost


def test_mixture_is_differentiable(toy):
    nz = NoiseParams()
    psi = sim.target_vector(toy)
    g = jax.grad(lambda r: sim.fidelity(sim.simulate_mixture_exact(toy, r, nz), psi))(jnp.array([0.3]))
    F = sim.schedule_fidelities(toy, nz)
    assert abs(float(g[0]) - (F[1] - F[0])) < TOL


def test_schedule_weights_two_decisions():
    w = np.asarray(sim.schedule_weights(jnp.array([0.2, 0.7])))
    # order (0,0), (0,1), (1,0), (1,1)
    np.testing.assert_allclose(w, [0.8 * 0.3, 0.8 * 0.7, 0.2 * 0.3, 0.2 * 0.7], atol=TOL)


def test_two_decision_mixture_and_noiseless_fidelity():
    p = bench2()
    P.validate(p)
    F0 = sim.schedule_fidelities(p, NoiseParams.none())
    np.testing.assert_allclose(F0, 1.0, atol=TOL)
    nz = NoiseParams()
    F = sim.schedule_fidelities(p, nz)
    r = jnp.array([0.3, 0.6])
    w = np.asarray(sim.schedule_weights(r))
    F_soft = float(sim.fidelity(sim.simulate_mixture(p, r, nz), sim.target_vector(p)))
    assert abs(F_soft - w @ F) < TOL


def test_run_discrete_without_ancillas(toy):
    # B's no_reuse baseline runs a Problem with no ancillas and no decisions.
    bare = P.Problem(name="bare", n_qubits=toy.n_qubits, data_qubits=tuple(range(toy.n_qubits)),
                     ancillas=(), prep=toy.prep, gates=toy.gates, decisions=(),
                     target_state=toy.target_state)
    rho = sim.run_discrete(bare, (), NoiseParams())
    F_bare = float(sim.fidelity(rho, sim.target_vector(bare)))
    F_hold = float(sim.fidelity(sim.run_discrete(toy, (0,), NoiseParams()), sim.target_vector(toy)))
    assert abs(F_bare - F_hold) < TOL  # toy hold schedule needs no reassignment
    assert abs(float(sim.fidelity(sim.run_discrete(bare, ()), sim.target_vector(bare))) - 1) < TOL


def test_target_vector_fills_empty_target(toy):
    empty = P.Problem(**{**toy.__dict__, "target_state": ()})
    np.testing.assert_allclose(np.asarray(sim.target_vector(empty)), np.array(toy.target_state), atol=TOL)


# ---------------------------------------------------------------------------
# Kernels, active qubits, v2 gap-local mixture
# ---------------------------------------------------------------------------

import circuits  # noqa: E402

ALL_BENCHMARKS = ["toy", "bench2", "chain6", "chain10", "overlap8", "overlap9"]


@pytest.fixture(scope="module")
def problems():
    return {name: circuits.BENCHMARKS[name]() for name in ALL_BENCHMARKS}


def test_idle_closed_form_equals_kraus():
    rng = np.random.default_rng(3)
    rho = jnp.asarray(random_rho(3, rng))
    nz = NoiseParams().scaled(4)
    for q in range(3):
        fast = np.asarray(sim.apply_idle(rho, q, 3, nz.gamma, nz.lam))
        slow = np.asarray(sim.apply_kraus(rho, sim._idle_kraus(nz), (q,), 3))
        assert np.max(np.abs(fast - slow)) < TOL


@pytest.mark.parametrize("gate", [("x", (1,)), ("cx", (2, 0)), ("ccx", (3, 0, 1)), ("ccx", (0, 2, 3))])
def test_permutation_gates_and_their_vjp(gate):
    rng = np.random.default_rng(5)
    rho = jnp.asarray(random_rho(4, rng))
    ct = jnp.asarray(random_rho(4, rng))
    out = sim.apply_gate(rho, gate, 4)
    assert np.max(np.abs(np.asarray(out) - np.asarray(sim.apply_op(rho, sim.GATES[gate[0]], gate[1], 4)))) < TOL
    _, vjp = jax.vjp(lambda r: sim.apply_gate(r, gate, 4), rho)
    _, vjp_ref = jax.vjp(lambda r: sim.apply_op(r, sim.GATES[gate[0]], gate[1], 4), rho)
    assert np.max(np.abs(np.asarray(vjp(ct)[0]) - np.asarray(vjp_ref(ct)[0]))) < TOL


@pytest.mark.parametrize("name", ["bench2", "chain6", "overlap8"])
def test_run_discrete_matches_numpy_reference(problems, name):
    p = problems[name]
    rng = np.random.default_rng(11)
    d = tuple(int(x) for x in rng.integers(0, 2, len(p.decisions)))
    ours = np.asarray(sim.run_discrete(p, d, NoiseParams()))
    ref = circuits.reference_run_discrete(p, d, circuits.RefNoise())
    assert np.max(np.abs(ours - ref)) < TOL
    assert abs(sim.discrete_fidelity(p, d, NoiseParams()) - float(sim.fidelity(ours, sim.target_vector(p)))) < TOL


def test_active_space_drops_only_unused_pool_qubits(problems):
    p = problems["chain10"]
    sp = sim.space(p)
    assert set(p.data_qubits) <= set(sp.active)
    assert sp.m == len(p.data_qubits) + 2


@pytest.mark.parametrize("name", ALL_BENCHMARKS)
@pytest.mark.parametrize("barrier", [False, True])
def test_v2_equals_v1(problems, name, barrier):
    p = problems[name]
    nz = NoiseParams()
    r = jnp.asarray(np.random.default_rng(len(name)).uniform(0.05, 0.95, len(p.decisions)))
    psi = sim.target_vector(p)
    F_v2 = float(sim.mixture_fidelity(p, r, nz, barrier))
    F_v1 = float(np.asarray(sim.schedule_weights(r)) @ sim.schedule_fidelities(p, nz, barrier))
    assert abs(F_v2 - F_v1) < TOL
    if len(p.decisions) <= 6:
        v2 = np.asarray(sim.simulate_mixture(p, r, nz, barrier))
        v1 = np.asarray(sim.simulate_mixture_exact(p, r, nz, barrier))
        assert np.max(np.abs(v2 - v1)) < TOL
        assert abs(float(sim.fidelity(jnp.asarray(v2), psi)) - F_v2) < TOL


@pytest.mark.parametrize("name", ["bench2", "chain6", "overlapX"])
def test_v2_gradient_matches_finite_differences_and_v1(problems, name):
    p = problems[name] if name in problems else circuits.overlap("X")
    assert name != "overlapX" or sim.plan(p).summary()["layout_extended_groups"] == 1
    nz = NoiseParams()
    eng = sim.GapLocal(p, nz)
    N = len(p.decisions)
    r = np.random.default_rng(2).uniform(0.2, 0.8, (2, N))
    F, g = (np.asarray(x) for x in eng.value_and_grad(jnp.asarray(r)))
    h = 1e-5
    E = np.eye(N) * h
    Fp = np.asarray(eng.value(jnp.asarray(r[0] + E)))
    Fm = np.asarray(eng.value(jnp.asarray(r[0] - E)))
    assert np.max(np.abs(g[0] - (Fp - Fm) / (2 * h))) < 1e-6
    ex = sim.Exact(p, nz)
    F1, g1 = (np.asarray(x) for x in ex.value_and_grad(jnp.asarray(r)))
    assert np.max(np.abs(F - F1)) < TOL and np.max(np.abs(g - g1)) < TOL
    gj = np.asarray(jax.grad(lambda rr: sim.mixture_fidelity(p, rr, nz))(jnp.asarray(r[1])))
    assert np.max(np.abs(gj - g[1])) < TOL


def test_plan_groups(problems):
    assert sim.plan(problems["toy"]).summary()["groups"] == [[0]]
    assert sim.plan(problems["bench2"]).summary()["groups"] == [[0], [1]]
    chain = sim.plan(problems["chain10"]).summary()
    assert chain["largest_group"] <= 2 and chain["layout_extended_groups"] == 0
    assert sim.plan(problems["chain10"], True).summary()["largest_group"] == 1
    assert sim.plan(problems["overlap9"]).summary()["layout_extended_groups"] >= 1
    assert sim.plan(problems["overlap8"]).summary()["groups"] == [[0, 1, 2], [3, 4, 5, 6, 7]]


def test_barrier_only_adds_layers(problems):
    p = problems["bench2"]
    F = sim.schedule_fidelities(p, NoiseParams())
    Fb = sim.schedule_fidelities(p, NoiseParams(), barrier=True)
    assert np.all(Fb <= F + TOL) and Fb[0] < F[0] - 0.01
