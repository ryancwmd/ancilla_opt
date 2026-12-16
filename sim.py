"""Density-matrix simulator (workstream A).

Operators are applied by tensor contraction or index permutation on the
density matrix, never by building a 2^n x 2^n gate matrix. Qubit 0 is the most
significant bit of a basis index.

Schedules run on the active qubits only: data qubits plus the physical ancilla
qubits greedy reassignment can use (the first peak(all-hold) of the pool). The
other ancilla qubits stay in |0> in every schedule, so the full state is the
active state tensored with |0..0>.

Main entry points:
  run_discrete(problem, d, noise, barrier)        -> rho (n qubits) for one 0/1 schedule
  discrete_fidelity(problem, d, noise, barrier)   -> fidelity of that schedule to the target
  schedule_fidelities(problem, noise, barrier)    -> that fidelity for all 2^N schedules at once
  simulate_mixture_exact(problem, r, noise, barrier) -> sum_d w(d) rho_d  (v1, reference)
  simulate_mixture(problem, r, noise, barrier)    -> v2, gap-local mixing
  soft_fidelity(problem, noise, method)           -> engine: F(r) and dF/dr on batches of r
"""
from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import noise as noise_mod
from noise import NoiseParams
from problem import Problem, ancilla_intervals, layers, physical_schedule

MAX_EXACT_DECISIONS = 12
EXACT_STATE_BYTES = 2 ** 28


def _perm_matrix(dim, swap):
    m = np.eye(dim, dtype=complex)
    i, j = swap
    m[[i, j]] = m[[j, i]]
    return m


GATES = {
    "x": np.array([[0, 1], [1, 0]], dtype=complex),
    "h": np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2),
    "cx": _perm_matrix(4, (2, 3)),
    "ccx": _perm_matrix(8, (6, 7)),
}
PERMUTATION_GATES = frozenset({"x", "cx", "ccx"})


def apply_op(rho, U, qs, n):
    """Return U rho U^dagger for a 2^k x 2^k operator U on qubits qs (in U's own order)."""
    k = len(qs)
    qs = list(qs)
    U = jnp.asarray(U, dtype=jnp.complex128).reshape((2,) * (2 * k))
    rho = rho.reshape((2,) * (2 * n))
    rho = jnp.tensordot(U, rho, axes=(list(range(k, 2 * k)), qs))
    rho = jnp.moveaxis(rho, list(range(k)), qs)
    cols = [n + q for q in qs]
    rho = jnp.tensordot(rho, U.conj(), axes=(cols, list(range(k, 2 * k))))
    rho = jnp.moveaxis(rho, list(range(2 * n - k, 2 * n)), cols)
    return rho.reshape(2 ** n, 2 ** n)


def apply_kraus(rho, kraus_ops, qs, n):
    """Return sum_K K rho K^dagger."""
    return sum(apply_op(rho, K, qs, n) for K in kraus_ops)


def _qubit_view(rho, q, n):
    a, b = 2 ** q, 2 ** (n - q - 1)
    return rho.reshape(a, 2, b, a, 2, b)


_EYE2 = np.eye(2)
_E00 = np.array([[1.0, 0.0], [0.0, 0.0]])
_E11 = np.array([[0.0, 0.0], [0.0, 1.0]])


def _replace_qubit(rho, q, n):
    """rho -> Tr_q(rho) (x) I/2 on qubit q (the fully depolarizing 1-qubit map)."""
    r = _qubit_view(rho, q, n)
    tr = r[:, 0, :, :, 0, :] + r[:, 1, :, :, 1, :]
    out = 0.5 * tr[:, None, :, :, None, :] * _EYE2[None, :, None, None, :, None]
    return out.reshape(rho.shape)


def apply_depolarizing(rho, p, qs, n):
    """k-qubit depolarizing: (1 - p) rho + p Tr_qs(rho) (x) I/2^k, as a composition
    of 1-qubit replacement maps (equal to the 4^k-term Kraus form)."""
    if isinstance(p, (int, float)) and p == 0:
        return rho
    rep = rho
    for q in qs:
        rep = _replace_qubit(rep, q, n)
    return (1 - p) * rho + p * rep


def apply_idle(rho, q, n, gamma, lam):
    """Amplitude damping (gamma) then phase damping (lam) on qubit q, in the
    closed form of their Kraus sums: rho00 += gamma rho11, rho11 *= 1 - gamma,
    off-diagonals *= sqrt((1 - gamma)(1 - lam))."""
    r = _qubit_view(rho, q, n)
    c = jnp.sqrt((1 - gamma) * (1 - lam))
    mask = jnp.stack([jnp.stack([jnp.ones_like(c), c]), jnp.stack([c, 1 - gamma])])
    jump = gamma * r[:, 1, :, :, 1, :]
    out = r * mask[None, :, None, None, :, None] + jump[:, None, :, :, None, :] * _E00[None, :, None, None, :, None]
    return out.reshape(rho.shape)


def apply_idle_transpose(c, q, n, gamma, lam):
    """Transpose of apply_idle: C11 <- gamma C00 + (1 - gamma) C11, C00 kept,
    off-diagonals *= sqrt((1 - gamma)(1 - lam))."""
    r = _qubit_view(c, q, n)
    cc = jnp.sqrt((1 - gamma) * (1 - lam))
    mask = jnp.stack([jnp.stack([jnp.ones_like(cc), cc]), jnp.stack([cc, 1 - gamma])])
    jump = gamma * r[:, 0, :, :, 0, :]
    out = r * mask[None, :, None, None, :, None] + jump[:, None, :, :, None, :] * _E11[None, :, None, None, :, None]
    return out.reshape(c.shape)


def fidelity(rho, psi):
    psi = jnp.asarray(psi, dtype=jnp.complex128)
    return jnp.real(psi.conj() @ rho @ psi)


def zero_state(n):
    return jnp.zeros((2 ** n, 2 ** n), dtype=jnp.complex128).at[0, 0].set(1.0)


def apply_gate(rho, gate, n):
    name, qs = gate
    if name not in GATES:
        raise ValueError("sim.py has no matrix for gate %r (known: %s)" % (name, sorted(GATES)))
    if name in PERMUTATION_GATES:
        return _apply_controlled_flip(rho, tuple(qs), n)
    return apply_op(rho, GATES[name], qs, n)


def apply_gate_transpose(c, gate, n):
    """Transpose of rho -> U rho U^dagger: C -> U^T C conj(U). Permutation gates
    are real involutions, so they are their own transpose."""
    name, qs = gate
    if name in PERMUTATION_GATES:
        return _apply_controlled_flip(c, tuple(qs), n)
    return apply_op(c, GATES[name].T, qs, n)


@functools.lru_cache(maxsize=None)
def _basis_permutation(qs, n):
    """Index map pi with (P rho P^T)[i, j] = rho[pi(i), pi(j)] for the
    controlled flip P on qs (an involution, so pi = pi^-1)."""
    idx = np.arange(2 ** n)
    on = np.ones_like(idx, dtype=bool)
    for c in qs[:-1]:
        on &= ((idx >> (n - 1 - c)) & 1) == 1
    return np.where(on, idx ^ (1 << (n - 1 - qs[-1])), idx)


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def _apply_controlled_flip(rho, qs, n):
    """x, cx, ccx: P rho P^T for the basis permutation P. P is a real
    involution, so the backward pass is the same permutation."""
    perm = _basis_permutation(qs, n)
    return rho[perm][:, perm]


def _flip_fwd(rho, qs, n):
    return _apply_controlled_flip(rho, qs, n), None


def _flip_bwd(qs, n, _, ct):
    return (_apply_controlled_flip(ct, qs, n),)


_apply_controlled_flip.defvjp(_flip_fwd, _flip_bwd)


def statevector(gates, n):
    psi = np.zeros((2,) * n, dtype=complex)
    psi[(0,) * n] = 1.0
    for name, qs in gates:
        k = len(qs)
        U = GATES[name].reshape((2,) * (2 * k))
        psi = np.tensordot(U, psi, axes=(list(range(k, 2 * k)), list(qs)))
        psi = np.moveaxis(psi, list(range(k)), list(qs))
    return psi.reshape(-1)


def target_vector(problem: Problem):
    """problem.target_state as a complex128 array, or the noiseless output of
    prep + gates if the field is empty."""
    if len(problem.target_state):
        return jnp.asarray(np.array(problem.target_state, dtype=complex))
    return jnp.asarray(statevector(list(problem.prep) + list(problem.gates), problem.n_qubits))


def _idle_kraus(noise: NoiseParams):
    """Amplitude damping followed by phase damping as one Kraus set (zero
    operators dropped). Empty list if both are off."""
    g, lam = noise.gamma, noise.lam
    if g == 0 and lam == 0:
        return []
    ops = [P @ A for A in noise_mod.amplitude_damping_kraus(g) for P in noise_mod.phase_damping_kraus(lam)]
    return [K for K in ops if np.abs(K).max() > 0]


def noise_rates(noise: NoiseParams):
    """(rates, noisy): rates = [p1, p2, p3, gamma, lambda] as an array, so one
    compiled circuit serves every noise scale; noisy = False skips every channel."""
    rates = np.array([noise.p1, noise.p2, noise.p3_eff, noise.gamma, noise.lam], dtype=float)
    return jnp.asarray(rates), not noise.is_noiseless()


# ---------------------------------------------------------------------------
# Active qubits
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Space:
    n: int
    active: Tuple[int, ...]

    @property
    def m(self):
        return len(self.active)

    def local(self, gates):
        pos = {q: i for i, q in enumerate(self.active)}
        return tuple((name, tuple(pos[q] for q in qs)) for name, qs in gates)

    def restrict_vector(self, psi):
        keep = set(self.active)
        idx = tuple(slice(None) if q in keep else 0 for q in range(self.n))
        return jnp.asarray(np.asarray(psi).reshape((2,) * self.n)[idx].reshape(-1))

    def embed(self, rho):
        if self.m == self.n:
            return rho
        keep = set(self.active)
        idx = tuple(slice(None) if q in keep else 0 for q in range(self.n))
        full = np.zeros((2,) * (2 * self.n), dtype=complex)
        full[idx + idx] = np.asarray(rho).reshape((2,) * (2 * self.m))
        return jnp.asarray(full.reshape(2 ** self.n, 2 ** self.n))


@functools.lru_cache(maxsize=256)
def space(problem: Problem) -> Space:
    """Data qubits plus pool[:peak(all-hold)]: greedy colouring never uses a
    pool qubit past the peak, and freeing never raises the peak."""
    pool = sorted(a.qubit for a in problem.ancillas)
    zeros = (0,) * len(problem.decisions)
    counts = [0] * len(problem.gates)
    for _, s, e in ancilla_intervals(problem, zeros):
        for t in range(s, e + 1):
            counts[t] += 1
    peak = max(counts, default=0)
    unused = set(pool[peak:])
    return Space(problem.n_qubits, tuple(q for q in range(problem.n_qubits) if q not in unused))


@functools.lru_cache(maxsize=256)
def _initial(problem: Problem):
    sp = space(problem)
    psi = statevector(sp.local(problem.prep), sp.m)
    return jnp.asarray(np.outer(psi, psi.conj())), sp.restrict_vector(target_vector(problem))


# ---------------------------------------------------------------------------
# Running layered gate lists
# ---------------------------------------------------------------------------

def _layer_specs(gates, m):
    """Static description of an ASAP-layered gate list: per layer, the gates and
    the qubits it leaves idle."""
    out = []
    for layer in layers(gates):
        gs = tuple(gates[i] for i in layer)
        touched = {q for _, qs in gs for q in qs}
        out.append((gs, tuple(q for q in range(m) if q not in touched)))
    return tuple(out)


def _apply_layer(rho, rates, spec, m, noisy):
    gates, idle = spec
    for name, qs in gates:
        rho = apply_gate(rho, (name, qs), m)
        if noisy:
            rho = apply_depolarizing(rho, rates[len(qs) - 1], qs, m)
    if noisy:
        for q in idle:
            rho = apply_idle(rho, q, m, rates[3], rates[4])
    return rho


def _apply_layer_transpose(c, rates, spec, m, noisy):
    """Transpose of _apply_layer under the bilinear pairing <A, B> = sum A_ij B_ij:
    the same channels in reverse order, each replaced by its transpose."""
    gates, idle = spec
    if noisy:
        for q in idle:
            c = apply_idle_transpose(c, q, m, rates[3], rates[4])
    for name, qs in reversed(gates):
        if noisy:
            c = apply_depolarizing(c, rates[len(qs) - 1], qs, m)
        c = apply_gate_transpose(c, (name, qs), m)
    return c


_layer_kernel = jax.jit(_apply_layer, static_argnums=(2, 3, 4))
_layer_transpose_kernel = jax.jit(_apply_layer_transpose, static_argnums=(2, 3, 4))


def _run_layers(rho, rates, specs, m, noisy):
    for spec in specs:
        rho = _layer_kernel(rho, rates, spec, m, noisy)
    return rho


def _run_layers_transpose(c, rates, specs, m, noisy):
    for spec in reversed(specs):
        c = _layer_transpose_kernel(c, rates, spec, m, noisy)
    return c


@functools.lru_cache(maxsize=None)
def _segment(specs, m, noisy, transpose=False):
    """Jitted channel of a layered segment on a batch of matrices (B, D, D),
    or its transpose (layers in reverse order)."""
    def one(rho, rates):
        if transpose:
            for spec in reversed(specs):
                rho = _apply_layer_transpose(rho, rates, spec, m, noisy)
        else:
            for spec in specs:
                rho = _apply_layer(rho, rates, spec, m, noisy)
        return rho
    return jax.jit(jax.vmap(one, in_axes=(0, None)))


# ---------------------------------------------------------------------------
# Gap-local plan (v2)
# ---------------------------------------------------------------------------

def _keyed_physical(problem: Problem, d):
    """physical_schedule(problem, d) with each gate's position key (t, kind):
    kind 0 = recompute before base gate t, 1 = base gate t, 2 = uncompute after
    base gate t. Same order as problem.build_schedule."""
    keys = []
    after, before = {}, {}
    for di, dec in zip(d, problem.decisions):
        if di:
            after.setdefault(dec.free_after, []).append(dec)
            before.setdefault(dec.recompute_before, []).append(dec)
    for t in range(len(problem.gates)):
        keys += [(t, 0)] * sum(len(dec.recompute) for dec in before.get(t, []))
        keys.append((t, 1))
        keys += [(t, 2)] * sum(len(dec.uncompute) for dec in after.get(t, []))
    gates = physical_schedule(problem, d)
    assert len(keys) == len(gates)
    return list(zip(keys, gates))


@dataclass(frozen=True)
class Group:
    decisions: Tuple[int, ...]
    start: Tuple[int, int]
    end: Tuple[int, int]
    layout_extended: bool
    sync_extended: bool


@dataclass(frozen=True)
class Plan:
    """Gap-local structure of a Problem. `groups` are the mixing regions in
    order: each region [start, end] (position keys, inclusive) holds the gaps of
    its decisions; `items` is ("seg", specs) for shared stretches and
    ("mix", decision indices, ((bits, specs), ...)) for each region."""
    space: Space
    barrier: bool
    groups: Tuple[Group, ...]
    items: tuple

    @property
    def boundaries(self):
        return tuple((g.start, g.end) for g in self.groups)

    def summary(self):
        sizes = [len(g.decisions) for g in self.groups]
        return {"barrier": self.barrier,
                "groups": [[int(i) for i in g.decisions] for g in self.groups],
                "largest_group": max(sizes, default=0),
                "branches_per_eval": sum(2 ** s for s in sizes),
                "layout_extended_groups": sum(g.layout_extended for g in self.groups),
                "sync_extended_groups": sum(g.sync_extended for g in self.groups)}


def _bits_vector(N, ids, bits):
    d = [0] * N
    for i, b in zip(ids, bits):
        d[i] = b
    return tuple(d)


class _Region:
    def __init__(self, start, end, ids, layout=False, sync=False):
        self.start, self.end, self.ids, self.layout, self.sync = start, end, tuple(ids), layout, sync


def _merge_overlapping(regions):
    """Merge regions whose closed key intervals intersect, until none do."""
    out = []
    for r in sorted(regions, key=lambda r: (r.start, r.end)):
        if out and r.start <= out[-1].end:
            p = out[-1]
            out[-1] = _Region(p.start, max(p.end, r.end), sorted(p.ids + r.ids), p.layout or r.layout,
                              p.sync or r.sync)
        else:
            out.append(r)
    return out


class _Planner:
    def __init__(self, problem: Problem):
        self.p = problem
        self.N = len(problem.decisions)
        self.hold = _keyed_physical(problem, (0,) * self.N)
        self.cache = {}

    def keyed(self, ids, bits):
        d = _bits_vector(self.N, ids, bits)
        if d not in self.cache:
            self.cache[d] = _keyed_physical(self.p, d)
        return self.cache[d]

    def grow_for_layout(self, reg):
        """Grow reg until every branch leaves the physical gates outside it
        equal to the all-hold ones. Returns True if it grew."""
        grew = False
        for bits in itertools.product((0, 1), repeat=len(reg.ids)):
            if not any(bits):
                continue
            outside = [(k, g) for k, g in self.keyed(reg.ids, bits) if not reg.start <= k <= reg.end]
            ref = [(k, g) for k, g in self.hold if not reg.start <= k <= reg.end]
            if [k for k, _ in outside] != [k for k, _ in ref]:
                raise AssertionError("a branch changed the gates outside its region")
            diff = [k for (k, g), (_, g0) in zip(outside, ref) if g != g0]
            if diff:
                reg.start, reg.end = min(reg.start, min(diff)), max(reg.end, max(diff))
                reg.layout = grew = True
        return grew

    def items(self, regions):
        """[("seg", keyed entries)] and [("mix", region, [(bits, gates)])] in order."""
        out, seg, pos = [], [], 0
        hold = self.hold
        for reg in regions:
            while pos < len(hold) and hold[pos][0] < reg.start:
                seg.append(hold[pos])
                pos += 1
            if seg:
                out.append(("seg", seg))
                seg = []
            branches = [(bits, [g for k, g in self.keyed(reg.ids, bits) if reg.start <= k <= reg.end])
                        for bits in itertools.product((0, 1), repeat=len(reg.ids))]
            out.append(("mix", reg, branches))
            while pos < len(hold) and hold[pos][0] <= reg.end:
                pos += 1
        seg = hold[pos:]
        if seg:
            out.append(("seg", list(seg)))
        return out

    @staticmethod
    def _gate_lists(item):
        return [[g for _, g in item[1]]] if item[0] == "seg" else [gs for _, gs in item[2]]

    def sync_fix(self, regions):
        """Find the first boundary where ASAP layering would let a gate drift
        across it (a first-layer gate of the later item shares no qubit with the
        last layer of the earlier one, in some pair of branches) and grow a
        region to remove it. Returns True if a region changed."""
        items = self.items(regions)
        for it in items:
            if it[0] == "mix" and any(not gs for _, gs in it[2]):
                reg = it[1]
                before = [k for k, _ in self.hold if k < reg.start]
                after = [k for k, _ in self.hold if k > reg.end]
                if before:
                    reg.start = before[-1]
                else:
                    reg.end = after[0]
                reg.sync = True
                return True
        for x, y in zip(items, items[1:]):
            lasts = []
            for gs in self._gate_lists(x):
                lay = layers(gs)
                lasts.append({q for i in lay[-1] for q in gs[i][1]})
            ok = True
            for gs in self._gate_lists(y):
                first = [gs[i] for i in layers(gs)[0]]
                if any(not set(g[1]) & last for g in first for last in lasts):
                    ok = False
                    break
            if ok:
                continue
            if x[0] == "seg" and y[0] == "mix":
                y[1].start = x[1][-1][0]
                y[1].sync = True
            elif x[0] == "mix" and y[0] == "seg":
                x[1].end = y[1][0][0]
                x[1].sync = True
            else:
                x[1].end = y[1].start
                x[1].sync = True
            return True
        return False


@functools.lru_cache(maxsize=256)
def plan(problem: Problem, barrier: bool = False) -> Plan:
    """Mixing regions for v2. Start from each decision's gap (its uncompute
    through its recompute), merge overlapping gaps into groups, then grow
    regions until (1) every branch of a group leaves the physical layout
    outside its region equal to the all-hold layout, and (2) unless barrier is
    set, ASAP layering composes across every region boundary in every pair of
    branches, so the gap-local mixture equals the unbarriered circuit exactly.
    A region that keeps growing merges with its neighbours and, at the limit,
    covers the whole circuit, which is v1."""
    pl = _Planner(problem)
    regions = [_Region((dec.free_after, 2), (dec.recompute_before, 0), (i,))
               for i, dec in enumerate(problem.decisions)]
    while True:
        regions = _merge_overlapping(regions)
        if any([pl.grow_for_layout(reg) for reg in regions]):
            continue
        if not barrier and pl.sync_fix(regions):
            continue
        break
    sp = space(problem)
    items = []
    for it in pl.items(regions):
        if it[0] == "seg":
            items.append(("seg", _layer_specs(sp.local([g for _, g in it[1]]), sp.m)))
        else:
            items.append(("mix", it[1].ids,
                          tuple((bits, _layer_specs(sp.local(gs), sp.m)) for bits, gs in it[2])))
    groups = tuple(Group(r.ids, r.start, r.end, r.layout, r.sync) for r in regions)
    return Plan(sp, bool(barrier), groups, tuple(items))


def _bits_array(bits):
    return np.array(bits, dtype=float).reshape(len(bits), -1)


@functools.partial(jax.jit, static_argnums=(1,))
def _branch_weights(rg, bits):
    """w[b, k] = prod_i (rg[b, i] if bits[k][i] else 1 - rg[b, i]) for a batch rg (B, g)."""
    D = jnp.asarray(_bits_array(bits))
    return jnp.prod(D[None] * rg[:, None, :] + (1 - D[None]) * (1 - rg[:, None, :]), axis=-1)


@functools.partial(jax.jit, static_argnums=(2,))
def _branch_weight_grad(rg, f, bits):
    """d/d rg of sum_k w[b, k] f[b, k], per batch row."""
    return jax.grad(lambda x: jnp.sum(_branch_weights(x, bits) * f))(rg)


@jax.jit
def _pair(O, rho):
    """Re <O, rho> = Re sum_ij O_ij rho_ij for a batch of rho (and of O)."""
    return jnp.real(jnp.sum(O * rho, axis=(-2, -1)))


def _mixture_forward(pl: Plan, r, rho0, rates, noisy):
    """v2 forward on a batch: r (B, N), rho0 (D, D) -> rho (B, D, D)."""
    r = jnp.asarray(r, dtype=jnp.float64)
    rho = jnp.broadcast_to(rho0, (r.shape[0],) + rho0.shape)
    for item in pl.items:
        if item[0] == "seg":
            rho = _segment(item[1], pl.space.m, noisy)(rho, rates)
            continue
        _, ids, branches = item
        w = _branch_weights(r[:, list(ids)], tuple(bits for bits, _ in branches)).astype(jnp.complex128)
        rho = sum(w[:, k, None, None] * _segment(specs, pl.space.m, noisy)(rho, rates)
                  for k, (_, specs) in enumerate(branches))
    return rho


class GapLocal:
    """v2 soft fidelity F(r) and its gradient for a batch of r (B, N).

    Every region and stretch is a fixed linear channel and F is linear in each
    group's weights, so the gradient comes from one adjoint (Heisenberg-picture)
    pass: the observable |psi><psi| is carried backwards through the transposed
    channels, and dF/dr for a group is sum_k dw_k/dr <O_out, S_k(rho_in)>, with
    <O_out, S_k(rho_in)> = <S_k^T(O_out), rho_in>. Each segment is compiled on
    its own, so compile time grows linearly with the circuit."""

    def __init__(self, problem: Problem, noise: NoiseParams | None = None, barrier: bool = False):
        noise = NoiseParams.none() if noise is None else noise
        self.plan = plan(problem, bool(barrier))
        self.rates, self.noisy = noise_rates(noise)
        self.rho0, psi = _initial(problem)
        self.O = psi.conj()[:, None] * psi[None, :]
        self.N = len(problem.decisions)

    def _seg(self, specs, transpose=False):
        return _segment(specs, self.plan.space.m, self.noisy, transpose)

    def value(self, r):
        r = jnp.atleast_2d(jnp.asarray(r, dtype=jnp.float64))
        return _pair(self.O, _mixture_forward(self.plan, r, self.rho0, self.rates, self.noisy))

    def value_and_grad(self, r):
        r = jnp.atleast_2d(jnp.asarray(r, dtype=jnp.float64))
        B = r.shape[0]
        rho = jnp.broadcast_to(self.rho0, (B,) + self.rho0.shape)
        inputs = []
        for item in self.plan.items:
            inputs.append(rho)
            if item[0] == "seg":
                rho = self._seg(item[1])(rho, self.rates)
            else:
                _, ids, branches = item
                w = _branch_weights(r[:, list(ids)], tuple(b for b, _ in branches)).astype(jnp.complex128)
                rho = sum(w[:, k, None, None] * self._seg(specs)(rho, self.rates)
                          for k, (_, specs) in enumerate(branches))
        F = _pair(self.O, rho)
        grad = jnp.zeros((B, self.N))
        C = jnp.broadcast_to(self.O, rho.shape)
        for item, rho_in in zip(reversed(self.plan.items), reversed(inputs)):
            if item[0] == "seg":
                C = self._seg(item[1], True)(C, self.rates)
                continue
            _, ids, branches = item
            bits = tuple(b for b, _ in branches)
            rg = r[:, list(ids)]
            A = [self._seg(specs, True)(C, self.rates) for _, specs in branches]
            f = jnp.stack([_pair(Ak, rho_in) for Ak in A], axis=1)
            grad = grad.at[:, list(ids)].add(_branch_weight_grad(rg, f, bits))
            w = _branch_weights(rg, bits).astype(jnp.complex128)
            C = sum(w[:, k, None, None] * Ak for k, Ak in enumerate(A))
        return F, grad


def mixture_fidelity(problem: Problem, r, noise: NoiseParams | None = None, barrier: bool = False):
    """Fidelity of the v2 soft circuit to the target for one r (N,).
    Differentiable with jax.grad; GapLocal gives the same gradient by an adjoint pass."""
    noise = NoiseParams.none() if noise is None else noise
    rates, noisy = noise_rates(noise)
    rho0, psi = _initial(problem)
    rho = _mixture_forward(plan(problem, bool(barrier)), jnp.atleast_1d(jnp.asarray(r))[None], rho0, rates, noisy)
    return fidelity(rho[0], psi)


def simulate_mixture(problem: Problem, r, noise: NoiseParams | None = None, barrier: bool = False):
    """v2 soft circuit: each group of overlapping gaps is mixed once at the end
    of its region, r-weighted over the group's branches, so the cost grows with
    the number of groups and the largest group, not with 2^N. Each region and
    each stretch between regions is layered on its own. With barrier=False the
    regions are grown until that layering equals the unbarriered ASAP layering,
    so this equals simulate_mixture_exact(problem, r, noise); with barrier=True
    the regions are the minimal ones and this equals
    simulate_mixture_exact(problem, r, noise, barrier=True). Differentiable in r."""
    noise = NoiseParams.none() if noise is None else noise
    rates, noisy = noise_rates(noise)
    pl = plan(problem, bool(barrier))
    rho0, _ = _initial(problem)
    rho = _mixture_forward(pl, jnp.atleast_1d(jnp.asarray(r))[None], rho0, rates, noisy)
    return pl.space.embed(rho[0])


# ---------------------------------------------------------------------------
# One discrete schedule
# ---------------------------------------------------------------------------

def _schedule_specs(problem: Problem, d, barrier: bool):
    sp = space(problem)
    if not barrier:
        return [_layer_specs(sp.local(physical_schedule(problem, d)), sp.m)]
    parts, cur, label = [], [], None
    bounds = plan(problem, True).boundaries
    for k, g in _keyed_physical(problem, d):
        lab = next((("in", i) for i, (s, e) in enumerate(bounds) if s <= k <= e),
                   ("out", sum(e < k for _, e in bounds)))
        if lab != label and cur:
            parts.append(cur)
            cur = []
        label = lab
        cur.append(g)
    if cur:
        parts.append(cur)
    return [_layer_specs(sp.local(p), sp.m) for p in parts]


def _run_local(problem: Problem, d, noise: NoiseParams, barrier: bool):
    rates, noisy = noise_rates(noise)
    rho, _ = _initial(problem)
    for specs in _schedule_specs(problem, tuple(int(x) for x in d), barrier):
        rho = _run_layers(rho, rates, specs, space(problem).m, noisy)
    return rho


def run_discrete(problem: Problem, d, noise: NoiseParams | None = None, barrier: bool = False):
    """Density matrix (all n qubits) after prep (noiseless) and the physical
    schedule for 0/1 vector d: per ASAP layer, each gate then its depolarizing
    channel, then idle noise on every untouched qubit. barrier=True layers each
    minimal v2 region (plan(problem, barrier=True)) and each stretch between
    regions separately. Works for Problems
    with no decisions (d = ())."""
    noise = NoiseParams.none() if noise is None else noise
    return space(problem).embed(_run_local(problem, d, noise, barrier))


def discrete_fidelity(problem: Problem, d, noise: NoiseParams | None = None, barrier: bool = False) -> float:
    """Fidelity of run_discrete(problem, d, noise, barrier) to the target,
    computed on the active qubits only."""
    noise = NoiseParams.none() if noise is None else noise
    _, psi = _initial(problem)
    return float(fidelity(_run_local(problem, d, noise, barrier), psi))


run_discrete.fidelity = discrete_fidelity


# ---------------------------------------------------------------------------
# All schedules at once
# ---------------------------------------------------------------------------

def _half_split(pl: Plan):
    """(cut, n): the item index that best halves the decisions, and the larger side's count."""
    sizes = [len(item[1]) if item[0] == "mix" else 0 for item in pl.items]
    cut = min(range(len(sizes) + 1), key=lambda k: max(sum(sizes[:k]), sum(sizes[k:])))
    return cut, max(sum(sizes[:cut]), sum(sizes[cut:]))


def fidelity_split(problem: Problem, barrier: bool = False):
    """The plan item where schedule_fidelities meets in the middle, or None
    when it simulates each schedule on its own."""
    if barrier:
        return None
    pl = plan(problem, False)
    cut, side = _half_split(pl)
    return cut if 16 * 4 ** pl.space.m * 2 ** side <= EXACT_STATE_BYTES else None


def _all_branches(state, items, run, rates, m, noisy, n_decisions):
    """`state` pushed through every branch combination of `items`: the results,
    flattened and stacked, and each one's share of the all_schedules index."""
    states, codes = [state], np.zeros(1, dtype=np.int64)
    for item in items:
        if item[0] == "seg":
            states = [run(s, rates, item[1], m, noisy) for s in states]
            continue
        _, ids, branches = item
        states = [run(s, rates, specs, m, noisy) for _, specs in branches for s in states]
        offsets = [sum(b << (n_decisions - 1 - i) for i, b in zip(ids, bits)) for bits, _ in branches]
        codes = np.concatenate([codes + o for o in offsets])
    return np.stack([np.asarray(s).reshape(-1) for s in states]), codes


def _meet_in_the_middle(problem: Problem, noise: NoiseParams, pl: Plan, cut: int):
    """Every F_d from the plan: states run forward through the items before
    `cut`, the observable |psi><psi| runs backward through the rest, and one
    matrix product pairs every state with every observable."""
    rates, noisy = noise_rates(noise)
    rho0, psi = _initial(problem)
    N, m = len(problem.decisions), pl.space.m
    rho, head = _all_branches(rho0, pl.items[:cut], _run_layers, rates, m, noisy, N)
    obs, tail = _all_branches(psi.conj()[:, None] * psi[None, :], pl.items[cut:][::-1], _run_layers_transpose,
                              rates, m, noisy, N)
    fids = np.empty(2 ** N)
    fids[tail[:, None] + head[None, :]] = np.real(obs @ rho.T)
    return fids


# ---------------------------------------------------------------------------
# v1: exact enumeration
# ---------------------------------------------------------------------------

def all_schedules(n_decisions):
    """All 0/1 vectors, in itertools.product order (d = (0,..,0) first)."""
    return list(itertools.product((0, 1), repeat=n_decisions))


def schedule_weights(r):
    """w(d) = prod_i r_i^d_i (1 - r_i)^(1 - d_i) for every d in all_schedules order."""
    r = jnp.atleast_1d(jnp.asarray(r, dtype=jnp.float64))
    D = jnp.asarray(np.array(all_schedules(r.shape[0]), dtype=float).reshape(-1, r.shape[0]))
    return jnp.prod(D * r[None, :] + (1 - D) * (1 - r[None, :]), axis=1)


def _check_exact(problem, max_decisions: int = MAX_EXACT_DECISIONS):
    N = len(problem.decisions)
    if N > max_decisions:
        raise ValueError("exact enumeration runs 2^N schedules; N = %d is over the limit %d"
                         % (N, max_decisions))
    return N


def simulate_mixture_exact(problem: Problem, r, noise: NoiseParams | None = None, barrier: bool = False):
    """v1 reference: sum_d w(d) rho_d over all 2^N decision vectors. Each
    decision's uncompute and recompute blocks are one coin flip, so the mixture
    never contains a branch that uncomputes without recomputing.
    Differentiable in r."""
    noise = NoiseParams.none() if noise is None else noise
    N = _check_exact(problem)
    rhos = jnp.stack([_run_local(problem, d, noise, barrier) for d in all_schedules(N)])
    w = schedule_weights(r).astype(rhos.dtype)
    return space(problem).embed(jnp.tensordot(w, rhos, axes=1))


@functools.lru_cache(maxsize=256)
def _schedule_fidelities(problem: Problem, noise: NoiseParams, barrier: bool):
    N = len(problem.decisions)
    cut = fidelity_split(problem, barrier)
    if cut is not None:
        return _meet_in_the_middle(problem, noise, plan(problem, False), cut)
    return np.array([discrete_fidelity(problem, d, noise, barrier) for d in all_schedules(N)])


def schedule_fidelities(problem: Problem, noise: NoiseParams | None = None, barrier: bool = False,
                        max_decisions: int = MAX_EXACT_DECISIONS):
    """F_d for every d in all_schedules order (numpy array, cached). The v1
    soft fidelity is linear in these: F(r) = sum_d w(d) F_d.

    Unbarriered, the F_d come from the gap-local plan by meet-in-the-middle,
    which matches discrete_fidelity; each side costs 2^(decisions on that side)
    partial runs, about 2^(N/2) when the plan splits evenly. With barrier=True,
    or when a side's states would exceed EXACT_STATE_BYTES, each schedule is
    simulated on its own. Raises ValueError above max_decisions."""
    noise = NoiseParams.none() if noise is None else noise
    _check_exact(problem, max_decisions)
    return _schedule_fidelities(problem, noise, bool(barrier))


run_discrete.fidelities = schedule_fidelities


@jax.jit
def _exact_value_and_grad(r, fids):
    f = lambda rr: schedule_weights(rr) @ fids
    return jax.vmap(f)(r), jax.vmap(jax.grad(f))(r)


class Exact:
    """v1 soft fidelity F(r) = sum_d w(d) F_d and its gradient for a batch of r
    (B, N), from the 2^N schedule fidelities."""

    def __init__(self, problem: Problem, noise: NoiseParams | None = None, barrier: bool = False, fids=None):
        """fids: the F_d in all_schedules order if already known (for example
        from a brute-force table); otherwise they are simulated."""
        self.fids = jnp.asarray(schedule_fidelities(problem, noise, barrier) if fids is None else fids)
        self.N = len(problem.decisions)

    def value(self, r):
        return self.value_and_grad(r)[0]

    def value_and_grad(self, r):
        return _exact_value_and_grad(jnp.atleast_2d(jnp.asarray(r, dtype=jnp.float64)), self.fids)


def soft_fidelity(problem: Problem, noise: NoiseParams | None = None, method: str = "v2",
                  barrier: bool = False):
    """Soft-fidelity engine with value(r) and value_and_grad(r) on batches r (B, N):
    method "v2" (gap-local, GapLocal) or "v1" (exact enumeration, Exact)."""
    if method == "v2":
        return GapLocal(problem, noise, barrier)
    if method == "v1":
        return Exact(problem, noise, barrier)
    raise ValueError("method must be 'v1' or 'v2', got %r" % (method,))
