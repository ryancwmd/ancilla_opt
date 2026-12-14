"""Discrete search over schedules, scored with the exact objective.

J(d) = (1 - F_d) + lam_a * peak_d + lam_d * (depth_d - depth_0), as baselines.brute_force defines it, with
-log F_d in place of 1 - F_d for fidelity_loss="-logF".

FidelityStore(problem, noise)            -> exact F_d, peak and depth per schedule, each simulated once
decode(problem, r, noise, lam_a, ...)    -> trained probabilities to a schedule: rounding, Bernoulli(r)
                                            samples, then single-flip local search from the rounded d
                                            and from the best sample
greedy(problem, noise, lam_a, ...)       -> best-improvement single flips from hold-all
local_search_restarts(..., k, seed)      -> best of k uniform random starts, each locally searched
exhaustive(problem, noise, lam_a, ...)   -> all 2^N schedules

Every search returns a SearchResult whose `evaluations` counts the distinct schedules it scored, and whose
`seconds` is the search's own time plus its evaluations times the store's median simulation time, so methods
that share a store are timed as if each had run alone, without compilation.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import numpy as np

import baselines as B
import evaluate as E
import sim

DEFAULT_SAMPLES = 16
MAX_EXHAUSTIVE_DECISIONS = 16
TOL = 1e-12


class FidelityStore:
    """Exact metrics of discrete schedules for one (problem, noise), computed on first request.
    `table` (baselines.schedule_table rows) preloads known fidelities, charged zero seconds."""

    def __init__(self, problem, noise, simulator=sim.run_discrete, table=None):
        self.problem = problem
        self.noise = noise
        self.simulator = simulator
        self.N = len(problem.decisions)
        self.depth0 = E.depth(problem, E.zeros(problem))
        self._fid = {}
        self._cost = {}
        self.spent = 0.0
        for row in table or ():
            d = tuple(int(x) for x in row["d"])
            self._fid[d] = (float(row["fidelity"]), 0.0)
            self._cost[d] = (int(row["peak_ancillas"]), int(row["depth"]))

    def metrics(self, d) -> dict:
        d = tuple(int(x) for x in d)
        if d not in self._cost:
            self._cost[d] = (E.peak_ancillas(self.problem, d), E.depth(self.problem, d))
        if d not in self._fid:
            t0 = time.perf_counter()
            f = E.fidelity(self.problem, d, self.noise, self.simulator)
            dt = time.perf_counter() - t0
            self.spent += dt
            self._fid[d] = (f, dt)
        peak, depth = self._cost[d]
        f, dt = self._fid[d]
        return {"fidelity": f, "peak_ancillas": peak, "depth": depth, "seconds": dt}

    def fidelities(self) -> np.ndarray:
        """F_d for every d in all-schedules order (binary counting, all-hold first)."""
        return np.array([self.metrics(d)["fidelity"] for d in itertools.product((0, 1), repeat=self.N)])

    def median_seconds(self) -> float:
        """Median simulation time per schedule simulated here, the first one (which compiles) excluded."""
        times = [dt for _, dt in self._fid.values() if dt > 0][1:]
        return float(np.median(times)) if times else self.spent

    @property
    def simulated(self) -> int:
        return len(self._fid)


class Objective:
    """J(d) for one lam_a over a FidelityStore, recording which schedules this search scored."""

    def __init__(self, store: FidelityStore, lam_a: float, lam_d: float = 0.01, fidelity_loss: str = "1-F"):
        self.store = store
        self.lam_a = float(lam_a)
        self.lam_d = float(lam_d)
        self.fidelity_loss = fidelity_loss
        self.seen = {}

    def __call__(self, d) -> float:
        d = tuple(int(x) for x in d)
        if d not in self.seen:
            self.seen[d] = B.objective(self.store.metrics(d), self.store.depth0, self.lam_a, self.lam_d,
                                       self.fidelity_loss)
        return self.seen[d]

    @property
    def evaluations(self) -> int:
        return len(self.seen)

    def row(self, d) -> dict:
        d = tuple(int(x) for x in d)
        return {"d": d, "J": self(d), **{k: v for k, v in self.store.metrics(d).items() if k != "seconds"}}


@dataclass
class SearchResult:
    d: tuple
    J: float
    evaluations: int
    seconds: float
    info: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"d": list(self.d), "J": self.J, "evaluations": self.evaluations, "seconds": self.seconds,
                **self.info}


def _store(problem, noise, store, simulator):
    return FidelityStore(problem, noise, simulator) if store is None else store


class _Clock:
    """Wall time of a search with every scored schedule charged the store's median simulation time."""

    def __init__(self, obj: Objective):
        self.obj = obj
        self.t0 = time.perf_counter()
        self.spent0 = obj.store.spent

    def seconds(self) -> float:
        elapsed = time.perf_counter() - self.t0
        store = self.obj.store
        return elapsed - (store.spent - self.spent0) + self.obj.evaluations * store.median_seconds()


def flip(d, i) -> tuple:
    return tuple(1 - x if j == i else x for j, x in enumerate(d))


def local_search(obj: Objective, d0, budget: int | None = None) -> tuple[tuple, float, int]:
    """Best-improvement single-flip descent from d0 until no flip lowers J by more than TOL or the
    objective has scored `budget` schedules. Returns (d, J, moves)."""
    d = tuple(int(x) for x in d0)
    J = obj(d)
    moves = 0
    while budget is None or obj.evaluations < budget:
        best = None
        for i in range(len(d)):
            if budget is not None and obj.evaluations >= budget:
                break
            e = flip(d, i)
            Je = obj(e)
            if Je < J - TOL and (best is None or Je < best[1]):
                best = (e, Je)
        if best is None:
            break
        d, J = best
        moves += 1
    return d, J, moves


def decode(problem, r, noise, lam_a: float, lam_d: float = 0.01, samples: int = DEFAULT_SAMPLES, seed: int = 0,
           store: FidelityStore | None = None, simulator=sim.run_discrete,
           fidelity_loss: str = "1-F") -> SearchResult:
    """Schedule from trained probabilities r: score the 0.5-rounded d and `samples` draws from Bernoulli(r)
    (numpy seed `seed`), then local_search from the rounded d and from the best draw, and keep the better
    end point. The result is never worse than local search from rounding alone (samples = 0)."""
    obj = Objective(_store(problem, noise, store, simulator), lam_a, lam_d, fidelity_loss)
    clock = _Clock(obj)
    r = np.asarray(r, dtype=float).reshape(-1)
    rounded = E.round_decisions(r)
    rng = np.random.default_rng(seed)
    draws = [tuple(int(x) for x in rng.random(len(r)) < r) for _ in range(samples)]
    best_draw = min(draws, key=lambda d: (obj(d), draws.index(d))) if draws else rounded
    sampled = obj.evaluations
    starts = [rounded] if best_draw == rounded else [rounded, best_draw]
    ends = [(local_search(obj, s), s) for s in starts]
    (d, J, moves), start = min(ends, key=lambda e: e[0][1])
    return SearchResult(d, J, obj.evaluations, clock.seconds(),
                        {"rounded_d": list(rounded), "rounded_J": obj(rounded), "start_d": list(start),
                         "start_J": obj(start), "best_draw_d": list(best_draw), "sampled_evaluations": sampled,
                         "moves": moves, "samples": samples})


def greedy(problem, noise, lam_a: float, lam_d: float = 0.01, store: FidelityStore | None = None,
           simulator=sim.run_discrete, fidelity_loss: str = "1-F") -> SearchResult:
    """From hold-all, apply the single flip that lowers J most until none does."""
    obj = Objective(_store(problem, noise, store, simulator), lam_a, lam_d, fidelity_loss)
    clock = _Clock(obj)
    d, J, moves = local_search(obj, E.zeros(problem))
    return SearchResult(d, J, obj.evaluations, clock.seconds(), {"moves": moves})


def local_search_restarts(problem, noise, lam_a: float, lam_d: float = 0.01, k: int | None = 8, seed: int = 0,
                          budget: int | None = None, store: FidelityStore | None = None,
                          simulator=sim.run_discrete, fidelity_loss: str = "1-F") -> SearchResult:
    """Best of k uniform random starts, each followed by local_search. With `budget`, restarts continue
    (up to k, or without limit for k=None) while fewer than `budget` schedules have been scored, and the
    last descent stops at the budget."""
    if k is None and budget is None:
        raise ValueError("local_search_restarts needs k or budget")
    obj = Objective(_store(problem, noise, store, simulator), lam_a, lam_d, fidelity_loss)
    clock = _Clock(obj)
    rng = np.random.default_rng(seed)
    N = len(problem.decisions)
    best, starts = None, 0
    while (k is None or starts < k) and (budget is None or obj.evaluations < budget):
        d0 = tuple(int(x) for x in rng.integers(0, 2, N))
        d, J, _ = local_search(obj, d0, budget)
        starts += 1
        if best is None or J < best[1] - TOL:
            best = (d, J)
        if obj.evaluations >= 2 ** N:
            break
    return SearchResult(best[0], best[1], obj.evaluations, clock.seconds(), {"starts": starts})


def exhaustive(problem, noise, lam_a: float, lam_d: float = 0.01, store: FidelityStore | None = None,
               simulator=sim.run_discrete, fidelity_loss: str = "1-F") -> SearchResult:
    """Argmin of J over all 2^N schedules; exact ties go to the earlier one in binary counting order,
    as in baselines.argmin_table."""
    N = len(problem.decisions)
    if N > MAX_EXHAUSTIVE_DECISIONS:
        raise ValueError("exhaustive search refuses N = %d (limit %d)" % (N, MAX_EXHAUSTIVE_DECISIONS))
    obj = Objective(_store(problem, noise, store, simulator), lam_a, lam_d, fidelity_loss)
    clock = _Clock(obj)
    best = None
    for d in itertools.product((0, 1), repeat=N):
        J = obj(d)
        if best is None or J < best[1]:
            best = (d, J)
    return SearchResult(best[0], best[1], obj.evaluations, clock.seconds())
