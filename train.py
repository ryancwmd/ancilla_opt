"""Training loop and lambda sweep (workstream A).

train(problem, noise, lam_a, ...)   -> TrainResult (final z, final r, history)
train_batch(problem, noise, ...)    -> final r for many (lam_a, z0) runs trained together
sweep_lambda(problem, ...)          -> final r for 21 log-spaced lam_a x noise scales

One logit z_i per decision, r_i = sigmoid(z_i) = probability of freeing,
initialised at z0 (default 0). Adam (optax) on z; beta rises linearly from
beta[0] to beta[1]. Runs are trained as a batch: each step asks the
soft-fidelity engine for F and dF/dr of every run at once ("auto" picks v1 or
v2 by method_costs), and one jitted function adds the other loss terms and
their gradient.
Adam acts elementwise, so batched runs are independent.
"""
from __future__ import annotations

import functools
import json
import os
import time
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import optax

jax.config.update("jax_enable_x64", True)

import loss as loss_mod
import sim
from noise import NoiseParams
from problem import Problem

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
DEFAULT_SCALES = (0.0, 0.5, 1.0, 2.0)
STATE_BUDGET_BYTES = 2 ** 30
BRANCH_STEP_COST = 0.4
TABLE_SCHEDULE_COST = 0.05
METHODS = ("auto", "v1", "v2")


def default_lam_grid():
    return np.geomspace(0.01, 0.3, 21)


@dataclass
class TrainResult:
    z: np.ndarray
    r: np.ndarray
    history: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)

    def to_dict(self):
        return {"config": self.config, "z": self.z.tolist(), "r": self.r.tolist(),
                "history": {k: np.asarray(v).tolist() for k, v in self.history.items()}}


@functools.partial(jax.jit, static_argnames=("use_budget", "fidelity_loss"))
def _loss_grad(z, F, dF, data, lam_a, lam_d, beta, budget, use_budget, fidelity_loss):
    def one(zz, ff, gg, la):
        return loss_mod.loss_terms(zz, ff, gg, data, la, lam_d, beta, budget if use_budget else None,
                                   fidelity_loss)
    (L, aux), g = jax.vmap(jax.value_and_grad(one, has_aux=True))(z, F, dF, lam_a)
    return L, aux, g


@functools.partial(jax.jit, static_argnames=("lr",))
def _adam_step(z, g, state, lr):
    upd, state = optax.adam(lr).update(g, state, z)
    return optax.apply_updates(z, upd), state


def initial_logits(n: int, seed: int = 0, init_std: float = 0.0, z0=None) -> np.ndarray:
    """z0 if given, else init_std * standard normal from `seed` (0 when init_std = 0)."""
    if z0 is not None:
        z0 = np.asarray(z0, dtype=float).reshape(-1)
        if z0.shape != (n,):
            raise ValueError("z0 has shape %r, expected (%d,)" % (z0.shape, n))
        return z0
    if init_std == 0:
        return np.zeros(n)
    return init_std * np.random.default_rng(seed).standard_normal(n)


def method_costs(problem: Problem, steps: int, runs: int, barrier: bool = False) -> dict:
    """Estimated training cost of each engine, in v2 branch-steps (one branch of
    the gap-local plan, forward plus adjoint, for one run and one step).

    v1 computes all 2^N schedule fidelities once, after which steps are nearly
    free. A schedule costs TABLE_SCHEDULE_COST branch-steps when
    sim.schedule_fidelities meets in the middle (0.03-0.09 measured for
    N = 8 to 12), and 1 / BRANCH_STEP_COST when it runs each schedule on its
    own. v1 is unavailable above sim.MAX_EXACT_DECISIONS. v2 evaluates every
    branch per step and per run."""
    N = len(problem.decisions)
    v1 = float("inf")
    if N <= sim.MAX_EXACT_DECISIONS:
        per_schedule = 1 / BRANCH_STEP_COST if sim.fidelity_split(problem, barrier) is None else TABLE_SCHEDULE_COST
        v1 = per_schedule * 2 ** N
    v2 = float(steps * runs * sim.plan(problem, barrier).summary()["branches_per_eval"])
    return {"v1": v1, "v2": v2}


def resolve_method(problem: Problem, method: str, steps: int, runs: int, barrier: bool = False) -> str:
    """"v1" or "v2": the explicit choice, or for "auto" the cheaper by method_costs."""
    if method not in METHODS:
        raise ValueError("method must be one of %s, got %r" % (METHODS, method))
    if method != "auto":
        return method
    costs = method_costs(problem, steps, runs, barrier)
    return "v1" if costs["v1"] <= costs["v2"] else "v2"


def _chunk_size(problem: Problem, method: str) -> int:
    if method != "v2":
        return 1 << 16
    pl = sim.plan(problem)
    per_run = 16 * 4 ** pl.space.m * (len(pl.items) + 4)
    return max(1, STATE_BUDGET_BYTES // per_run)


def _train_chunk(engine, data, z0s, lam_as, lam_d, steps, lr, beta, budget, keep_history, fidelity_loss):
    z = jnp.asarray(z0s)
    lam_as = jnp.asarray(lam_as)
    state = optax.adam(lr).init(z)
    denom = max(steps - 1, 1)
    hist = []
    for t in range(steps):
        beta_t = beta[0] + (beta[1] - beta[0]) * t / denom
        F, dF = engine.value_and_grad(jax.nn.sigmoid(z))
        L, aux, g = _loss_grad(z, F, dF, data, lam_as, float(lam_d), float(beta_t),
                               float(budget if budget is not None else 0.0), use_budget=budget is not None,
                               fidelity_loss=fidelity_loss)
        if keep_history or t == steps - 1:
            hist.append({"loss": L, "F": aux["F"], "smoothmax": aux["smoothmax"], "peak_term": aux["peak_term"],
                         "depth_term": aux["depth_term"], "r": aux["r"], "beta": jnp.full(L.shape, beta_t),
                         "grad_norm": jnp.linalg.norm(g, axis=1)})
        z, state = _adam_step(z, g, state, lr=float(lr))
    history = {k: np.stack([np.asarray(h[k]) for h in hist], axis=1) for k in hist[0]}
    return np.asarray(z), history


def train_batch(problem: Problem, noise: NoiseParams | None, lam_as, z0s=None, lam_d: float = 0.01,
                steps: int = 300, lr: float = 0.1, beta=(2.0, 20.0), budget: float | None = None,
                method: str = "auto", barrier: bool = False, keep_history: bool = False, engine=None,
                chunk: int | None = None, fidelity_loss: str = "1-F") -> dict:
    """Train one run per row of (lam_as, z0s), batched through one engine.
    Returns {"z", "r", "final_loss", "final_F", "method"} with one row per run,
    and "history" (per-step arrays, run x step x ...) with keep_history=True.
    method: "auto", "v1" or "v2" (resolve_method); a given engine is used as is.
    v2 runs are split into chunks whose density matrices fit in about 1 GiB."""
    noise = NoiseParams.none() if noise is None else noise
    lam_as = np.asarray(lam_as, dtype=float).reshape(-1)
    N = len(problem.decisions)
    z0s = np.zeros((len(lam_as), N)) if z0s is None else np.asarray(z0s, dtype=float).reshape(len(lam_as), N)
    if engine is None:
        method = resolve_method(problem, method, int(steps), len(lam_as), barrier)
        engine = sim.soft_fidelity(problem, noise, method, barrier)
    else:
        method = "v1" if isinstance(engine, sim.Exact) else "v2"
    data = loss_mod.make_loss_data(problem)
    chunk = chunk or _chunk_size(problem, method)
    zs, hists = [], []
    for i in range(0, len(lam_as), chunk):
        z, h = _train_chunk(engine, data, z0s[i:i + chunk], lam_as[i:i + chunk], lam_d, int(steps), lr, beta,
                            budget, keep_history, fidelity_loss)
        zs.append(z)
        hists.append(h)
    z = np.concatenate(zs)
    history = {k: np.concatenate([h[k] for h in hists]) for k in hists[0]}
    out = {"z": z, "r": np.asarray(jax.nn.sigmoid(z)), "final_loss": history["loss"][:, -1],
           "final_F": history["F"][:, -1], "method": method}
    if keep_history:
        out["history"] = history
    return out


def _config(problem, noise, **kw):
    cfg = {"problem": problem.name, "n_decisions": len(problem.decisions),
           "decision_ids": [d.id for d in problem.decisions], "noise": noise.to_dict()}
    cfg.update(kw)
    return cfg


def _save(obj, out):
    if not out:
        return
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(obj, f, indent=1)


def train(problem: Problem, noise: NoiseParams | None, lam_a: float, lam_d: float = 0.01,
          steps: int = 300, lr: float = 0.1, beta=(2.0, 20.0), seed: int = 0, init_std: float = 0.0,
          z0=None, budget: float | None = None, method: str = "auto", barrier: bool = False,
          engine=None, out: str | None | bool = None, fidelity_loss: str = "1-F") -> TrainResult:
    """Train the logits z for one lam_a from initial_logits(N, seed, init_std, z0).
    method: "v2" (gap-local soft circuit), "v1" (exact enumeration) or "auto"
    (the cheaper of the two by method_costs); config["method"] records the choice. `out`: JSON
    path, None for results/train_<name>_la<lam_a>_<noise>.json, False to skip saving."""
    noise = NoiseParams.none() if noise is None else noise
    t0 = time.time()
    start = initial_logits(len(problem.decisions), seed, init_std, z0)
    res = train_batch(problem, noise, [lam_a], start[None], lam_d=lam_d, steps=steps, lr=lr, beta=beta,
                      budget=budget, method=method, barrier=barrier, keep_history=True, engine=engine,
                      fidelity_loss=fidelity_loss)
    out_res = TrainResult(
        z=res["z"][0], r=res["r"][0],
        history={k: v[0] for k, v in res["history"].items()},
        config=_config(problem, noise, lam_a=float(lam_a), lam_d=float(lam_d), steps=int(steps),
                       lr=float(lr), beta=list(map(float, beta)), seed=int(seed), init_std=float(init_std),
                       z0=start.tolist(), budget=budget, method=res["method"], barrier=bool(barrier),
                       fidelity_loss=fidelity_loss, seconds=time.time() - t0),
    )
    if out is None:
        out = os.path.join(RESULTS_DIR, "train_%s_la%.4g_%s.json"
                           % (problem.name, lam_a, noise.source.replace(" ", "")))
    _save(out_res.to_dict(), out)
    return out_res


def sweep_lambda(problem: Problem, base_noise: NoiseParams | None = None, scales=DEFAULT_SCALES,
                 lam_as=None, lam_d: float = 0.01, steps: int = 300, lr: float = 0.1,
                 beta=(2.0, 20.0), seed: int = 0, budget: float | None = None, method: str = "auto",
                 barrier: bool = False, out: str | None | bool = None, fidelity_loss: str = "1-F") -> dict:
    """Train for every lam_a (default 21 log-spaced values in [0.01, 0.3]) at
    each noise scale s (scale 0 = noiseless), from z = 0.

    Returns {"lam_a": [...], "scales": [...], "runs": {str(s): {"r": [[r_i] per lam_a],
    "z": ..., "noise": {...}, "final_loss": [...], "final_F": [...]}}}."""
    base_noise = NoiseParams() if base_noise is None else base_noise
    lam_as = default_lam_grid() if lam_as is None else np.asarray(lam_as, dtype=float)
    t0 = time.time()
    runs = {}
    for s in scales:
        noise = base_noise.scaled(s)
        res = train_batch(problem, noise, lam_as, lam_d=lam_d, steps=steps, lr=lr, beta=beta, budget=budget,
                          method=method, barrier=barrier, fidelity_loss=fidelity_loss)
        runs[str(float(s))] = {"scale": float(s), "noise": noise.to_dict(), "z": res["z"].tolist(),
                               "r": res["r"].tolist(), "final_loss": res["final_loss"].tolist(),
                               "final_F": res["final_F"].tolist(), "method": res["method"]}
    result = {"config": {"problem": problem.name, "decision_ids": [d.id for d in problem.decisions],
                         "base_noise": base_noise.to_dict(), "lam_d": float(lam_d), "steps": int(steps),
                         "lr": float(lr), "beta": list(map(float, beta)), "seed": int(seed), "budget": budget,
                         "method": method, "barrier": bool(barrier), "fidelity_loss": fidelity_loss,
                         "seconds": time.time() - t0},
              "lam_a": lam_as.tolist(), "scales": [float(s) for s in scales], "runs": runs}
    if out is None:
        out = os.path.join(RESULTS_DIR, "sweep_%s.json" % problem.name)
    _save(result, out)
    return result


if __name__ == "__main__":
    from circuits import toy
    p = toy()
    for la in (0.01, 0.1):
        res = train(p, NoiseParams.none(), la, out=False)
        print("noiseless lam_a=%g: r=%s" % (la, res.r))
    sw = sweep_lambda(p, out=False)
    for s, run in sw["runs"].items():
        print("s=%s r=%s" % (s, np.round(np.array(run["r"])[:, 0], 3)))
