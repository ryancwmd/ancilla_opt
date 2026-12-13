"""Benchmark tables over many noise settings, shared by the noise studies."""
from __future__ import annotations

import functools

from common import circuits, git_rev, noise_dict

import baselines as B
import sim
from noise import NoiseParams

LAM_D = 0.01
USABLE_FIDELITY = 0.1
BENCHMARKS = tuple(circuits.BENCHMARKS)


@functools.lru_cache(maxsize=None)
def problem(name: str):
    return circuits.BENCHMARKS[name]()


@functools.lru_cache(maxsize=None)
def structure(name: str) -> tuple:
    return tuple(B.schedule_table(problem(name)))


def table(name: str, noise: NoiseParams) -> list:
    """baselines.schedule_table rows of a benchmark under `noise`, reusing the
    noise-independent columns across settings."""
    fids = sim.schedule_fidelities(problem(name), noise)
    return [{**row, "fidelity": float(f)} for row, f in zip(structure(name), fids)]


def peak_levels(rows) -> list:
    return sorted({row["peak_ancillas"] for row in rows})


def best_at_peak(rows, peak: int, lam_d: float = LAM_D, fidelity_loss: str = "1-F") -> dict:
    """Argmin of J among the schedules with exactly this peak."""
    depth0 = rows[0]["depth"]
    level = [row for row in rows if row["peak_ancillas"] == peak]
    return min(level, key=lambda row: B.objective(row, depth0, 0.0, lam_d, fidelity_loss))


def first_flip(flips) -> float:
    """lam_a of the first flip; 0 when the lowest peak already wins at lam_a = 0."""
    return flips[0]["lam_a"] if flips else 0.0


def bits(d) -> str:
    return "".join(str(int(x)) for x in d)


def base_config(script: str, quick: bool) -> dict:
    return {"script": script, "quick": quick, "lam_d": LAM_D, "noise": noise_dict(NoiseParams()), "git": git_rev()}


def noise_text(cfg) -> str:
    n = cfg["noise"]
    return ("Base noise: p1 = %g, p2 = %g, p3 = 1-(1-p2)^6, t_layer = %g µs, T1 = %g µs, T2 = %g µs; lam_d = %g."
            % (n["p1"], n["p2"], n["t_layer_us"], n["T1_us"], n["T2_us"], cfg["lam_d"]))
