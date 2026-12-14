"""Shared helpers for experiment scripts (workstream B).

Scripts run as `uv run python experiments/<name>.py` from the repo root. They
use A's noise.NoiseParams and sim.run_discrete when those modules import, and
otherwise fall back to B's numpy stand-ins (circuits.RefNoise and
circuits.reference_run_discrete), recording which one ran in the results.
"""
from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import circuits  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
NOISE_SCALES = (0.0, 0.5, 1.0, 2.0)

# Fidelity term of the reported objective. The libraries default to "1-F"; the experiment scripts pass this.
HEADLINE_LOSS = "-logF"
LOSS_TEXT = {"-logF": "-log F", "1-F": "1 - F"}
# 21-point lam_a sweep per loss: the first flips reach 0.83 under -log F and 0.26 under 1 - F.
SWEEP_RANGE = {"-logF": (0.01, 2.0), "1-F": (0.01, 0.3)}

# Reference palette, light mode, static figures: categorical slots 1-4 in fixed order,
# and the blue sequential ramp (steps 100-700, light = low).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MARKERS = ["o", "s", "^", "D"]
SEQUENTIAL = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
              "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
DISPLAY_NAMES = {"toy": "Toy circuit", "bench2": "Benchmark 2"}


def add_loss_argument(ap):
    ap.add_argument("--fidelity-loss", default=HEADLINE_LOSS, choices=sorted(LOSS_TEXT),
                    help="fidelity term of the objective (write 1-F runs to another --out to keep the headline ones)")


def sweep_lams(fidelity_loss: str) -> tuple:
    lo, hi = SWEEP_RANGE[fidelity_loss]
    return tuple(float(x) for x in np.logspace(np.log10(lo), np.log10(hi), 21))


def display_name(cfg) -> str:
    return DISPLAY_NAMES.get(cfg["problem"], cfg["problem"])


def style_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2)


def noise_caption(cfg) -> str:
    n = cfg["noise"][str(1.0)]
    return ("Noise at s = 1: p1 = %g, p2 = %g, p3 = 1-(1-p2)^6, t_layer = %g µs, T1 = %g µs, T2 = %g µs; "
            "s scales error rates by s and T1, T2 by 1/s. Fidelity loss %s, lam_d = %g. %s"
            % (n["p1"], n["p2"], n["t_layer_us"], n["T1_us"], n["T2_us"],
               LOSS_TEXT[cfg.get("fidelity_loss", "1-F")], cfg["lam_d"], cfg["backend"]))


def have_a() -> bool:
    try:
        import noise  # noqa: F401
        import sim  # noqa: F401
        return hasattr(sim, "run_discrete") and hasattr(noise, "NoiseParams")
    except ImportError:
        return False


def get_backend(which: str = "auto"):
    """Return (noise_factory(s), simulator, label). which: auto | a | reference."""
    if which == "auto":
        which = "a" if have_a() else "reference"
    if which == "a":
        import noise
        import sim
        base = noise.NoiseParams()
        return (lambda s: noise.NoiseParams.none() if s == 0 else base.scaled(s)), sim.run_discrete, "A: sim.run_discrete"
    if which == "reference":
        base = circuits.RefNoise()
        return (lambda s: circuits.RefNoise.none() if s == 0 else base.scaled(s)), \
            circuits.reference_run_discrete, "B: circuits.reference_run_discrete (numpy cross-check)"
    raise ValueError("unknown backend %r" % (which,))


def noise_dict(noise) -> dict:
    out = {}
    for f in ("p1", "p2", "p3", "t_layer_us", "T1_us", "T2_us", "source"):
        v = getattr(noise, f, None)
        out[f] = None if v is None else (str(v) if isinstance(v, float) and math.isinf(v) else v)
    return out


def git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _jsonable(x):
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return _jsonable(dataclasses.asdict(x))
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, complex):
        return [x.real, x.imag]
    if isinstance(x, float) and math.isinf(x):
        return str(x)
    try:
        import numpy as np
        if isinstance(x, np.generic):
            return _jsonable(x.item())
        if isinstance(x, np.ndarray):
            return _jsonable(x.tolist())
    except ImportError:
        pass
    if hasattr(x, "tolist"):          # jax arrays
        return _jsonable(x.tolist())
    return x


def write_json(name: str, obj, indent: int | None = 1) -> pathlib.Path:
    """results/<name>.json; indent=None writes it compactly, for large tables."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / ("%s.json" % name)
    seps = (",", ":") if indent is None else None
    path.write_text(json.dumps(_jsonable(obj), indent=indent, separators=seps))
    return path


def md_table(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"
