"""Score Reqomp's converted circuits with our metrics and noise model.

    uv run python reqomp_adapter/score.py [names...]

Reads reqomp_adapter/results/raw/<name>.json (from run_reqomp.py) and writes
reqomp_adapter/results/<name>.json with "runs": one entry per successful budget
carrying budget, qubits, peak_ancillas, depth, two_qubit_equiv, gate counts and
fidelity_<s> for each integration noise scale s. Reqomp's Margolus rccx is
scored as ccx (6 two-qubit-equivalent, same noise as a Toffoli) so the numbers
compare directly with our schedules; two_qubit_equiv_native counts rccx as 3.
The noiseless fidelity checks that the converted circuit reproduces our target
with every ancilla returned to |0>.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import evaluate as E
import problem as P
import sim
from common import NOISE_SCALES, get_backend, noise_dict

NATIVE_2Q = {"rccx": 3}
DEFAULT = ("toy", "bench2", "chain6", "chain10", "overlap8", "overlap9")


def embed_target(p: P.Problem, n_ancilla_qubits: int) -> tuple:
    """Our target with data qubits at 0..D-1 (order kept) and the ancillas in |0>."""
    psi = np.asarray(p.target_state).reshape((2,) * p.n_qubits)
    index = tuple(slice(None) if q in p.data_qubits else 0 for q in range(p.n_qubits))
    data = psi[index].reshape(-1)
    zero = np.zeros(2 ** n_ancilla_qubits)
    zero[0] = 1.0
    return tuple(complex(x) for x in np.kron(data, zero))


def as_problem(p: P.Problem, name: str, gates, n: int) -> P.Problem:
    remap = {q: i for i, q in enumerate(p.data_qubits)}
    prep = tuple((g, tuple(remap[q] for q in qs)) for g, qs in p.prep)
    ours = tuple(("ccx" if g == "rccx" else g, tuple(qs)) for g, qs in gates)
    out = P.Problem(name=name, n_qubits=n, data_qubits=tuple(range(n)), ancillas=(), prep=prep, gates=ours,
                    decisions=(), target_state=embed_target(p, n - len(p.data_qubits)))
    P.validate(out)
    return out


def score(name: str) -> dict:
    raw = json.loads((ROOT / "reqomp_adapter" / "results" / "raw" / ("%s.json" % name)).read_text())
    p = P.from_json(ROOT / "results" / "problems" / ("%s.json" % name))
    make_noise, _, label = get_backend("a")
    out = {"problem": name, "source": "Reqomp (eth-sri/Reqomp) via reqomp_adapter/run_reqomp.py",
           "versions": raw["versions"], "backend": label, "noise": noise_dict(make_noise(1.0)),
           "rccx_scored_as": "ccx", "runs": [], "failed": []}
    for run in raw["runs"]:
        if run["status"] != "ok":
            out["failed"].append({k: run[k] for k in ("budget", "error")})
            continue
        q = as_problem(p, "%s_reqomp_b%d" % (name, run["budget"]), run["gates"], run["qubits"])
        counts = {}
        for g, _ in run["gates"]:
            counts[g] = counts.get(g, 0) + 1
        rec = {"budget": run["budget"], "qubits": run["qubits"], "peak_ancillas": run["qubits"] - len(p.data_qubits),
               "depth": len(P.layers(q.gates)), "two_qubit_equiv": sum(E.TWO_Q_EQUIV[g] for g, _ in q.gates),
               "two_qubit_equiv_native": sum(NATIVE_2Q.get(g, E.TWO_Q_EQUIV.get(g, 0)) for g, _ in run["gates"]),
               "gate_counts": counts, "n_gates": len(run["gates"]), "reqomp_seconds": run["seconds"],
               "noiseless_fidelity": float(sim.discrete_fidelity(q, (), make_noise(0.0)))}
        for s in NOISE_SCALES:
            rec["fidelity_%s" % s] = float(sim.discrete_fidelity(q, (), make_noise(s)))
        out["runs"].append(rec)
        print("%s budget %d: %d qubits, depth %d, 2q %d, F(s=1) %.4f, F(s=0) %.6f" % (
            name, rec["budget"], rec["qubits"], rec["depth"], rec["two_qubit_equiv"], rec["fidelity_1.0"],
            rec["noiseless_fidelity"]), flush=True)
    return out


def main():
    names = sys.argv[1:] or DEFAULT
    for name in names:
        if not (ROOT / "reqomp_adapter" / "results" / "raw" / ("%s.json" % name)).exists():
            continue
        rec = score(name)
        (ROOT / "reqomp_adapter" / "results" / ("%s.json" % name)).write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
