"""Run Reqomp on our benchmarks at every ancilla-qubit budget (C1, C2).

    reqomp_adapter/.venv/Scripts/python reqomp_adapter/run_reqomp.py [names...]

Runs in Reqomp's own environment (README.md). For each Problem in
results/problems/<name>.json, builds a Reqomp AncillaCircuit from the
hold-everything gates with every ancilla's final uncompute removed, so Reqomp
synthesizes all uncomputation itself, then calls uncompute(B) for each budget B
from 1 to the number of ancillas. Each output circuit is converted to our Gate
format: data qubits keep their order at indices 0..D-1, Reqomp's ancilla qubits
follow. Reqomp's Margolus rccx becomes ("rccx", (c0, c1, t)). Writes
reqomp_adapter/results/raw/<name>.json; reqomp_adapter/score.py adds metrics.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import problem as P
from qiskit.circuit import AncillaRegister, QuantumRegister
from reqomp.ancilla_circuit import AncillaCircuit

GATE_NAMES = {"x": "x", "cx": "cx", "ccx": "ccx", "rccx": "rccx", "h": "h"}
DEFAULT = ("toy", "bench2", "chain6", "chain10", "overlap8", "overlap9")


def reqomp_input(p: P.Problem):
    """Hold-everything gates minus each ancilla's final uncompute block."""
    drop = set()
    for anc in p.ancillas:
        k = len(P.compute_gates(p, anc))
        drop.update(range(anc.release_step - k + 1, anc.release_step + 1))
    return [g for t, g in enumerate(p.gates) if t not in drop]


def build_circuit(p: P.Problem):
    regs = {}
    for q in p.data_qubits:
        regs[q] = QuantumRegister(1, "q%d" % q)
    for anc in p.ancillas:
        regs[anc.qubit] = AncillaRegister(1, "a%d" % anc.qubit)
    circ = AncillaCircuit(*[regs[q] for q in range(p.n_qubits)])
    for name, qs in reqomp_input(p):
        getattr(circ, name)(*[regs[q][0] for q in qs])
    return circ


def convert(qc, p: P.Problem):
    data = {"q%d" % q: i for i, q in enumerate(p.data_qubits)}
    index = {}
    extra = len(p.data_qubits)
    for reg in qc.qregs:
        for qb in reg:
            if reg.size == 1 and reg.name in data:
                index[qb] = data[reg.name]
            elif qb not in index:
                index[qb] = extra
                extra += 1
    gates = []
    for inst in qc.data:
        op, qargs = inst[0], inst[1]
        if op.name in ("barrier", "id"):
            continue
        if op.name not in GATE_NAMES:
            raise ValueError("unexpected gate %s in Reqomp output" % op.name)
        gates.append([GATE_NAMES[op.name], [index[q] for q in qargs]])
    return gates, extra


def run(name: str) -> dict:
    p = P.from_json(ROOT / "results" / "problems" / ("%s.json" % name))
    out = {"problem": name, "data_qubits": list(p.data_qubits), "n_ancilla_variables": len(p.ancillas),
           "input_gates": [[g[0], list(g[1])] for g in reqomp_input(p)], "runs": []}
    for budget in range(1, len(p.ancillas) + 1):
        t0 = time.time()
        try:
            qc = build_circuit(p).uncompute(budget)
            gates, n = convert(qc, p)
            out["runs"].append({"budget": budget, "status": "ok", "qubits": n, "gates": gates,
                                "seconds": time.time() - t0})
        except Exception as exc:
            out["runs"].append({"budget": budget, "status": "failed", "error": "%s: %s" % (type(exc).__name__, exc),
                                "trace": traceback.format_exc(limit=3), "seconds": time.time() - t0})
        r = out["runs"][-1]
        print("%s budget %d: %s %s" % (name, budget, r["status"], r.get("qubits", r.get("error", ""))), flush=True)
    return out


def main():
    import qiskit
    import reqomp
    names = sys.argv[1:] or DEFAULT
    raw = ROOT / "reqomp_adapter" / "results" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    versions = {"qiskit": {k: v for k, v in dict(qiskit.__qiskit_version__).items() if v}, "python": sys.version.split()[0],
                "reqomp_path": str(pathlib.Path(reqomp.__file__).parent.relative_to(ROOT))}
    for name in names:
        rec = run(name)
        rec["versions"] = versions
        (raw / ("%s.json" % name)).write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
