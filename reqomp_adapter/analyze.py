"""Value-index analysis: turn a hold-everything gate list into a Problem.

A simplified stand-in for Reqomp's circuit-graph analysis (the C3 fallback in
instructions.md), not Reqomp itself. Standard library only, like problem.py.

Every qubit carries a value index. A gate on target t with controls C maps
(value of t, gate name, values of C) to a new value of t, memoised, so repeating
a gate with the same control values reproduces the same value. A gate that
repeats the gate which produced t's current value, with the same control
values, is its inverse and returns t to its previous value.

Ancillas are qubits that prep leaves alone, that some gate targets, and whose
value returns to its initial index exactly once, at the last gate touching it.
Every other qubit is data. Each ancilla value used as a control at two
consecutive uses, with nothing touching the ancilla in between, gives one
Decision for that gap when the gap is recomputable: no gate from the ancilla's
compute through the recompute point targets a control of its compute gates
(so those controls keep their value indices), and no control that is itself an
ancilla could be freed around the uncompute or recompute point.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from problem import (Ancilla, Decision, Gate, Problem, compute_gates, controls, inverse_block,
                     target, validate)


def value_trace(gates: Sequence[Gate], n_qubits: int) -> List[dict]:
    """Per gate: {"controls": ((qubit, value), ...), "target": t, "before": v,
    "after": v'}. Initial values are 0..n_qubits-1 (one per qubit)."""
    cur = list(range(n_qubits))
    stack: Dict[int, List[Tuple[int, tuple]]] = {q: [] for q in range(n_qubits)}
    memo: Dict[tuple, int] = {}
    fresh = n_qubits
    out = []
    for name, qs in gates:
        t = qs[-1]
        cv = tuple((c, cur[c]) for c in qs[:-1])
        sig = (name, cv)
        before = cur[t]
        if stack[t] and stack[t][-1][1] == sig:
            stack[t].pop()
            cur[t] = stack[t][-1][0] if stack[t] else t
        else:
            key = (before, sig)
            if key not in memo:
                memo[key] = fresh
                fresh += 1
            cur[t] = memo[key]
            stack[t].append((cur[t], sig))
        out.append({"controls": cv, "target": t, "before": before, "after": cur[t]})
    return out


def find_ancillas(gates: Sequence[Gate], n_qubits: int, prep: Sequence[Gate] = ()) -> Tuple[Ancilla, ...]:
    trace = value_trace(gates, n_qubits)
    in_prep = {q for _, qs in prep for q in qs}
    out = []
    for q in range(n_qubits):
        if q in in_prep:
            continue
        touching = [i for i, (_, qs) in enumerate(gates) if q in qs]
        targeting = [i for i in touching if trace[i]["target"] == q]
        if not targeting or targeting[0] != touching[0] or targeting[-1] != touching[-1]:
            continue
        returns = [i for i in targeting if trace[i]["after"] == q]
        if returns == [touching[-1]]:
            out.append(Ancilla(q, touching[0], touching[-1]))
    return tuple(out)


def _gap_id(name: str, k: int, total: int) -> str:
    return "%s_gap" % name if total == 1 else "%s_gap%d" % (name, k + 1)


def analyze(name: str, n_qubits: int, gates: Sequence[Gate], prep: Sequence[Gate] = (),
            names: Optional[Dict[int, str]] = None, target_state=()) -> Problem:
    """Problem for the hold-everything schedule `gates`: ancillas, data qubits
    and one Decision per recomputable gap between consecutive uses of an
    ancilla value. Decision ids are <name>_gap (one gap) or <name>_gap<k>, with
    <name> from `names` or q<qubit>. target_state is passed through (empty
    by default; circuits.fill_target computes it)."""
    gates = tuple((str(g), tuple(int(q) for q in qs)) for g, qs in gates)
    prep = tuple((str(g), tuple(int(q) for q in qs)) for g, qs in prep)
    names = names or {}
    ancillas = find_ancillas(gates, n_qubits, prep)
    anc_q = {a.qubit for a in ancillas}
    trace = value_trace(gates, n_qubits)
    shell = Problem(name, n_qubits, (), ancillas, prep, gates, (), ())

    chosen: Dict[int, List[Tuple[int, int]]] = {}
    for a in sorted(ancillas, key=lambda a: (a.alloc_step, a.qubit)):
        q = a.qubit
        comp = compute_gates(shell, a)
        ctrl = {c for g in comp for c in controls(g)}
        uses = [i for i in range(a.alloc_step, a.release_step + 1) if q in controls(gates[i])]
        gaps = []
        for u, v in zip(uses, uses[1:]):
            value_u = dict(trace[u]["controls"])[q]
            value_v = dict(trace[v]["controls"])[q]
            if value_u != value_v:
                continue
            if any(q in gates[i][1] for i in range(u + 1, v)):
                continue
            if any(target(gates[i]) in ctrl for i in range(a.alloc_step + 1, v)):
                continue
            blocked = any(lo <= point <= hi for c in ctrl & anc_q for lo, hi in chosen.get(c, [])
                          for point in (u, v))
            if blocked:
                continue
            gaps.append((u, v))
        chosen[q] = gaps

    decisions = []
    for a in ancillas:
        comp = compute_gates(shell, a)
        gaps = chosen[a.qubit]
        label = names.get(a.qubit, "q%d" % a.qubit)
        for k, (u, v) in enumerate(gaps):
            decisions.append(Decision(id=_gap_id(label, k, len(gaps)), ancilla=a.qubit, free_after=u,
                                      recompute_before=v, uncompute=inverse_block(comp), recompute=comp))
    decisions.sort(key=lambda d: (d.free_after, d.ancilla))
    p = Problem(name=name, n_qubits=n_qubits, data_qubits=tuple(q for q in range(n_qubits) if q not in anc_q),
                ancillas=ancillas, prep=prep, gates=gates, decisions=tuple(decisions),
                target_state=tuple(target_state))
    validate(p)
    return p
