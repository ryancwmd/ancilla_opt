"""Workstream C: the value-index analysis (reqomp_adapter/analyze.py)."""
import ast
import pathlib

import pytest

import circuits
import problem as P
from reqomp_adapter import analyze as A

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_analyze_is_stdlib_only():
    tree = ast.parse((ROOT / "reqomp_adapter" / "analyze.py").read_text())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module.split(".")[0])
    assert mods <= {"__future__", "typing", "problem"}, mods


@pytest.mark.parametrize("build,names", [(circuits.toy, {4: "a", 5: "b"}),
                                         (circuits.bench2, {4: "a", 5: "b", 6: "c"})])
def test_reproduces_hand_written_problems(build, names):
    p = build()
    q = A.analyze(p.name, p.n_qubits, p.gates, p.prep, names, p.target_state)
    assert q.decisions == p.decisions
    assert q.ancillas == p.ancillas and q.data_qubits == p.data_qubits
    assert q == p


def test_recompute_reproduces_the_value_and_inverse_restores_it():
    gates = [("ccx", (0, 1, 2)), ("cx", (2, 3)), ("ccx", (0, 1, 2)), ("ccx", (0, 1, 2))]
    tr = A.value_trace(gates, 4)
    assert tr[0]["after"] == tr[3]["after"] != 2
    assert tr[2]["after"] == 2
    assert tr[1]["controls"] == ((2, tr[0]["after"]),)


def test_rule4_blocks_a_gap_whose_control_is_overwritten():
    gates = [("ccx", (0, 1, 4)), ("ccx", (4, 2, 5)), ("cx", (2, 1)), ("ccx", (4, 3, 5)), ("cx", (2, 1)),
             ("ccx", (0, 1, 4))]
    p = A.analyze("blocked", 6, gates, (("h", (0,)), ("h", (1,)), ("h", (2,))))
    assert p.decisions == ()
    assert p.ancillas == (P.Ancilla(4, 0, 5),)
    q = A.analyze("open", 6, [g for g in gates if g != ("cx", (2, 1))], (("h", (0,)), ("h", (1,))))
    assert [(d.free_after, d.recompute_before) for d in q.decisions] == [(1, 2)]


def test_ancilla_controlled_compute_is_dropped_when_its_control_can_be_freed():
    gates = [
        ("ccx", (0, 1, 4)),    # a = c0 c1
        ("ccx", (4, 2, 6)),    # use a
        ("ccx", (4, 2, 5)),    # b = a c2 (a controls b's compute)
        ("cx", (5, 7)),        # use b
        ("ccx", (3, 2, 8)),    # data work in the gaps
        ("cx", (5, 7)),        # use b again
        ("ccx", (4, 3, 6)),    # use a again
        ("ccx", (4, 2, 5)),    # uncompute b
        ("ccx", (0, 1, 4)),    # uncompute a
    ]
    p = A.analyze("ladder", 9, gates, tuple(("h", (q,)) for q in range(4)))
    ids = [(d.ancilla, d.free_after, d.recompute_before) for d in p.decisions]
    assert (5, 3, 5) not in ids


@pytest.mark.parametrize("name", circuits.NEW_BENCHMARKS)
def test_family_benchmarks_come_from_the_analysis(name):
    p = circuits.BENCHMARKS[name]()
    q = A.analyze(p.name, p.n_qubits, p.gates, p.prep)
    assert [(d.ancilla, d.free_after, d.recompute_before) for d in q.decisions] == \
        [(d.ancilla, d.free_after, d.recompute_before) for d in p.decisions]


RAW = ROOT / "reqomp_adapter" / "results" / "raw"


@pytest.mark.skipif(not (RAW / "toy.json").exists(), reason="run reqomp_adapter/run_reqomp.py first")
@pytest.mark.parametrize("name", ["toy", "bench2"])
def test_reqomp_circuits_reach_our_target(name):
    from reqomp_adapter import score as S
    rec = S.score(name)
    assert rec["runs"] and not rec["failed"]
    for run in rec["runs"]:
        assert abs(run["noiseless_fidelity"] - 1) < 1e-9
        assert run["qubits"] <= circuits.BENCHMARKS[name]().n_qubits
        assert 0 < run["fidelity_2.0"] < run["fidelity_1.0"] < run["fidelity_0.5"] < 1
