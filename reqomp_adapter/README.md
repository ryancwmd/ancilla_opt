# reqomp_adapter

Runs [Reqomp](https://github.com/eth-sri/Reqomp) on our benchmarks and scores its circuits with our metrics, plus
`analyze.py`, a simplified stand-in that derives a Problem's Decisions from a gate list (it is not Reqomp).

## Setup (pinned)

Reqomp commit `fd2256e2643d6e0d3b3f07db225c979faebb6c69` (2022-12-22), cloned into `reqomp_adapter/vendor/Reqomp`
(git-ignored), in its own Python 3.10.22 environment at `reqomp_adapter/.venv` (git-ignored):

```bash
git clone https://github.com/eth-sri/Reqomp reqomp_adapter/vendor/Reqomp
git -C reqomp_adapter/vendor/Reqomp checkout fd2256e2643d6e0d3b3f07db225c979faebb6c69
uv venv --python 3.10 reqomp_adapter/.venv
PYTHONUTF8=1 uv pip install --python reqomp_adapter/.venv/Scripts/python.exe -e reqomp_adapter/vendor/Reqomp windows-curses "setuptools<70"
```

Resolved: qiskit 0.39.0 (terra 0.22.0, aer 0.11.0, ibmq-provider 0.19.2), numpy 1.23.1, matplotlib 3.6.2,
setuptools 69.5.1, windows-curses 2.4.2. `PYTHONUTF8=1` lets Reqomp's setup.py read its UTF-8 README on Windows;
`setuptools<70` provides the `pkg_resources` that qiskit 0.39 imports; `windows-curses` provides the `curses`
module Reqomp imports.

## Run

```bash
reqomp_adapter/.venv/Scripts/python.exe reqomp_adapter/run_reqomp.py      # writes results/raw/<p>.json
uv run python reqomp_adapter/score.py                                     # writes results/<p>.json
uv run python experiments/integration.py --problem toy                    # adds Reqomp rows to the table
```

`run_reqomp.py` gives Reqomp the hold-everything gates with each ancilla's final uncompute removed and calls
`AncillaCircuit.uncompute(B)` for every budget B from 1 to the number of ancillas. `score.py` maps data qubits to
0..D-1 and Reqomp's ancilla qubits after them, scores rccx as ccx (6 two-qubit-equivalent; `two_qubit_equiv_native`
counts it as 3), and checks that every circuit reaches our target noiselessly (`noiseless_fidelity`).
