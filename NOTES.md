# NOTES: cross-agent notes, decisions, deviations

Each entry is tagged with its workstream letter. Append; don't rewrite others' entries.

## [B] Environment and repo (2026-11-16)

- Repo root is this directory (`ancilla_opt/`); it plays the role of `qdiff_ancilla/` in instructions.md. The layout below it is flat, as specified.
- Python environment is managed with **uv**. Python is pinned to 3.11 (`.python-version`, `requires-python = ">=3.11,<3.12"`).
  - Setup: `uv sync` (installs main deps plus the `dev` group, which holds pennylane).
  - Run anything with `uv run ...`, e.g. `uv run pytest`.
  - Add a dependency with `uv add <pkg>` (or `uv add --dev <pkg>` for test-only), then refresh pins:
    `uv export --no-hashes --format requirements-txt --all-groups --no-emit-project > requirements.txt`.
  - `requirements.txt` holds exact pins (jax 0.10.2, jaxlib 0.10.2, optax 0.2.9, numpy 2.4.6, matplotlib 3.11.2, pytest 9.2.0, pennylane 0.45.1). `uv.lock` is the source of truth.
- pytest config lives in `pyproject.toml` (`pythonpath = ["."]`, `testpaths = ["tests"]`), so tests can `import problem`, `import sim`, etc.
- Git: `main` holds the shared contract. Branches: `agent-a`, `agent-b`, `agent-c`, each branched from `main`.
  If several agents share one machine, use a separate worktree per agent so checkouts don't collide, e.g.
  `git worktree add ../ancilla_opt-A -b agent-a main` and then `uv sync` inside it.
- C's Reqomp venv lives at `reqomp_adapter/.venv` and is git-ignored.

## [B] problem.py decisions not fixed by the spec

- **Extra helpers** beyond the required functions (all stdlib): `to_dict`/`from_dict`, `controls(g)`, `target(g)`,
  `inverse_gate`, `inverse_block`, `ancilla_by_qubit`, `compute_gates(problem, ancilla)`,
  `ancilla_intervals(problem, d)`, `assign_intervals(problem, d)`, constants `GATE_ARITY`, `SELF_INVERSE`, `INVERSE_NAME`.
- **"The ancilla's compute gates"** (rule 3) = the base gates that target the ancilla from `alloc_step` up to,
  but not including, the first base gate that uses it as a control. For the toy that is just base gate 0.
- **Extra structural checks in `validate`** (beyond rules 1–6): known gate names with correct arity, distinct
  in-range qubits, data and ancilla qubits disjoint, unique decision ids, the gate at `alloc_step` and at
  `release_step` targets the ancilla, no base gate touches an ancilla outside `[alloc_step, release_step]`,
  and prep never touches an ancilla.
- **Rule 5** ("non-overlapping gaps"): for two decisions on one ancilla, require
  `d1.recompute_before <= d2.free_after` or the reverse. A shared endpoint is allowed (benchmark 2 uses it:
  the middle use of `a` ends gap 1 and starts gap 2).
- **Insertion order in `build_schedule`** at a boundary between base gates t-1 and t: uncomputes with
  `free_after = t-1` come first, then recomputes with `recompute_before = t`. Several blocks at one point keep
  the order of `problem.decisions`.
- **Physical assignment** (`assign_intervals`): intervals sorted by (start, ancilla qubit). Each takes the
  lowest free qubit from the pool `sorted(ancilla qubits)`. A qubit whose previous interval ended at step e is
  free for an interval starting at s if e < s. Inserted gates map by an anchor step: base gate t uses step t,
  an uncompute uses `free_after`, a recompute uses `recompute_before`. Physical qubits keep the original
  numbering, so `n_qubits` is unchanged and unused ancilla qubits just sit in |0>.
- `physical_schedule` leaves every non-ancilla qubit alone. So a Problem with `ancillas=()` and `decisions=()`
  gives back its base gate list unchanged. B's `baselines.no_reuse` relies on this to run the
  no-reassignment circuit through A's `run_discrete(problem, d=(), noise)`. **A: please keep `run_discrete`
  working for a Problem with no ancillas and no decisions.**
- `target_state` tolerance in rule 6: |norm − 1| ≤ 1e-8.

## [B] Benchmark 2 (`circuits.bench2()`)

9 qubits: 0=c1 1=c2 2=c3 3=c4 4=a 5=b 6=c 7=t1 8=t2. Prep: h on 0–3.

| Step | Gate | Role |
| --- | --- | --- |
| 0 | ccx(0,1,4) | compute a = c1 AND c2 |
| 1 | ccx(4,2,7) | use 1 of a |
| 2 | ccx(2,3,5) | compute b = c3 AND c4 |
| 3 | cx(5,8) | use b |
| 4 | ccx(2,3,5) | uncompute b |
| 5 | ccx(4,3,8) | use 2 of a |
| 6 | ccx(1,2,6) | compute c = c2 AND c3 |
| 7 | cx(6,7) | use c |
| 8 | ccx(1,2,6) | uncompute c |
| 9 | ccx(4,3,7) | use 3 of a |
| 10 | ccx(0,1,4) | final uncompute of a |

Ancillas: a = (4, 0, 10), b = (5, 2, 4), c = (6, 6, 8). Decisions: `a_gap1` (free_after 1, recompute_before 5)
and `a_gap2` (free_after 5, recompute_before 9). Hand-computed table, physical schedules (also in
`tests/test_evaluate.py`):

| d | live counts, steps 0–10 | peak | physical qubits | depth | extra 2q-equiv | noiseless F |
| --- | --- | --- | --- | --- | --- | --- |
| 00 | 1 1 2 2 2 1 2 2 2 1 1 | 2 | 8 (b and c share qubit 5) | 9 | 0 | 1 |
| 10 | 1 1 1 1 1 1 2 2 2 1 1 | 2 | 8 | 11 | 12 | 1 |
| 01 | 1 1 2 2 2 1 1 1 1 1 1 | 2 | 8 | 13 | 12 | 1 |
| 11 | all 1 | 1 | 7 | 15 | 24 | 1 |

No-reuse baseline: 9 physical qubits, depth 9. Design points: freeing only one gap never lowers the peak, so
the decisions are not separable (the only brute-force flip goes from 00 straight to 11). Gap 2 costs more
depth than gap 1 (4 layers against 2) because c's compute shares control c2 with a's compute and serialises.
Without reassignment the logical depths are 9, 9, 13, 13: gap 1's uncompute runs beside b's compute. And b
and c never overlap, so reassignment merges them even when everything is held. That is the case in the loss
section where the Δᵢ baseline must be the physical hold schedule.

## [B] Report (2026-11-16)

**Milestones:** B1, B2 and B3 are done. The integration script (I) is written and smoke-tested, but it waits
on A's `train.py`, `sim.py` and `noise.py`. pytest on `agent-b`: `52 passed`.

**Files:** `problem.py` (on main), `circuits.py`, `evaluate.py`, `baselines.py`, `experiments/common.py`,
`experiments/benchmarks.py`, `experiments/toy.py`, `tests/test_circuits.py`, `tests/test_evaluate.py`,
`results/benchmarks.{json,md}`, `results/toy_table.{json,md}`, `results/toy.json`,
`results/problems/{toy,bench2}.json` (fill_costs applied, for A and C).

**Checks against the doc:** every value in the toy's hand-computed table matches. The numpy noisy reference
reproduces the doc's reference numbers to 3 decimals: F_hold 0.7337, 0.5430, 0.3060 and F_free 0.6846,
0.4745, 0.2381 at s = 0.5, 1, 2. Exact brute-force flips are 0.0200 noiseless, then 0.0691, 0.0884, 0.0879.
No hand-computed value in the doc looked wrong. One editorial issue: the toy's "Reference numbers" paragraph
appears twice in instructions.md.

**Findings so far (reference backend):** the toy flip falls slightly from s = 1 to s = 2 (0.0884 to 0.0879),
because both fidelities drop by about the same amount. Bench2's flip (00 to 11) is 0.060 noiseless, then
0.185, 0.2015 and 0.155 at s = 0.5, 1, 2. That is non-monotone in noise and lies inside the planned sweep range.

**Deviations and additions:**
- `evaluate.fidelity`/`evaluate` raise `ValueError` if given *noisy* parameters without a simulator, instead
  of silently returning a noiseless number. `None` or all-zero noise such as `NoiseParams.none()` is fine.
- `circuits.reference_run_discrete(problem, d, noise)` is a numpy density-matrix stand-in with the same
  signature as A's `run_discrete`. `circuits.RefNoise` mirrors `NoiseParams`' fields, defaults, `none()` and
  `scaled()`. Both are for cross-checks and for running before A lands; reported numbers should use A's.
  The reference applies depolarizing noise as a product of one-qubit twirls and idle noise as a closed-form
  block update. Tests check both against the Kraus and Pauli-sum forms.
- `baselines.brute_force(problem, noise, lam_a, lam_d=0.01, simulator=None, table=None)`: the optional
  `table` reuses one `schedule_table` across many λa. Exact ties go to the earlier schedule in binary
  counting order, so holding wins a tie. Added `flip_thresholds(table, lam_d)`: J is linear in λa, so the
  exact flip points come from the lower envelope.
- `two_qubit_equiv` counts the logical schedule's gates. That is the same multiset as the physical schedule.
- `baselines.no_reuse` runs `simulator(replace(problem, ancillas=(), decisions=()), (), noise)`. See the
  problem.py note: **A's run_discrete must accept a Problem with no ancillas or decisions.**
- `experiments/toy.py`, flags `--no-train`, `--quick`, `--backend`, `--steps`:
  - A trained-and-rounded schedule that disagrees with brute force counts as "near threshold" if λa is within
    ±15% of a brute-force flip (`BAND_REL`). Anything outside the band is printed as a WARNING.
  - Expected from A: `train.train(problem, noise, lam_a, lam_d=..., steps=..., seed=...)` returns an object
    with `.r` (shape (N,)) and `.history`. `.history` is a list of per-step dicts with key `"r"`, or a dict of
    lists with key `"r"`.
  - `train.sweep_lambda` is used if its λ argument is named one of `lam_as`, `lam_a`, `lams`, `lambdas`,
    `lam_values`. It should return final r with shape (n_lambda, N), or a dict or object with `r`. Otherwise
    the script loops over `train.train`.

**Blocking other workstreams:** nothing. A can use `circuits.toy()`/`bench2()` and `circuits.reference_state`
or `reference_run_discrete` for cross-checks.

**Waiting on:**
- A: `train.py`, `sim.py` and `noise.py` merged, for `experiments/toy.py` and the figures.
- C: `reqomp_adapter/results/toy.json`. `toy.py` reads a list under `"runs"` (or `"budgets"`). Each entry
  should have `budget`, `qubits`, `depth`, `two_qubit_equiv`, and optionally `peak_ancillas` and
  `fidelity_<s>`. Other key names are tried defensively.

**Open questions for the humans:** whether ±15% is the right "narrow band" for trained vs brute-force
disagreement. The SmoothMax offset at β = 20 shifts the toy's effective peak gap from 1 to about 0.96.

## [A] Simulator, noise, loss, training (2026-11-16)

**Milestones:** A1, A2, A3 done. `uv run pytest` → `62 passed, 1 skipped` (skip = cross-check against B's
`circuits.toy()`, which runs automatically once `circuits.py` is merged).

**Files:** `sim.py`, `noise.py`, `loss.py`, `train.py`, `tests/test_sim.py`, `tests/test_noise.py`,
`tests/test_loss.py`, plus `tests/toy_fixture.py` (see deviations).

**Checks against the spec:** toy noiseless F = 1.0 for d = 0 and 1. Noisy toy F_hold/F_free =
0.7337/0.6846, 0.5430/0.4745, 0.3060/0.2381 at s = 0.5, 1, 2 (matches the reference numbers). γ = 0.01489,
λ = 0.02469, Tφ = 240 µs, p3 = 0.0585. Sweep flips (grid points): noiseless between λa 0.0197 and 0.0234;
s = 0.5 between 0.065 and 0.077; s = 1 and 2 between 0.077 and 0.091, consistent with brute-force 0.02, 0.069, 0.088, 0.088.

**API for B (integration):**
- `sim.run_discrete(problem, d, noise=None) -> rho` (jitted; problem/d/noise are static, hashable).
  Works for `ancillas=(), decisions=(), d=()` (tested).
- `sim.fidelity(rho, psi)`, `sim.target_vector(problem)` (uses `target_state`, or computes it if empty).
- `sim.simulate_mixture(problem, r, noise)` / `simulate_mixture_exact` (v1). `sim.schedule_fidelities(problem, noise)`
  gives F_d for all d in `itertools.product((0,1), repeat=N)` order.
- `noise.NoiseParams` (`.none()`, `.scaled(s)`, `.gamma`, `.lam`, `.to_dict()`), `noise.from_fake_backend(name)` (optional, untested; qiskit not installed).
- `train.train(problem, noise, lam_a, lam_d=0.01, steps=300, lr=0.1, beta=(2, 20), seed=0, budget=None, out=None)`
  → `TrainResult(z, r, history, config)`. `history` keys: loss, F, smoothmax, peak_term, depth_term, r (steps×N), beta, grad_norm.
  `out=None` saves to `results/train_<name>_la<λ>_<noise>.json`, `out=False` skips saving.
- `train.sweep_lambda(problem, base_noise=NoiseParams(), scales=(0, .5, 1, 2), lam_as=geomspace(.01, .3, 21), ..., keep_history=False, out=None)`
  → `{"lam_a", "scales", "runs": {"0.0": {"r": [[r_i] per λ], "z", "final_F", "final_loss", "noise"}, ...}}`,
  saved to `results/sweep_<name>.json`. Whole toy sweep (4 scales × 21 λ) takes ~10 s.
- For figure 1 (r over training): call `train(...)` per λa and plot `history["r"]`.

**Decisions / deviations:**
- **v2 (`simulate_mixture` gap-local) not built** (stretch goal). `simulate_mixture` dispatches to v1.
- **ρ_d caching:** the per-schedule density matrices don't depend on r, so `sim.schedule_rhos(problem, noise)`
  computes them once (lru_cache), and the loss forms Σ_d w(d) ρ_d inside the differentiated function. Same math as v1,
  but training never re-simulates the circuit. Gradients flow only through w(d), which is exact.
- **Idle noise** = amplitude damping then phase damping, merged into one 3-operator Kraus set (the 4th product is 0).
  Applied to every qubit untouched in a layer, data and ancilla alike, including unused ancilla qubits (they sit in |0⟩, unaffected).
- **Depolarizing** applied in the trace form (1−p)ρ + p·Tr_qs ρ ⊗ I/2ᵏ, built as a composition of 1-qubit replacement maps;
  tested equal to the 4ᵏ-term Kraus form for k = 1, 2, 3.
- Zero-strength channels are skipped (so `NoiseParams.none()` leaves ρ bit-for-bit unchanged).
- `scaled(s)` caps p at 1; with `p3=None`, p3 stays derived from the scaled p2 (1 − (1 − s·p2)⁶ rather than s·p3).
  Pass an explicit `p3` to scale it linearly instead.
- `train`'s `seed` is recorded but unused: z starts at 0 as specified and nothing else is random.
- **`tests/toy_fixture.py`** (new file under tests/, not in A's list): `toy_problem()` returns B's `circuits.toy()` when importable,
  else builds the toy from the spec. Also `two_gap_problem()`, A's own 9-qubit 2-decision Problem for testing N = 2 code paths
  (not benchmark 2). B may delete it once `circuits.py` lands, if tests are switched to import `circuits` directly.

**Blocking others:** nothing. **Open questions:** none beyond the doc's.

## [I] Integration on main (2026-11-16)

- Merged `agent-b` (fast-forward) and `agent-a` into `main`. Only conflict: NOTES.md, where both sections were kept.
- **Fix in `experiments/toy.py`:** its signature-sniffing call to `train.sweep_lambda` passed already-scaled
  noise as `base_noise` while A's default `scales` rescaled it, and it read a top-level `"r"` that A's result
  doesn't have (A nests r under `runs[<s>]`). Now it calls `sweep_lambda(p, scales=NOISE_SCALES, lam_as=..., out=False)`
  once and reads `runs[str(s)]["r"]`. That is the same noise as `get_backend("a")`. `train(...)` is called
  with `out=False` so per-run JSON files don't pile up in `results/`; everything is in `results/toy.json`.
  Training with `--backend reference` is now an error, since the trainer always uses A's simulator.
- **Removed `tests/toy_fixture.py`** (A's suggestion): A's tests use `circuits.toy()` and `circuits.bench2()`.
  bench2 replaces A's stand-in `two_gap_problem()`; its lifetimes are identical (a 0–10, b 2–4, c 6–8), so the
  live-count expectations didn't change. A's spec-built-toy target check became
  `test_target_matches_independent_statevector` (A's `sim.statevector` vs B's target, toy and bench2). The
  redundant `test_toy_matches_b_reference_state` was dropped. `train.py`'s `__main__` imports `circuits` directly.
- **toy.py results (300 steps, A's simulator):** brute-force flips 0.0200, 0.0691, 0.0884, 0.0879 at
  s = 0, 0.5, 1, 2. Trained-and-rounded r matches brute force at all 84 sweep points, with 0 mismatches. The run
  takes ~15 s. Training curve at s = 1, λa = 0.1: r first drops to ~0.17, then rises to 0.88. Early on, β = 2
  makes SmoothMax barely separate a peak of 2 from a peak of 1, so infidelity dominates until β grows.

## [I] Benchmark 2 through the trainer (2026-11-17)

- `experiments/toy.py` is now `experiments/integration.py --problem <toy|bench2>` (default toy, same output
  file names as before). Figures have one panel or row per decision; the table lists every schedule that frees
  at least one gap; Reqomp rows are read from `reqomp_adapter/results/<p>.json`.
- `experiments/benchmarks.py --backend a` rerun on A's simulator: every value matches the numpy reference to
  4 decimals (toy and bench2), so `results/benchmarks.{json,md}` now cite A's backend.
- **bench2 results (300 steps, A's simulator):** brute-force flips 0.0600, 0.1850, 0.2015, 0.1551 at
  s = 0, 0.5, 1, 2, each from 00 straight to 11. Trained-and-rounded r matches brute force at all 84 sweep
  points with 0 mismatches. Both decisions flip together at every noise scale; a_gap2 (extra depth 4) ends
  slightly lower than a_gap1 (extra depth 2) just above each flip. Runs in ~50 s.
- **`experiments/landscape.py`** (two-decision Problems): evaluates `loss.loss_terms` at the final β = 20 on a
  121 x 121 grid over (r1, r2), trains each λa with `train.train`, and draws `figures/<p>_landscape.png` from
  `results/<p>_landscape.json` (`--replot` redraws without recomputing). bench2 at s = 1, λa = 0.1, 0.22,
  0.3: trained-and-rounded 00, 11, 11, equal to brute force. The 01 and 10 corners are the high-loss corners in
  every panel, and above the flip a diagonal valley runs toward 11. At λa = 0.22 and 0.3 the path first heads
  toward 00 while β is small, then turns up the valley to 11. Shared figure palette and helpers moved to
  `experiments/common.py`.
- **`experiments/circuit_figure.py`** draws `figures/circuits.png` (both benchmarks) from each Problem's gates,
  ancillas and decisions: lifetimes shaded, decision gaps hatched, live counts for hold-all and free-all.
- **Progress report:** `website/build.py` fills `website/progress_source.html` from `results/*.json` (tables,
  flip-point check, match counts) and inlines the figures, writing the standalone `website/progress.html`.
  Rebuild after rerunning experiments: `uv run python website/build.py`.
- **Final-experiments report:** `website/build_final.py` fills `website/final_experiments_source.html` from
  `results/*.md`, `results/*.json` and `reqomp_adapter/results/*.json` and writes the standalone
  `website/final_experiments.html`. Rebuild after rerunning experiments: `uv run python website/build_final.py`.

## [F] Final-report experiments (2026-12-11)

**Built.**
- **v2 gap-local `sim.simulate_mixture`** (`sim.plan`, `sim.GapLocal`; v1 stays as `simulate_mixture_exact` /
  `sim.Exact`). Every gate gets a key (t, kind) with kind 0 = recompute before base gate t, 1 = base gate t,
  2 = uncompute after it. Each decision's region runs from (free_after, 2) to (recompute_before, 0).
  Overlapping regions merge into groups, and each group is enumerated jointly (2^g branches) and mixed at its end.
  - **Layout fallback:** if a branch moves gates outside the region onto other physical qubits (greedy
    reassignment, e.g. A and B swapping in an X block), the region grows over every differing key. That is the v1
    fallback, applied locally.
  - **Exact ASAP composition** (default, `barrier=False`): layering composes across a boundary when every
    first-layer gate of the next item shares a qubit with the previous item's last layer, in every branch pair. On
    failure, the region absorbs the neighbouring gate or merges with the next region, so v2 equals unbarriered v1
    to 1e-15. `barrier=True` keeps minimal regions and equals v1 with layering barriers at the same boundaries.
  - **Gradient:** an adjoint (Heisenberg-picture) pass. F is linear in each group's branch weights, so
    dF/dr = Σ_k ∂w_k/∂r · Re⟨S_kᵀ(O_out), ρ_in⟩, with exact transposes of every channel. Each segment is jitted on
    its own, so compile time grows linearly with circuit length.
  - **Active space:** simulation runs only on data qubits plus `pool[:peak(hold-all)]`; unused ancilla qubits stay
    in |0⟩. Training (`train.train_batch`) runs Adam in a Python loop over batched runs.
  - **Engine choice:** `train`, `train_batch` and `sweep_lambda` default to `method="auto"`, and
    `train.resolve_method` picks the cheaper engine by `train.method_costs`, in discrete-run equivalents:
    - v1 = 2^N (unavailable for N > 12);
    - v2 = 0.4 × steps × runs × branches per evaluation (`sim.plan`), where 0.4 is the measured cost of one branch
      step relative to one discrete run (0.27-0.41 on the chain family in `results/scaling.json`).
    - Result: toy, bench2 and the integration sweeps (21 runs per batch) use v1; a single run on chain12 or
      larger uses v2.
    - `method="v1"` / `"v2"` override it, and `scaling.py`, `robustness.py` and `sensitivity.py` set the engine
      explicitly. The chosen engine is recorded in `TrainResult.config["method"]`, in each sweep scale's
      `"method"`, and in `results/<p>.json` as `"engine"`.
  - **Measured:** the gradient matches finite differences to 1e-6 and `jax.grad` to 1e-10.
  - **Rerun `integration.py`:** toy and bench2 each have 0 mismatches at 84/84 sweep points, both with v2 forced
    and with `auto` (which picks v1). Flips are unchanged: toy 0.0200/0.0691/0.0884/0.0879, bench2
    0.0600/0.1850/0.2015/0.1551.
  - Integration wall time with `auto` is 3.1 s for toy and 4.9 s for bench2, against 9.8 and 16.9 min with v2
    forced. The sweep alone takes 0.3 and 0.4 s, because v1 reuses the schedule fidelities cached by the
    brute-force tables.
- **`reqomp_adapter/analyze.py`**: a stdlib value-index analysis that turns a Gate list into a Problem.
  **It is a simplified stand-in, not Reqomp:**
  - It tracks a value per qubit, takes each ancilla's compute gates and their exact inverse, and offers a gap
    between consecutive uses when nothing touches the ancilla in between.
  - Rule 4: a compute-gate control is not targeted before the recompute.
  - A compute control that is itself an ancilla must stay live across the gap.
  - It reproduces `circuits.toy()` and `circuits.bench2()` exactly, Decisions included.
- **Parametric benchmarks** (`circuits.chain(pattern)`, `circuits.overlap(blocks)`; `analyze` derives the
  Decisions; `fill_costs` applied; targets computed; saved to `results/problems/<name>.json` by
  `experiments/benchmarks.py`). Each is on ≤ 12 qubits.
  - **chain6** (9 qubits, N = 6) and **chain10** (11 qubits, N = 10) are mostly non-overlapping, with v2 groups
    of at most 2. Scratch gaps lower the peak from 2 to 1; data-only gaps add depth only.
  - **overlap8** (blocks YZY, 10 qubits, N = 8) has groups of 3 and 5.
  - **overlap9** (ZYX, 10 qubits, N = 9) has groups of 5 and 4; its X block swaps A and B under greedy
    reassignment, so the group is layout-extended.
  - In both overlap benchmarks the peak goes from 3 to 2.
- **Experiment scripts:** `experiments/scaling.py`, `robustness.py` and `sensitivity.py`. Each has `--quick`
  (about 15 s, run end to end in `tests/test_experiments.py`) and `--out`.
- **Reqomp (C1, C2):** commit fd2256e, Python 3.10.22, qiskit 0.39.0; setup is in `reqomp_adapter/README.md`.
  - `run_reqomp.py` (Reqomp venv) removes each ancilla's final uncompute, calls `uncompute(B)` for every budget
    and converts the result to our Gate format.
  - `score.py` (main env) scores rccx as ccx and simulates with our noise. Every Reqomp circuit reaches our target
    noiselessly (F = 1).

**Headline numbers.**
- **Robustness** (21 λa × 4 noise scales × 9 starts per benchmark; then a 3 × 3 × 3 grid over the β schedule, lr
  and steps):

  | benchmark | optimal, all starts | optimal from z0 = 0 |
  | --- | --- | --- |
  | toy | 1.000 | 1.000 |
  | bench2 | 0.997 | 1.000 |
  | chain6 | 0.988 | 0.988 |
  | chain10 | 0.989 | 0.976 |
  | overlap8 | 0.938 | 0.881 |
  | overlap9 | 0.927 | 0.869 |

  - Excess J when not optimal: mean 0.002-0.049, max 0.123.
  - The v2 spot check matches v1's r to 1e-15 on every benchmark.
  - 49 non-optimal runs fall outside the ±15% band, all on overlap8/9.
    - **48 are noiseless (s = 0).** 42 of them start from z0 = 0, all +2 or all -2; 6 start from a seeded or the
      alternating start. Two decisions that lower the peak by the same amount (alternative gaps) stay tied at
      r ≈ 0.48 and both round to 0, while brute force frees exactly one. Noise makes the two gaps' fidelities
      differ, which breaks the tie; random starts mostly break it too.
    - **One is noisy:** overlap9, s = 2, seed2, λa = 0.3, excess J 0.0236. Decision 2 ends undecided at r = 0.53
      and rounds up, freeing one gap more than brute force's 010100100.
  - Hyperparameters move the optimal fraction only between 0.933 and 0.958. β 5 → 50 does best, and more steps
    help slightly.
- **Sensitivity.**
  - Each brute-force flip threshold moves linearly with λd. The slope equals the extra depth of the flipped
    schedule, e.g. toy 2 layers (0.02 per 0.01) and chain10 14 layers.
  - Trained-and-rounded runs stay optimal on ≥ 0.95 of the sweep except at noiseless overlap8/9 with λd > 0
    (0.38-0.81), which is the tie above.
  - Budget mode: the trained schedule is optimal for J_B in 74 of 96 runs. Misses:
    - B = 1.5 at s = 1, λa = 0.3 on bench2/chain6/chain10, where brute force accepts the soft-budget overshoot
      (peak 2) rather than pay the fidelity loss (excess J 0.01-0.05);
    - the noiseless overlap tie.
- **Reqomp vs our schedules** (s = 1, all budgets):
  - Reqomp's output does not change with the budget on bench2 and the new benchmarks. Its hierarchical strategy
    reports "dependencies too complex" and falls back to lazy uncomputation.
  - On toy, budget 1 gives 7 qubits, depth 7, F 0.561, against our d = 1 at 7 qubits, depth 9, F 0.475.
    Reqomp reorders commuting gates, which our fixed base order never does.
  - On bench2, every budget gives 8 qubits, depth 10, F 0.407; our hold-all gives 9 qubits, F 0.426.
  - On chain10, 8 qubits, F 0.101; on overlap8, 8 qubits, F 0.198.
- **Scaling** (one 300-step run at s = 1, λa = 0.1, wall clock including compilation; 17 minutes in all):
  - **Chain family:** v2 takes 10.4 s at N = 2, 29.9 s at N = 10, 33.6 s at N = 12 and 80.3 s at N = 20 (largest
    group 2-3), roughly linear in N.
  - v1 training and brute force double per decision: 14.7 s at N = 10, 70 s at N = 12. v2 overtakes them near
    N = 11.
  - **Overlap family:** v2 takes 54/70/396 s at N = 3/5/8. The groups have 3, 3 and 5 decisions, with 40 branches
    per evaluation at N = 8, so cost follows the largest group, not N. At N = 8, v1 and brute force take 10 s.
  - v2's rounded schedule equals brute force at every N where brute force ran (N <= 12).

**Deviations.**
- **ASAP layering is a global decision, so naive gap-local regions change the depth.** Barriered v2 moved
  bench2's hold-all F from 0.426 to 0.374 and its flip from 0.20 to 0.15. The default is therefore the exact
  sync-grown regions. `barrier=True` remains, and only adds layers.
- **Robustness and sensitivity train with `sim.Exact` built from the brute-force table's own F_d.** Its loss
  equals v2's to 1e-10, and the tables are needed anyway. The v2 spot check (3 λa, 60 steps, s = 1) confirms
  identical trajectories.
- `circuits.overlap8` uses blocks YZY instead of ZXZ. ZXZ is layout-extended into one 68-branch group, at about 2 s
  per step. overlap9 still covers the layout-extension path.
- `evaluate.fidelity` calls `simulator.fidelity(p, d, noise)` when the simulator offers it. `sim.run_discrete`
  does, on the active qubits only.
- `experiments/benchmarks.py` lists only the baselines and brute-force argmins for N > 3 in the markdown.
  `results/benchmarks.json` keeps all 2^N rows: each table is stored as `{"columns", "rows"}`
  (`benchmarks.table_columns` / `table_rows`) and the file is written without indentation, 1.8 MB instead of
  12 MB. Nothing else reads it.
- `problem.py` is unchanged.

**What did not work.**
- Whole-program jit of v2 training on a 68-branch group compiled for 532 s and ran for 357 s. That led to the
  adjoint engine with per-segment jits.
- A 16-dimensional size-2 tensor view for permutations made XLA CPU stall. A 2-D gather with a custom VJP is 2x
  faster than a view flip plus select (measured).
- **v2 per-step cost** is about layers × active qubits × batch. Idle noise needs one pass per idle qubit, because
  the amplitude-damping jumps compose across qubits; this is 4.1 of the 6 ms per layer at B = 21, m = 7. As a
  result, v1 (2^N fidelities, then free steps) is faster up to N ≈ 11 for one run, and for every N <= 12 in a
  21-run sweep. `method="auto"` follows this, so integration is back to seconds.
- **Reqomp on Windows** needed three fixes (`PYTHONUTF8=1`, `setuptools<70`, `windows-curses`) and ran on the
  second install attempt. Its budget-independent lazy fallback limits the comparison: it shows one point per
  benchmark, not a trade-off curve.

## [N] Noise-axis, noise-awareness and -log F studies (2026-12-12)

**Built.**
- `noise.NoiseParams.scaled_axes(gate, inv_t1, inv_t2=None)` scales gate errors, 1/T1 and 1/T2 independently;
  `scaled_axes(s, s)` gives the same rates as `scaled(s)`.
- `fidelity_loss="1-F"` (default) or `"-logF"` on `loss.loss_terms`, `loss.total_loss`, `train.train`,
  `train.train_batch`, `train.sweep_lambda` and `baselines.objective`, `argmin_table`, `brute_force`,
  `flip_thresholds`.
- `sim.schedule_fidelities` (unbarriered) now runs meet-in-the-middle over the gap-local plan: half the decisions
  forward, half backward, one matrix product. It falls back to one run per schedule with `barrier=True` or when a
  side's states pass `sim.EXACT_STATE_BYTES` (256 MiB). v1 training and, through `sim.run_discrete.fidelities`,
  `baselines.schedule_table` use it. It matches `sim.discrete_fidelity` to 1e-12, with identical brute-force
  winners and flips at s = 0, 0.5, 1, 2 on every benchmark.
  - It loops over the per-layer kernels `discrete_fidelity` compiles. First call per benchmark is at most about
    5 s (per schedule: up to 29 s; whole-segment jits: up to 33 s); later noise settings take about 1 s on
    overlap9 against 26 s per schedule.
- `experiments/noise_axes.py`, `noise_aware.py`, `log_fidelity.py`, each with `--quick` and `--out`, sharing
  `experiments/noise_tables.py`; tests in `tests/test_noise_studies.py`. Full runs take about 7, 6 and 2 minutes.
- Fixed in `loss.total_loss`: `jax.grad` of it counted the fidelity gradient twice. Its values and training (which
  uses `loss_terms`) are unchanged.

**Study A, gate error x idle decay (13 x 13 grid, scales 1/8 to 8): hypothesis not supported.**
- The first flip point tracks overall noise magnitude and gate error rather than the idle/gate ratio. Variance
  explained by the ratio is 0.15-0.38, against 0.35-0.85 for the product idle x gate and 0.49-0.62 for the gate
  scale.
- Next to zero noise, both sources raise the flip point on all six benchmarks (per unit scale: gate 0.11-0.55,
  idle 0.03-0.45). Freeing adds gates and also layers in which every other qubit decays.
- The schedule at the lowest peak is the same over the whole grid on five benchmarks. overlap8 switches from
  01001010 to 10010100 at gate scale >= 5.7 and idle scale <= 1.4.
- Freeing raises F only where the hold-all F is below 0.1, mostly with gate > idle.
- Trained sweeps at six grid points per benchmark: 744 of 756 runs optimal. The misses are at gate 8, idle 0.125
  (overlap8 11, overlap9 1; excess J about 0.02 at most).

**Study B, noise-aware against min depth / min 2q at a fixed peak: supported on overlap8 and overlap9 only.**
- Criterion: at least 0.005 in F while the noiseless pick still has F >= 0.1.
- The gain is tie-breaking among schedules the noiseless objective cannot separate: 61 comparisons, up to 0.017.
  A pick outside the tie set reaches the criterion once (overlap9, gate 1/8, idle 5.7, +0.0115).
- At s <= 2 the first tie in counting order is already the best one on both overlap circuits, so the gain there is
  over a random tie-break.
- chain10 has 48 differences of 0.005 or more, all with F < 0.1. toy, bench2 and chain6 have none.
- min depth and min 2q give identical counts.

**Study C, -log F: supported where F_hold >= 0.1, not supported over all noise scales.**
- Where F_hold >= 0.1 (largest such s: toy 4, bench2 2, the rest 1): the -log F first flip is non-decreasing on 6
  of 6 benchmarks, also on a grid stepping by 2^(1/8). Verdict for this reading: supported.
- 1 - F is non-decreasing there on 0 of 6: it peaks inside the range (s = 0.34 to 1.47 on the fine grid), so its
  turnover appears well above the floor.
- Over all scales s = 0 to 8: -log F turns over on all six (0 of 6). Verdict for this reading: not supported. Both
  schedules approach the fidelity floor and F_low / F_hold rises back toward 1, passing it on every benchmark but
  toy. The flip reaches 0 where the lowest peak wins at lam_a = 0.
- Over the sweep scales s = 0, 0.5, 1, 2: 5 of 6 (1 - F: 0), so not supported. chain10 falls from 0.833 at s = 1
  to 0.361 at s = 2, where its F_hold is 0.027.
- Chosen schedules match 1 - F at every peak level for s <= 2 and differ only at s = 4 and 8.
- Trained sweeps (21 lam_a x 4 scales): -log F 457 of 504 optimal, 1 - F on the same grid 448 of 504. toy and
  bench2 are optimal throughout.

**Deviations.**
- Study C trains on 21 lam_a in [0.01, 2], since -log F flips reach 0.83, beyond the usual [0.01, 0.3].
- Study A's trained sweeps use 21 lam_a around each grid point's own flips.

**What did not work.**
- Training at lam_a far above the flip frees both of two interchangeable gaps on overlap8/9 (most misses outside
  the +-15% band), and near zero idle decay it settles on another near-equivalent set of gaps.
- Under -log F a half-freed schedule right at a flip costs much more (chain6, s = 1: excess J 0.32).

**Engine choice (`method="auto"`), recalibrated for the faster v1.**
- `train.method_costs` counts in v2 branch-steps: v1 = 2^N x `TABLE_SCHEDULE_COST` (0.05), v2 = steps x runs x
  branches. This replaces the v1 = 2^N discrete runs rule and the `[F]` crossover near N = 11.
- 0.05 comes from warm table time per schedule over warm branch-step time: chain10 0.054, chain12 0.029,
  overlap8 0.089, overlap9 0.058 (chain6 0.243, where either estimate picks the same engine).
- With `barrier=True` or above `sim.EXACT_STATE_BYTES` (`sim.fidelity_split` is None), v1 runs one schedule at a
  time and keeps the old price of 1 / `BRANCH_STEP_COST` branch-steps each.
- A fresh chain12 run of 300 steps takes 5.9 s on auto (v1); forcing v2 took 51.9 s. v2 is picked below about 9
  run-steps on chain12, where it is faster once compiled (0.16 s against 0.69 s at one step) and slower from a
  cold start (9.5 s against 5.0 s).
- `results/scaling.json` v1 timings predate the faster v1.

## [S] Search-based decoding and the beyond-brute-force test (2026-12-12)

**Built.**
- **`search.py`.** All searches score the exact J(d) = (1 - F_d) + λa·peak_d + λd·(depth_d - depth_0) of
  `baselines.brute_force`.
  - `FidelityStore(p, noise)` simulates each schedule once and can be preloaded from a `schedule_table`.
  - `Objective(store, λa, λd)` counts the distinct schedules one search scores (its "exact evaluations").
  - Search functions: `decode`, `greedy`, `local_search_restarts(k, seed, budget)` and `exhaustive` (N <= 16).
    Each returns `SearchResult(d, J, evaluations, seconds)`.
  - `seconds` = the search's own time + evaluations × the store's median simulation time. Methods that share a
    store are therefore timed as if each ran alone, and compile time is charged to none of them.
- **`decode(p, r, noise, λa, λd, samples=16, seed=0)`.**
  - Scores the 0.5-rounded d and K Bernoulli(r) draws.
  - Runs best-improvement single-flip local search from the rounded d and from the best draw, and keeps the
    better end point.
  - It is used in `experiments/robustness.py` and `experiments/integration.py`; plain rounding is still
    reported next to it.
- **Benchmarks.** `circuits.LARGE_BENCHMARKS`: chain12/16/20 (6 scratch gaps each) and overlap12 (YYYY),
  overlap13 (YZYZY, groups 3/5/5), overlap15 (YYYYY) and overlap19 (YYYYYII), all on ≤ 12 qubits, saved to
  `results/problems/`.
- **`experiments/beyond_brute_force.py`.** Compares five methods per (benchmark, noise scale, λa), with
  exhaustive search as ground truth for N ≤ 13:
  - rounding;
  - trained + `decode`;
  - `greedy`;
  - restarts at `decode`'s evaluation budget ("restarts@decode");
  - restarts at `decode`'s budget plus training converted to evaluation equivalents ("restarts@pipeline").
  - **Settings.** λa ∈ {0.04, 0.1, 0.25, 0.6}, s ∈ {0, 0.5, 1, 2}, 100 Adam steps from z = 0, `method="auto"`.
  - **Training cost** = its share of batch wall time / median exact-evaluation time, plus 2^N / runs when v1
    reuses the exhaustive table.

**Headline numbers.**
- **Robustness** (`results/robustness.md`; 756 runs per benchmark, all starts; optimal fraction, rounding →
  decode):

  | benchmark | rounding | decode |
  | --- | --- | --- |
  | bench2 | 0.997 | 0.999 |
  | chain6 | 0.988 | 0.988 |
  | chain10 | 0.989 | 0.989 |
  | overlap8 | 0.938 | 0.992 |
  | overlap9 | 0.927 | 0.966 |

  - **Max excess J** on the overlap family drops from 0.123 to 0.0036.
  - **Outside the ±15% band**, misses drop from 49 to 0.
  - **Cost:** decode uses 12.6 exact evaluations on average (max 34) against brute force's 256-512.
  - **Noiseless overlap8** goes from 0.841 to 1.000 and **noiseless overlap9** from 0.810 to 0.958.
- **K sweep** (K = 0, 1, 4, 16, 64): decode is never worse than K = 0 by construction.
  - overlap8: 0.989 at K = 0, 0.992 at K = 16, 1.000 at K = 64 (16.1 evaluations).
  - overlap9: 0.964, 0.966 and 0.970.
  - chain6/10 do not move with K.
  - K = 16 is kept as the default.
- **Miss types** (decode, all runs):
  - **chain6 9, chain10 8, bench2 1 are all `joint_peak`.** Brute force frees every scratch gap and reaches a
    lower peak; rounding holds them all. No single flip lowers the peak, so local search cannot reach it, and
    samples from a confident r do not either. All of these runs are inside the ±15% band.
  - **overlap8 6, overlap9 26 are `same_peak`.** They are fidelity or depth trade-offs at the right peak.
  - The tie type (`single_flip_peak`, 29 rounding misses) is fully removed.
- **"One too many" misses** (rounding frees a superset of brute force's gaps):
  - **Excess J 0.02, noiseless, 31 runs:** the training loss at the two discrete schedules prefers brute
    force's d, both at β = 20 and with the true max. So SmoothMax does not rank the miss higher, and the
    explanation is not supported. The extra decision stays near r = 0.5 inside the relaxation. β 5 → 50 removes
    none of them; decode removes all 31.
  - **Excess J 0.0014-0.0036, noisy and near the threshold, 22 runs:** the surrogate prefers the miss until
    the exact depth replaces the additive λd·Σ dᵢΔᵢ. Freeing two gaps adds more layers than ΔA + ΔB, so the
    depth term's additivity causes these misses, not SmoothMax. Decode removes 3, because the fix needs a joint
    move.
  - **overlap9, 13 runs** (excess 0.04 and 0.097, at λa 0.077 noiseless and 0.18 at s = 0.5, each within 4% of
    a flip): rounding frees one gap and brute force holds everything. The surrogate already prefers hold-all,
    and decode does not reach it, because these are joint two-gap differences.
- **Integration:** decode matches brute force at 84/84 sweep points on toy and bench2. Decode uses ≤ 2 and ≤ 4
  evaluations; rounding also had 0 mismatches.
- **Beyond brute force** (`results/beyond_brute_force.md`, 16 settings per benchmark, 112 in all, 9268 s with
  3 workers):
  - **Trained + decode reaches the reference J in 112/112 settings.** That includes 48/48 against exhaustive
    search at N = 12-13. Above N = 13, the reference is the best J any method found.
  - **Rounding alone** reaches it everywhere except overlap13 (10/16).
  - **Greedy** reaches it in 50-56% of settings. All 53 greedy misses are at λa = 0.25 and 0.6, above the
    flip threshold, and all end at a higher peak, as predicted: from hold-all, freeing one scratch gap never
    lowers the peak. Greedy's excess J reaches 0.44-0.48.
  - **restarts@decode** (13-36 evaluations) reaches it in 0-12%.
  - **restarts@pipeline** (the same total cost as training + decode, 635-5654 evaluation equivalents) ties
    decode on 5 benchmarks and loses on 2:
    - chain16 in 8 settings, with excess up to 0.44;
    - overlap15 in 5 settings, with excess up to 0.0026.
    - It never beats decode.
  - **Cost of the gradient method** (training per run + decode):
    - chain12-20: 635-833 evaluation equivalents (8-16 s);
    - overlap12 (v1): 1053;
    - overlap13: 3773 (197 s, against 8192 evaluations and 367 s for exhaustive search);
    - overlap15: 1094;
    - overlap19: 5653 (462 s).
    - Greedy needs 13-21 evaluations (under 1.1 s).
- **Plain answer.** The gradient method beats greedy exactly where lowering the peak needs several gaps freed
  at once, which is every setting above the flip threshold (λa ≥ 0.25 here). There greedy is stuck at hold-all
  with excess J up to 0.48.
  - It beats random restarts at an equal exact-evaluation budget almost everywhere.
  - At an equal total compute budget, restarts match it on 5 of 7 benchmarks, and it wins on chain16 and
    overlap15.
  - The price is 30-280x greedy's cost and 40-160x its own decoding cost. On overlap13 it costs about half of
    exhaustive search, and on overlap19 about 1% of 2^19.
  - Below the flip threshold, hold-all is optimal and greedy ties it at a small fraction of the cost.

**Deviations.**
- **`decode` descends from both the rounded d and the best sample**, not only from the best of them as the
  brief says. Descending from the best sample alone was not monotone in K: on overlap8, K = 0 gave 0.989 and
  K = 16 gave 0.980, because a lower-J sample can lead into a worse basin. The second descent costs about one
  extra local search.
- **Large benchmarks are in `circuits.LARGE_BENCHMARKS`**, not `circuits.BENCHMARKS`.
  `experiments/benchmarks.py` brute-forces every entry of `BENCHMARKS`, and `schedule_table` refuses N > 12.
- **Part 2 uses 100 Adam steps instead of 300**; robustness shows 100 steps at β 2 → 20 is as good, 0.956.
  It uses 4 λa values. The run took 2 h 34 min with 3 workers instead of the 60-minute target. The noisy v2
  training on overlap13 (258 s per run) and overlap19 (611 s per run) dominates, as agreed.
- **Each (benchmark, noise scale) task runs in one of `--jobs` worker processes.** A first attempt with 6 workers plus a concurrent
  robustness run was stopped for low system memory.

**What did not work.**
- **A higher final β does not remove the "one too many" misses** (β 5 → 50 fixes 0 of 31), and the SmoothMax
  explanation is not supported (above).
- **More samples do not help the chain `joint_peak` misses.** r is confident (near 0 on every scratch gap), so
  Bernoulli draws reproduce hold-all, and single flips cannot reach the all-freed optimum. A move that frees
  every gap covering the peak step together, or a decoder that searches over the peak level directly, would
  address these.
- **Changes for the other agent** (`loss.py`, not edited here): an exact or pairwise depth term in place of
  λd·Σ rᵢΔᵢ would remove the 22 noisy near-threshold "frees more" misses.

## [L] Headline results switched to -log F (2026-12-13)

**Decision.** Reported results use -log F, not 1 - F: errors multiply, so -log F adds them up and the flip point rises
with noise wherever F_hold >= 0.1. Claims are limited to F >= 0.1.

**Built.**
- `common.HEADLINE_LOSS = "-logF"` and `--fidelity-loss` on `integration.py`, `landscape.py`, `robustness.py`,
  `sensitivity.py` and `beyond_brute_force.py`. `search.py` functions take `fidelity_loss`. Library defaults stay "1-F".
- The 21-point lam_a sweep is [0.01, 2] under -log F and [0.01, 0.3] under 1 - F (`common.sweep_lams`).
- `integration.py --fidelity-loss=1-F` writes `<p>_1mF*`, which `website/build.py` (the November report) reads. These
  match the previously committed 1 - F results to 1e-13.
- `benchmarks.py` lists flip points under both losses.
- `beyond_brute_force.py` saves each finished (benchmark, noise scale) task under `results/checkpoints/<out>/` and
  resumes from there; `--benchmarks` runs a subset.

**Results.**
- toy and bench2: 84/84 each, rounding and decode. Flips at s = 0, 0.5, 1, 2: toy 0.0200, 0.0893, 0.1547, 0.2708;
  bench2 0.0600, 0.2743, 0.4638, 0.7427.
- Robustness, all starts, rounding -> decode: chain6 0.988 -> 1.000, chain10 0.893 -> 0.974, overlap8 0.853 -> 0.988,
  overlap9 0.847 -> 0.995. Rounding is lower than in `[S]` because of the wider lam_a range, not the loss: on one grid,
  -log F has 457/504 optimal and 1 - F 448/504 (`results/log_fidelity.md`).
- 8 decode misses lie outside the +-15% band, all chain10 at s = 2 (F_hold = 0.027), with excess J up to 0.278.
- Beyond brute force, 5 benchmarks x 20 settings: decode 97, rounding 94, greedy 56, restarts@pipeline 86,
  restarts@decode 6. Where the best schedule lowers the peak (44 settings), decode 44 and greedy 0. The 3 decode misses
  are at s = 2 with F < 0.03.
- Budget mode: 81/96 optimal. lam_a = 0.3 is below most flip points at s = 1, so it does not enforce a budget.

**Not rerun under -log F:** overlap13 and overlap19 in `beyond_brute_force.py` (about 2.5 h), and `noise_axes.py`.

**Changed test.** The quick sensitivity test asserts excess J < 0.01 instead of exact optimality: at B = 1.5 the toy's
two schedules nearly tie under -log F and training takes the other one.

**Timing.** The laptop slept during the robustness run, so `seconds` in `results/robustness.json` is inflated.
