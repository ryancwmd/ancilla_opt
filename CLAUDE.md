# CLAUDE.md: project guide for agents

Differentiable ancilla reuse, a JAX prototype. The full spec is `instructions.md`; read its shared sections plus
your workstream's. Cross-agent decisions and deviations go in `NOTES.md`. This file is the quick reference:
how to work in the repo, plus each workstream's status.

## Working in this repo

- Environment: `uv sync`, then `uv run pytest` / `uv run python <script>`. Python 3.11 (pinned).
- Branch from `main`: `agent-a`, `agent-b`, `agent-c`. Prefer a separate git worktree per agent.
- Only edit the files your workstream owns (table in instructions.md). `problem.py` changes go through B.
- `jax.config.update("jax_enable_x64", True)` at import; complex128. Qubit 0 is the most significant bit.

## Shared contract: problem.py (B)

Status: committed to `main`. Stdlib only, imports on Python 3.8+ (checked with 3.8.20).

| Function | Purpose |
| --- | --- |
| `validate(p)` | Raises `ValueError` for rules 1–6 plus structural checks |
| `to_json` / `from_json` | JSON round trip, complex as `[re, im]` |
| `gap_gates(p, dec)` | `range(free_after + 1, recompute_before)` |
| `build_schedule(p, d)` | Logical gate list for 0/1 vector d |
| `physical_schedule(p, d)` | Same, with ancillas reassigned by greedy interval colouring |
| `layers(gates)` | ASAP layering, list of lists of gate indices |
| `ancilla_intervals`, `assign_intervals` | Interval logic used by `physical_schedule` and `evaluate.py` |
| `compute_gates(p, anc)` | The ancilla's compute gates (rule 3 definition) |

Checked values on the toy: logical layers 7 and 7, physical layers 7 and 9, and b moves onto qubit 4 when freed.

## Integration status (`main`)

`agent-a` and `agent-b` are merged into `main`; the final-report work (`[F]` in NOTES.md) adds v2, the parametric
benchmarks, three experiment scripts and the Reqomp adapter. `uv run pytest`: 218 passed (~4.5 min).

- [x] A1-A3: `sim.py`, `noise.py`, `loss.py`, `train.py`, with v2 gap-local `simulate_mixture`; training picks
  v1 or v2 by cost (`method="auto"`)
- [x] B1-B3: `problem.py`, `circuits.py`, `evaluate.py`, `baselines.py`, `circuits.bench2()`, `experiments/benchmarks.py`
- [x] I: `uv run python experiments/integration.py --problem <toy|bench2>` (toy ~3 s, bench2 ~5 s)
  writes `figures/<p>_{training,lambda_sweep}.png`, `results/<p>_table.{md,json}` and `results/<p>.json`.
  Trained-and-rounded r matches brute force at all 84 sweep points on both; the table includes Reqomp rows.
- [x] Benchmarks: `chain6`, `chain10`, `overlap8`, `overlap9` from `reqomp_adapter/analyze.py`, saved in
  `results/problems/`.
- [x] Experiments (each has `--quick`, tested in `tests/test_experiments.py`):
  `experiments/scaling.py`, `robustness.py`, `sensitivity.py` write `results/<name>.{json,md}` and figures.
- [x] C1-C2: Reqomp runs on every benchmark (`reqomp_adapter/README.md`); C3 acceptance via `analyze.py`.
- [x] S (`[S]` in NOTES.md): `search.py` decodes trained r (`decode`, the default in `integration.py` and
  `robustness.py`, still 84/84) and adds `greedy` / restarts baselines. Decode lifts overlap8/9 from
  0.938/0.927 to 0.992/0.966 optimal.
  - `experiments/beyond_brute_force.py [--jobs 3]` (2.6 h at full size) compares them on
    `circuits.LARGE_BENCHMARKS` (N = 12-20) and writes `results/beyond_brute_force.{json,md}` and figures.
  - Trained + decode reaches the reference J in 112/112 settings. Greedy reaches it in 50-56%.
- [x] Final report (`[R]` in NOTES.md): every experiment script takes `--fidelity-loss=-logF` and `--out`; the
  report's results are the `*_logF` files in `results/` and `figures/`.
  - `uv run python website/build_report.py` fills `website/report_source.html` and writes the standalone
    `website/report.html`. It stops if any `{{token}}` is left unfilled.
  - `experiments/scaling.py` brute-forces up to `--brute-max` (20) decisions; `--large <name>` adds a
    `LARGE_BENCHMARKS` circuit. `scaling.py`, `sensitivity.py`, `noise_axes.py` and `landscape.py` take
    `--replot`.
  - `experiments/demo_schedules.py` draws the report's before/after figures (`figures/demo_<name>.png`) from the
    trained schedules saved in `results/robustness_logF.json`.

## Module quick reference

- **A**: `sim.run_discrete(p, d, noise, barrier=False)` gives the full ρ, and `sim.discrete_fidelity` (also
  `sim.run_discrete.fidelity`) gives F on the active qubits only (data plus `pool[:peak(hold-all)]`).
  - `sim.soft_fidelity(p, noise, "v2"|"v1")` returns an engine with `value(r)` and `value_and_grad(r)` for a
    batch r (B, N): `sim.GapLocal` (v2, adjoint gradient) or `sim.Exact` (v1, 2^N fidelities, N <= 12; pass
    `fids=` to reuse a brute-force table).
  - `sim.plan(p, barrier)` gives the v2 groups (`.summary()`). `sim.mixture_fidelity` and
    `sim.simulate_mixture` are v2 and `jax.grad`-differentiable; `sim.simulate_mixture_exact` and
    `sim.schedule_fidelities` are v1.
  - `noise.NoiseParams` with `.none()`, `.scaled(s)`.
  - `train.train(p, noise, lam_a, ..., method="auto", z0=None, init_std=0, out=None)` returns
    `TrainResult(z, r, history, config)`. `config["method"]` records the engine used.
  - `method="auto"` takes the cheaper engine by `train.method_costs(p, steps, runs)`, counted in v2
    branch-steps: v1 is `TABLE_SCHEDULE_COST` (0.05) per schedule, v2 is steps x runs x branches per evaluation.
    Pass `"v1"` or `"v2"` to choose explicitly.
  - `train.train_batch(p, noise, lam_as, z0s, ..., engine=None)` trains a batch of runs; a given engine is used
    as is.
  - `train.sweep_lambda(p, base_noise, scales, lam_as, method="auto")` returns `{"runs": {"<s>": {"r": ...}}}`.
- **B**: `circuits.BENCHMARKS` maps names to Problem builders: toy, bench2, chain6, chain10, overlap8,
  overlap9.
  - `circuits.chain(pattern)` and `circuits.overlap(blocks)` build the parametric families (at most 12 qubits).
  - `evaluate.evaluate(p, d, noise, simulator=sim.run_discrete)` gives exact metrics.
  - `baselines.schedule_table` plus `baselines.flip_thresholds` give exact λa flip points.
- **C**: `reqomp_adapter.analyze.analyze(name, n, gates, prep, names)` turns a gate list into a Problem
  (simplified stand-in, not Reqomp).
  - `reqomp_adapter/run_reqomp.py` runs in Reqomp's venv, and `reqomp_adapter/score.py` writes
    `reqomp_adapter/results/<p>.json` (`runs` with `budget`, `qubits`, `depth`, `two_qubit_equiv`,
    `fidelity_<s>`), which `integration.py` reads.
- **S**: `search.FidelityStore(p, noise, table=None)` caches exact metrics per schedule.
  - `search.decode(p, r, noise, lam_a, lam_d, samples=16, seed=0, store=None)` turns trained r into a schedule
    (rounding plus Bernoulli(r) samples, then single-flip local search from the rounded d and the best sample).
  - `search.greedy`, `search.local_search_restarts(..., k, seed, budget)` and `search.exhaustive` cover the
    other searches.
  - Each returns `SearchResult(d, J, evaluations, seconds)`, with `evaluations` = distinct schedules scored
    exactly.
  - `circuits.LARGE_BENCHMARKS` maps chain12/16/20 and overlap12/13/15/19 to builders. They are kept out of
    `BENCHMARKS`, which `experiments/benchmarks.py` brute-forces.
- Noise objects are duck-typed in B's code: anything with `p1`, `p2`, `p3`, `t_layer_us`, `T1_us`, `T2_us`.
- **N** (noise studies): `NoiseParams.scaled_axes(gate, inv_t1, inv_t2)`; `fidelity_loss="1-F"|"-logF"` on the
  loss, training and `baselines` objective and flip functions.
  - `sim.schedule_fidelities(p, noise, max_decisions=12)` gives all 2^N F_d fast (meet-in-the-middle over the
    plan); `baselines.schedule_table(..., max_decisions=12)` uses it when given `sim.run_discrete`.
  - `experiments/noise_tables.py`: `table(name, noise)` gives benchmark rows for noise sweeps.
  - `experiments/noise_axes.py`, `noise_aware.py`, `log_fidelity.py` (each `--quick`, `--out`) write
    `results/<name>.{json,md}` and figures.
