# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Research codebase for studying Quality-Diverse (QD) evolutionary algorithms with developmental neural network policies. The central research question is how developmental processes and noise affect evolutionary dynamics across different QD optimization strategies.

## Commands

**Install dependencies:**
```bash
uv sync
```
jax is pinned to 0.11.2 everywhere: with CUDA 12 on Linux, with `jax-graft` (experimental Metal backend, the default device there; `JAX_PLATFORMS=cpu` to use the CPU) on Apple silicon. Intel Macs are not supported (no jaxlib build). `src/jax_compat.py` restores what kheperax needs from older jax versions.

**Run an experiment** (one config = one experiment: every sweep combo × every seed of `--seeds`):
```bash
uv run python -m scripts.run_experiment configs/<xx>/<cfg>.yml
```
- `--seeds 0-4` — seeds to run (default 0; not in the config); `--combo I` — one sweep combo only; `--list` shows the combos
- `--task-id T` (or `$SLURM_ARRAY_TASK_ID`) — a single run: `combo = T % n_combos`, `seed = T // n_combos`
- `--set a.b=v ...` — override config entries (debugging; a change of protocol deserves its own config)
- `--smoke` — 2 generations of every combo + checkpoint reload in a temp folder; run it before launching

Finished runs are skipped and interrupted ones resume from their last checkpoint. Re-run the same command to add seeds or sweep values, or to extend runs (higher `train_steps`). Any other config change on an existing run is refused.

**Submit on the cluster** (SLURM, ssh host `real`; one job array over all combos × seeds, from the login node of a clone with the code pulled):
```bash
uv run python -m scripts.submit configs/<xx>/<cfg>.yml [--seeds 0-4] [--dry-run] [--per-gpu K] [--max-queued N] [--time=01:00:00 ...]
```
`scripts/run_experiment.sbatch` is the only SLURM script, shared by all configs (defaults: 1 GPU, 8 CPUs, 32G, 4h); unknown options go to sbatch as `--option=value`. Logs in `logs/`. Resubmitting resumes / skips runs. `src/config.py` must stay free of JAX imports (used on the login node).

**Dev run on CPU** (`configs/dev.yml`, a few seconds per run, writes to `data/dev/`):
```bash
JAX_PLATFORMS=cpu uv run python -m scripts.run_experiment configs/dev.yml
```

**Post-hoc analysis** (needs `uv sync --extra plotting`, for IPython):
```bash
uv run python -m src.analysis.analysis data/<xx>/<cfg>[/<combo>] [--cf] [--species] [--samples] [--genetic] [--seeds SEED ...]
```
- `--cf` — counterfactual analysis (slow)
- `--species` — species-level trajectory analysis
- `--samples` — analyse all sample checkpoints, not just the last full one
- `--genetic` — genetic PCA diversity analysis across samples

Results are cached in `<run>/metrics.pkl` (not to be confused with `metrics.jsonl`, the training log); re-running skips already-computed sub-analyses. A sweep folder is analysed combo by combo. Old W&B group ids also work (pickled data in `data/<group_id>/`).

**Species counts** (HDBSCAN clusters of the `population` record, every 10 generations; saved in `<run>/species.npz`):
```bash
uv run python -m src.analysis.speciation data/<xx>/<cfg>[/<combo>] [...] [--every 10] [--workers 6] [--force]
```
`load_species(run_dir, min_cluster_size)` and `speciation_rate` (net rate, from the smoothed counts) in `src/analysis/speciation.py`.

**Counterfactual distributions over time** (developmental noise x mutation strength, as factors of the run's values; one jitted function for the whole grid; `src/analysis/noise_counterfactual.py`, results in `<run>/counterfactual/`, read with `noise_counterfactual.load(run_dir)`):
```bash
uv run python -m scripts.counterfactual data/<xx>/<cfg> [--seeds 0-4] [--every 100] [--dev ...] [--mut ...] [--list]
sbatch --array=0-<n-1> scripts/counterfactual.sbatch data/<xx>/<cfg> [...]     # cluster: one run per array task
```

**Compare metrics across experiments / combos:**
```bash
uv run python -m scripts.compare data/<xx>/<cfg> [...] [--metrics METRIC ...] [--out_dir PATH]
```

**Browse experiments** (local web page, read only; needs no extra install step):
```bash
uv run --group webui python webui/server.py [--data data] [--port 8000]
```
`webui/server.py` (FastAPI) serves the runs of `data/` as JSON, `webui/static/` is the page (plain JS, no build step): status, metric curves per run / condition, saved data, config, note. "Explore samples" on a run page loads the run (`webui/explorer.py`, JAX on CPU) and shows the descriptors of each saved sample on the CVT partition and the maze, with a generation slider; clicking an individual shows its developmental / mutational distributions (functions of `src/qd/evaluation.py`). The Map / Tree button switches to the tree (`webui/static/tree.js`): 3D scatter of the `population` record in the first principal components of its projected genotypes (at most `MAX_POINTS` points, drawn at random); clicking a point finds the sampled individual with the closest genotype, to open it on the map. Headline metrics: `HEADLINE` in `server.py`. Old W&B groups are not listed.

## Experiment notes

`notes/experiments/`: one note per experiment at the path of its config (`configs/<xx>/<cfg>.yml` → `notes/experiments/<xx>/<cfg>.md`), from `TEMPLATE.md`; index table in `README.md`. Write objective, hypotheses and protocol when creating the config; add commit / job id / seeds on launch; fill Results and Discussion when the runs are done, and update the index.

## Architecture

### Execution Flow

`scripts/run_experiment.py` expands the sweep and runs the generation loop; `src/experiment.py` (`build`) wires up the components from a resolved config:

1. **Algorithm** (`src/qd/`) — repertoire class + mutation function + CVT centroids
2. **Policy** (`src/policy/`) — neural network whose *array parameters* are evolved
3. **Task** (`src/tasks/`) — evaluates a policy, returns fitness + behavior descriptor
4. **Intervention** (`src/intervention/`, optional) — modifies the repertoire mid-run (e.g., extinction events)

`src/qd/train.make_train_fn` returns `(init_fn, train_chunk)`; `train_chunk(state, n)` runs n generations in one jitted `lax.scan`. Logging, samples and checkpoints are written in Python between chunks (no host callbacks). All randomness comes from `state.key`, so results do not depend on the chunking and resumes are exact.

### Registry Pattern

All swappable components use string-keyed registries in their `__init__.py`. The config `which` field selects the implementation:

| Registry | Keys |
|---|---|
| `REPERTOIRES` | `me`, `greedy_me`, `implicit_me`, `ga`, `fitness_me` |
| `MUTATIONS` | `continuous`, `evolvable`, `annealed` |
| `CROSSOVERS` | `uniform`, `arithmetic`, `single_point` |
| `PAIRINGS` | `random`, `local`, `nearest`, `radius`, `genetic` |
| `POLICIES` | `rand`, `direct`, `hypernet`, `plastic_hypernet`, `simple_hypernet`, `neuron_hypernetwork`, `hypernca`, `neuron_nca`, `grn` |
| `TASKS` | `kpx` (Kheperax robot), `topo` (topology), `simple`, `grn`, `grn_dyn` |
| `INTERVENTIONS` | `extinction`, `viability`, `continuous_viability`, `fixed_viability`, `warmup_viability`, `islands` |

### Policy Encoding

Policies are Equinox modules. Only the *array leaves* (parameters) are evolved; the static structure (architecture) is shared. The training system separates them with `eqx.partition`/`eqx.combine`:
- `policy_fctry` — factory that instantiates a fresh policy given a JAX key
- `prms_to_policy` — reconstructs a full policy from evolved parameter arrays (captured in `Task.__init__` via closure)

### Training Loop Internals (`src/qd/train.py`)

Each generation (`_train_step`):
1. Samples `N` parents from the repertoire
2. Optionally applies crossover with a paired partner pool
3. Applies mutation (vmapped over N)
4. Evaluates offspring with the task (vmapped over N; if K>0, each genotype gets K stochastic evals)
5. Calls `repertoire.add(...)` which resolves niche conflicts and updates `NicheInfos`/`GenotypeInfos`
6. Optionally applies an intervention, computes the metrics and, every `evaluation.every` generations, the evaluation metrics

`TrainState` (a `flax.struct.PyTreeNode`) carries `repertoire`, `steps`, `key`, and `intervention_prms`.

### Config Format (`configs/*.yml`)

```yaml
N: 512                  # population size (offspring per step)
K: 4                    # stochastic evals per offspring (0 = single eval)
train_steps: 5000
nb_centroids: 1024
nb_init_genotypes: 512  # optional, defaults to N

policy:
  which: "rand"         # selects from POLICIES
  # ...policy-specific kwargs

task:
  which: "kpx"
  # ...task-specific kwargs

repertoire:
  which: "greedy_me"
  # ...repertoire-specific kwargs

mutation:
  which: "annealed"
  # ...mutation-specific kwargs

logging:                # repertoire metrics (src/qd/metrics.py)
  every: 1              # generations between computations
  chunk_size: 100       # max generations per jitted call

checkpoints:            # full TrainState (also always saved at the end)
  every: 500
  keep_last: 1          # null = keep all

samples:                # small sampled repertoires, all kept (absent = off)
  every: 100            # generations between samples (gen 0 is saved too)
  size: 16              # individuals, drawn by repertoire.select

population:             # every occupant, genotypes randomly projected (absent = off)
  every: 10
  projection_dim: 128

genealogy: true         # parent niche of every newborn, every generation (default false; not with `ga`)

evaluation:             # developmental (d:) / mutational (m:) distribution metrics (src/qd/evaluation.py)
  every: 100            # default 1
  sample_size: 32       # genotypes sampled per evaluation (0 or absent = skip)
  K: 64                 # evals per sampled genotype for distribution estimation

crossover:              # optional
  which: "uniform"
  # ...

pairing:                # optional, controls crossover partner selection
  which: "random"
  # ...

intervention:           # optional
  which: "warmup_viability"
  # center: "start"     # kpx: start position of the robot in descriptor space (follows task.make_quad)
  # ...

sweep_on:               # optional: mirrors the config; grid product of all the leaves
  mutation:
    sigma_zero: [0.05, 0.1]
  policy:
    sigma: range(0.0, 0.1, 3)     # linspace(start, stop, n); also random(min, max, n)
# sweep_exclude: [{mutation: {sigma_zero: 0.05}, policy: {sigma: 0.0}}]   # drop combos
```

Any entry can be swept (`src/sweep.py`). Unknown top-level keys, and unknown keys in `logging` / `checkpoints` / `samples` / `population` / `evaluation`, are errors.

### Logging and data

`src/log.py` (`ExperimentManager`): plain files only, no external service. `configs/<xx>/<cfg>.yml` writes to `data/<xx>/<cfg>/[<combo>/]seed_<N>/`:
- `config.yaml` (resolved config), `git.yaml` + `git.diff` (code provenance)
- `metrics.jsonl` — one row per generation where something was computed (`logging.every`, `evaluation.every`); columns not computed at that generation are absent
- `ckpts/gen-<G>.eqx`, `samples/gen-<G>.eqx` — `step` / G = generations done, 0 = initial repertoire
- `population/gen-<G>.npz`, `genealogy/gen-<G>.npz` — records of the whole repertoire, one file per chunk (format: `src/qd/record.py`); computed inside the scan, read with `run.population` / `run.genealogy`; `src/analysis/genealogy.py` traces ancestors
- `repertoire_fitness.png` — final repertoire

Sweeps also write `data/<xx>/<cfg>/sweep.yaml`. Checkpoints hold only arrays (Equinox serialisation): the structure is rebuilt from `config.yaml`, so changing constructor defaults changes how old runs are rebuilt. Read runs with:
```python
from src.experiment import load_run, find_runs
run = load_run("data/<xx>/<cfg>/seed_0")
run.metrics                        # DataFrame
run.samples, run.load_sample(100)  # generations available, TrainState with numpy leaves
run.load_checkpoint()              # last full TrainState
```

CVT centroids (qdax k-means) are not bit-reproducible across processes (~1e-7); each run's own centroids are in its checkpoints.

Old W&B runs (`data/<group_id>/`, pickles) are still readable by the analysis code and notebooks (if their repertoire class still exists); the W&B API needs `uv sync --extra legacy`.

### Analysis (`src/analysis/`)

Entry point is `src/analysis/analysis.py`. It reconstructs all experiment components from the saved config, then runs per-seed analyses:

- **Developmental/mutational distributions** — for each sampled genotype, estimates the distribution of behaviours across `n=128` stochastic evaluations, with and without mutation. Metrics: entropy `H(d)`, `H(m)`, Jensen-Shannon divergence between developmental and mutational distributions.
- **Species analysis** (`species.py`) — clusters genotypes by behavioural distribution similarity
- **Counterfactual analysis** (`counterfactual.py`) — compares individual counterfactual outcomes
- **Genetic analysis** (`genetic.py`) — PCA-based diversity metrics across checkpoint samples
- **Tree/lineage analysis** (`tree_analysis.py`) — detects transient cluster lineages using DBSCAN; entry point `sprout_analysis(pcs_per_step, ...)`

### Figures (`src/figures/theme.py`)

Figures are made with plotly and the theme of `src/figures/theme.py` (importing it makes it the default): `figure(x, y)` (y label written horizontally above the plot, no title), `add_band`, `legend_on_top`, `ordered_colors`, `save`.
- **Where:** `save(fig, name, "data/<xx>/<cfg>[/<combo>][/seed_<N>]")` writes to the same path in `plots/` (single experiment, combo or seed); without source, `plots/<name>` (several experiments). PDF + PNG by default.
- **Colors:** `DEV` / `MUT` (538 blue / red) only for developmental / mutational distributions; `CATEGORICAL` in order for unordered conditions (baseline = first); `ordered_colors(n)` for swept values, `ordered_colors(n, NOISE)` / `(n, WARMUP)` for noise levels (violet) / warmup lengths (orange); `SEQUENTIAL` (viridis) for fitness maps; `TREE` (teal-violet) for genotype trees.
- **Seeds:** one thin line per seed + mean for a single condition; mean ± std band to compare conditions.
- **Background:** always transparent (theme default; do not set `paper_bgcolor` / `plot_bgcolor`).
- **Size:** paper figures span the full page: `WIDTH` (672 px = 7 in), `HALF`, `THIRD` for panels.

Scripts of the paper figures: `scripts/figures/` (`uv run python -m scripts.figures.<name>`).

### JAX Constraints

Generations are JIT-compiled via `jax.lax.scan`. This means:
- Python control flow inside `_train_step` is traced once at compile time — use `jax.lax.cond`/`jax.lax.switch` for data-dependent branching
- `print` inside JIT won't execute at runtime; use `jax.debug.print` instead
- Shape changes between steps are not allowed
- `eqx.filter_jit` is used instead of `jax.jit` wherever Equinox modules appear as arguments
