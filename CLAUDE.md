# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Research codebase for studying Quality-Diverse (QD) evolutionary algorithms with developmental neural network policies. The central research question is how developmental processes and noise affect evolutionary dynamics across different QD optimization strategies.

## Commands

**Install dependencies:**
```bash
uv sync
```

**Run an experiment:**
```bash
uv run python -m scripts.run_experiment <config_name> [options]
```
Config names are filenames in `configs/` without the `.yml` extension.

Key flags:
- `-l / --log` — enable W&B logging (default: 1)
- `-p / --project` — W&B project name (default: `ednn`)
- `-n / --name` — W&B run name
- `-r / --reps` — number of random seeds to run
- `-s / --seed` — base random seed
- `-fcf / --full_ckpt_frequency` — checkpoint every N steps (default: 500, -1 = off)
- `-kac / --keep_ckpts` — keep all checkpoints instead of overwriting
- `-sf / --sample_frequency` — save sampled repertoire every N steps (-1 = off)
- `-ss / --sample_size` — number of genotypes in sampled repertoire (default: 16)
- `-ls / --log_sample` — log sampled checkpoints to W&B
- `-ef / --eval_frequency` — evaluation frequency (default: 1)

**Quick dev run (uses `configs/dev.yml`):**
```bash
uv run python -m scripts.run_experiment dev --log=0 -r=1
```

**Dev test with CPU (fast, no GPU needed):**
```bash
JAX_PLATFORMS=cpu uv run -m scripts.run_experiment dev --log=1 -r=1 -ef=2 --project=ednn_dev -sf=1
```

**Post-hoc analysis:**
```bash
uv run python -m src.analysis.analysis <group_id> [--cf] [--species] [--samples] [--genetic] [--seeds SEED ...]
```
Analysis flags:
- `--cf` — counterfactual analysis (slow)
- `--species` — species-level trajectory analysis
- `--samples` — analyse all intermediate sample checkpoints, not just the last one
- `--genetic` — genetic PCA diversity analysis across samples
- `--seeds` — restrict to specific seed indices

Results are cached in `data/<group_id>/<seed>/metrics.pkl`; re-running skips already-computed sub-analyses.

**Compare metrics across runs:**
```bash
uv run python -m scripts.compare <group1> <group2> ... [--metrics METRIC ...] [--fig_dir PATH]
```

**Add more seeds to an existing experiment:**
```bash
uv run python -m scripts.continue_experiment <group_name> [options]
```
Loads `data/<group_name>/cfg.pkl`, detects the highest existing seed folder, and launches new seeds from the next index. Accepts the same flags as `run_experiment` (`-r`, `-s`, `-l`, etc.). Auto-unzips and re-zips the group folder.

## Architecture

### Execution Flow

`scripts/run_experiment.py` loads a YAML config and wires up four components:

1. **Algorithm** (`src/qd/`) — repertoire class + mutation function + CVT centroids
2. **Policy** (`src/policy/`) — neural network whose *array parameters* are evolved
3. **Task** (`src/tasks/`) — evaluates a policy, returns fitness + behavior descriptor
4. **Intervention** (`src/intervention/`, optional) — modifies the repertoire mid-run (e.g., extinction events)

The training loop is built by `src/qd/train.make_train_fn` and runs via `jax.lax.scan` (fully JIT-compiled). Results are saved to `data/<run_id>/` and zipped after completion.

### Registry Pattern

All swappable components use string-keyed registries in their `__init__.py`. The config `which` field selects the implementation:

| Registry | Keys |
|---|---|
| `REPERTOIRES` | `me`, `spe_me`, `greedy_me`, `deep_me`, `renew_me`, `stochastic_me`, `stochastic_spe`, `implicit_me`, `spe_mome`, `ga`, `me_prox`, `fitness_me` |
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

`make_train_fn` returns a compiled `_train(key)` function. The inner `_train_step` is `eqx.filter_jit`-compiled and scanned over `train_steps` iterations. Each step:
1. Samples `N` parents from the repertoire
2. Optionally applies crossover with a paired partner pool
3. Applies mutation (vmapped over N)
4. Evaluates offspring with the task (vmapped over N; if K>0, each genotype gets K stochastic evals)
5. Calls `repertoire.add(...)` which resolves niche conflicts and updates `NicheInfos`/`GenotypeInfos`
6. Optionally applies an intervention, logs metrics, and checkpoints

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
  which: "spe_me"
  # ...repertoire-specific kwargs

mutation:
  which: "annealed"
  # ...mutation-specific kwargs

evaluation:             # controls W&B developmental/mutational distribution metrics
  sample_size: 32       # genotypes sampled per eval step (0 or absent = skip eval)
  K: 64                 # evals per sampled genotype for distribution estimation

crossover:              # optional
  which: "uniform"
  # ...

pairing:                # optional, controls crossover partner selection
  which: "random"
  # ...

intervention:           # optional
  which: "warmup_viability"
  # ...

iterates_on: "mutation.sigma_zero"  # optional: sweep over this config key
```

When `iterates_on` is set, the runner sweeps over the list/range at that config path, launching a separate `run()` for each value. `range(start,stop,steps)` and `random(min,max,samples)` string expressions are supported.

### Checkpointing

`src/ckpt.py` handles serialization of repertoire states. Per-run data lands in `data/<group_id>/<seed>/`:
- `ckpts/` — full repertoire checkpoints (overwritten each step unless `-kac`)
- `samples/` — small sampled repertoires (size controlled by `-ss`, all kept)
- `metrics.pkl` — cached analysis results written by `src/analysis/analysis.py`

After all seeds complete, the config is saved to `data/<group_id>/cfg.pkl`, the entire folder is zipped to `data/<group_id>.zip`, and the unzipped version is deleted. The analysis script auto-unzips on demand.

When W&B logging is enabled, `group_id` is a W&B-generated run ID; otherwise it is a timestamp. The W&B project used for analysis recovery is `erpl/ednn`.

### Analysis (`src/analysis/`)

Entry point is `src/analysis/analysis.py`. It reconstructs all experiment components from the saved config, then runs per-seed analyses:

- **Developmental/mutational distributions** — for each sampled genotype, estimates the distribution of behaviours across `n=128` stochastic evaluations, with and without mutation. Metrics: entropy `H(d)`, `H(m)`, Jensen-Shannon divergence between developmental and mutational distributions.
- **Species analysis** (`species.py`) — clusters genotypes by behavioural distribution similarity
- **Counterfactual analysis** (`counterfactual.py`) — compares individual counterfactual outcomes
- **Genetic analysis** (`genetic.py`) — PCA-based diversity metrics across checkpoint samples
- **Tree/lineage analysis** (`tree_analysis.py`) — detects transient cluster lineages using DBSCAN; entry point `sprout_analysis(pcs_per_step, ...)`

### JAX Constraints

The training loop is fully JIT-compiled via `jax.lax.scan`. This means:
- Python control flow inside `_train_step` is traced once at compile time — use `jax.lax.cond`/`jax.lax.switch` for data-dependent branching
- `print` inside JIT won't execute at runtime; use `jax.debug.print` instead
- Shape changes between steps are not allowed
- `eqx.filter_jit` is used instead of `jax.jit` wherever Equinox modules appear as arguments
